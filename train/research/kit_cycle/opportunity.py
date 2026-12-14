"""Explore why the KB03 release sometimes gives up a quick win, on the sealed tapes."""
import ctypes as C
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from release import OUT, h, r, spec, need, digest
from branch import gpu

SEAL = '16350a2161d8090c517707b11249408c1457e509e5c9c2e2a2e72b2aeb599e5d'
HERE = Path(__file__).resolve().parent
POINTS = {'a':1., 'b':0., 'draw':.5}


def features(obs,angle):
    # Writer 112. Use only the actor's information before the edited decision.
    k = gpu.layout.V4_ENTITY_OFFSET
    entities = obs[k:k+2304].reshape(48,48)
    boxes = entities[np.all(entities[:,[2,8,18,21,26,47]]==[1,1,1,10/32,0,0],axis=1)]
    box = boxes[boxes[:,33].argmin()]
    slot = gpu.layout.V4_SLOT_OFFSET+18
    need(box[33]*64<=7 and obs[slot+17]==28 and obs[slot+8]==1,'root')
    j = gpu.layout.V4_OPPONENT_OFFSET + gpu.layout.V4_SELF
    y,x = obs[j+1:j+3]
    theta = (int(angle)-1)*2*np.pi/255
    dot = float(x*np.cos(theta)+y*np.sin(theta)) if angle else None
    need(obs[485]*32==round(obs[485]*32),'terrain')
    return dict(ground_samples=int(32*obs[485]),line_known=bool(obs[484:487].any()),
                aim_dot=dot,closing=bool(box[38]>0),box_distance=float(box[33]*64))


def replay(lib,opts,block,leg):
    actor = dict(kind='model',ablate=112,actflags=0)
    _,table = gpu.build_schedule(pa=actor,pb=actor,**{k:v for k,v in opts.items()
        if k not in ('n_slots','n_threads','temp_a','temp_b','use_bf16')})
    path = OUT/f'{block}-{leg}.jsonl'
    rows = list(map(json.loads,path.read_bytes().splitlines()))
    tape = np.load(path.with_suffix('.npy'),allow_pickle=False)
    roots = [(int(t),int(idx)) for t,idx in zip(*np.nonzero(tape[:,:,3]))
             if t<rows[idx]['behavior']['decisions']]
    ids = [idx for t,idx in roots]
    n = len(ids)
    need(n==len(set(ids)) and n>0,'roots')
    tasks = (gpu.GpuEvalTask*n)(*(table[idx] for idx in ids))
    pool = lib.gpu_eval_open(n,1,0)
    need(pool,'pool')
    try:
        def view(ptr,width):
            return np.ctypeslib.as_array(ptr(pool),shape=(n,width))
        obs = view(lib.gpu_eval_obs_a,lib.gpu_eval_obs_stride())
        aa,ab = [view(ptr,3) for ptr in (lib.gpu_eval_act_a,lib.gpu_eval_act_b)]
        count = C.c_int(0)
        done = (gpu.GpuEvalDone*n)()
        need(lib.gpu_eval_start(pool,tasks,n)==n,'start')
        records,ended,follow = {},set(),{idx:[] for idx in ids}
        beam = gpu.layout.V4_SLOT_OFFSET+18
        age = np.zeros(n,dtype=int)
        for t,frame in enumerate(tape[:,ids,:]):
            aa[:],ab[:] = frame[:,:3],frame[:,4:7]
            on = (obs[:,beam+17]==28)&(obs[:,beam+8]==1)
            age = np.where(on,age+1,0)
            for slot in np.flatnonzero(frame[:,3]):
                if slot in ended:
                    continue
                idx = ids[slot]
                row = rows[idx]
                need(roots[slot]==(t,idx),'tape')
                records[idx] = dict(seed=row['seed'],map=row['map'],side=row['side'],tick=t*4,
                    active_samples=int(age[slot]),
                    observation=sha256(obs[slot,:gpu.layout.V4_PRIVILEGED_OFFSET].tobytes()).hexdigest(),
                    **features(obs[slot],aa[slot,0]))
                if leg:
                    aa[slot,1] = 0
            lib.gpu_eval_step(pool,done,C.byref(count))
            for item in done[:count.value]:
                slot = item.task_idx
                row = rows[ids[slot]]
                need(slot not in ended and row['ticks']==item.ticks and
                     row['outcome']==gpu.OUTCOMES[item.outcome],'terminal drift')
                ended.add(slot)
            for slot,(root,idx) in enumerate(roots):
                if root<=t<root+8 and slot not in ended:
                    # A missing or ambiguous own slot is not evidence of deactivation.
                    j = gpu.layout.V4_SLOT_OFFSET
                    s = obs[slot,j:j+24*18].reshape(24,18)
                    own = s[(s[:,1]==1)&(s[:,17]==28)]
                    follow[idx].append(int(own[0,8]) if len(own)==1 else None)
            if len(ended)==n:
                break
        need(len(ended)==len(records)==n,'incomplete')
        return records,rows,follow
    finally:
        lib.gpu_eval_close(pool)


def totals(rows):
    def arm(key):
        return dict(points=sum(POINTS[x[key]] for x in rows),
                    early={s:sum(x[key]==s and x[key+'_remaining']<=180 for x in rows) for s in POINTS})
    diffs = [POINTS[x['release']]-POINTS[x['keep']] for x in rows]
    return dict(n=len(rows),maps=len({x['map'] for x in rows}),keep=arm('keep'),release=arm('release'),
                better=sum(x>0 for x in diffs),worse=sum(x<0 for x in diffs),net=sum(diffs))


def main():
    need(os.environ['CUDA_VISIBLE_DEVICES']=='' and not any(k.startswith('BOPL') for k in os.environ),'env')
    plan = spec()
    receipt = h.read(OUT/'complete.json')
    need(h.sha(OUT/'complete.json')==SEAL and digest(plan)==receipt['pin'],'seal')
    need(all(h.sha(OUT/k)==v for k,v in receipt['files'].items()),'tapes')
    os.environ.update(r.environment(OUT))
    lib = gpu._load_lib()
    cases = []
    for block,opts in enumerate(plan['tasks']):
        need(not any((p/'PAUSE').exists() for p in (HERE,OUT,r.A,r.ROOT)),'pause')
        start,raw,before = replay(lib,opts,block,0)
        alternate,edit,after = replay(lib,opts,block,1)
        need(start==alternate,'unequal observations')
        for idx,case in start.items():
            cases.append(dict(case,keep=raw[idx]['outcome'],release=edit[idx]['outcome'],
                keep_active=before[idx],release_active=after[idx],
                keep_remaining=raw[idx]['ticks']-case['tick'],release_remaining=edit[idx]['ticks']-case['tick']))
    need(len(cases)==receipt['summary']['changed']==47 and totals(cases)['net']==-1,'counts')
    labels = dict(clear=lambda x:x['line_known'] and x['ground_samples']==0,
                  facing=lambda x:x['aim_dot'] is not None and x['aim_dot']>0,
                  closing=lambda x:x['closing'],first_active=lambda x:x['active_samples']==1)
    return dict(seal=SEAL,all_starts=992,all_triggers=totals(cases),
                splits={name:{str(b):totals([x for x in cases if rule(x)==b]) for b in [True,False]}
                        for name,rule in labels.items()},cases=cases)


if __name__=='__main__':
    print(json.dumps(main(),indent=2,allow_nan=False))
