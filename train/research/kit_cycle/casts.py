"""CPU-only packet replay of both KB01 legs until each root. No actor or sampling."""
import ctypes as C
from collections import Counter
import json
import os
from pathlib import Path
import sys
import numpy as np

import branch as b
from branch import r,gpu,h,need

SEAL = 'f956aa3f7b3b7c77775458644856512202c84e9704982bbd2f4f4e60d98813b7'


def collect(lib,i,leg):
    opts = b.kw(i)
    player = dict(kind='model',ablate=112,actflags=0)
    _,tasks = gpu.build_schedule(pa=player,pb=player,**{k:v for k,v in opts.items()
        if k not in ('n_slots','n_threads','temp_a','temp_b','use_bf16')})
    file = b.OUT/f'{i}-{leg}.jsonl'
    rows = [json.loads(line) for line in file.read_bytes().splitlines()]
    tape = np.load(file.with_suffix('.npy'),allow_pickle=False)
    hits = {idx:int(t) for t,idx in zip(*np.nonzero(tape[:,:,3]))
            if t<rows[idx]['behavior']['decisions']}
    pool = lib.gpu_eval_open(248,1,0)
    need(pool,'pool')
    try:
        def view(ptr,width):
            return np.ctypeslib.as_array(ptr(pool),shape=(248,width))
        obs = view(lib.gpu_eval_obs_a,lib.gpu_eval_obs_stride())
        aa,ab = [view(ptr,3) for ptr in (lib.gpu_eval_act_a,lib.gpu_eval_act_b)]
        active = np.ctypeslib.as_array(lib.gpu_eval_active(pool),shape=(248,))
        count = C.c_int(0)
        done = (gpu.GpuEvalDone*248)()
        need(lib.gpu_eval_start(pool,tasks,248)==248,'start')
        data = {}
        for t in range(max(hits.values(),default=-1)+1):
            aa[:],ab[:] = tape[t,:,:3],tape[t,:,4:7]
            roots = [idx for idx in np.flatnonzero(tape[t,:,3]) if hits.get(idx)==t]
            for idx in roots:
                need(active[idx],'terminal')
                v = obs[idx].copy()
                j = gpu.layout.V4_SLOT_OFFSET
                slots = v[j:j+54].reshape(3,18)
                need(slots[1,17]==28 and slots[2,17]==14 and slots[1:,7].all(),'stale root')
                if leg:
                    aa[idx,1] = (int(aa[idx,1])&1)|8
                data[idx] = (v,np.empty(3,np.float32))
            lib.gpu_eval_step(pool,done,C.byref(count))
            for item in done[:count.value]:
                row = rows[item.task_idx]
                need(row['ticks']==item.ticks and row['outcome']==gpu.OUTCOMES[item.outcome],'end drift')
            for idx in roots:
                need(lib.casts(pool,int(idx),t,data[idx][1]),'telemetry')
        return data
    finally:
        lib.gpu_eval_close(pool)


def main(library):
    need(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not any(k.startswith('BOPL') for k in os.environ),'env')
    need(h.sha(b.OUT/'complete.json')==SEAL and b.verify(b.spec())==h.read(b.OUT/'complete.json'),'seal')
    os.environ.update(r.environment(library.parent),BOPL_GPU_EVAL_LIB=str(library))
    lib = gpu._load_lib()
    lib.casts.argtypes = [C.c_void_p,C.c_int,C.c_int,np.ctypeslib.ndpointer(np.float32,shape=(3,))]
    groups = Counter()
    outcomes = []
    contrasts = {}
    for i in range(b.N):
        need(not (b.OUT/'PAUSE').exists() and not (r.A/'PAUSE').exists(),'pause')
        x,y = collect(lib,i,0),collect(lib,i,1)
        need(x.keys()==y.keys(),'trigger set')
        rows = [[json.loads(line) for line in (b.OUT/f'{i}-{leg}.jsonl').read_bytes().splitlines()]
                for leg in (0,1)]
        for idx,(obs,raw) in x.items():
            alt,edited = y[idx]
            need(np.array_equal(obs,alt),'different root observation')
            groups[str((raw.astype(int).tolist(),edited.astype(int).tolist()))] += 1
            outcomes.append((i,idx,*raw,*edited))
            j = gpu.layout.V4_ENTITY_OFFSET
            ent = obs[j:j+48*48].reshape(48,48)
            near = ((ent[:,26]>0)&(ent[:,33]<12/64)&(ent[:,6]==0)).any()
            key = 'cast_swap' if raw[1] else ('new_cast' if edited[2] else 'neither')
            a,c = [b.p.teacher.POINTS[leg[idx]['outcome']] for leg in rows]
            for name in (key, 'near_projectile' if near else 'other', key+'_'+str(near)):
                contrasts.setdefault(name,[]).append(c-a)
    print(json.dumps(dict(lib=h.sha(library),n=len(outcomes),groups=groups,
                          posthoc={k:[len(v),sum(v),100*sum(v)/len(v)] for k,v in contrasts.items()},
                          digest=r.digest(np.array(outcomes).tolist())),indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
