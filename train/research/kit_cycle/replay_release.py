"""Re-execute KB03 from sampled packets on CPU. Derive each root from simulator rows."""
import ctypes as C
import json
import os
import sys

import numpy as np

from release import OUT, h, r, spec, need, digest
from branch import gpu


def replay(lib, opts, block, leg):
    role = dict(kind='model',ablate=112,actflags=0)
    _,tasks = gpu.build_schedule(pa=role,pb=role,**{k:v for k,v in opts.items()
        if k not in ('n_slots','n_threads','temp_a','temp_b','use_bf16')})
    path = OUT/f'{block}-{leg}.jsonl'
    rows = list(map(json.loads,path.read_bytes().splitlines()))
    tape = np.load(path.with_suffix('.npy'),allow_pickle=False)
    pool = lib.gpu_eval_open(248,1,0)
    need(pool,'pool')
    try:
        def view(ptr,width):
            return np.ctypeslib.as_array(ptr(pool),shape=(248,width))
        obs = view(lib.gpu_eval_obs_a,lib.gpu_eval_obs_stride())
        mask = view(lib.gpu_eval_mask_a,lib.gpu_eval_mask_size())
        aa,ab = [view(ptr,3) for ptr in (lib.gpu_eval_act_a,lib.gpu_eval_act_b)]
        active = np.ctypeslib.as_array(lib.gpu_eval_active(pool),shape=(248,))
        count = C.c_int(0)
        done = (gpu.GpuEvalDone*248)()
        need(lib.gpu_eval_start(pool,tasks,248)==248,'start')
        roots = np.full(248,-1)
        ends = set()
        j = gpu.layout.V4_SLOT_OFFSET+18
        k = gpu.layout.V4_ENTITY_OFFSET
        for t,packet in enumerate(tape):
            aa[:],ab[:] = packet[:,:3],packet[:,4:7]
            ids = np.flatnonzero((roots<0)&(active!=0)&(obs[:,j+8]==1)&(obs[:,j+1]==1)&
                (obs[:,j+17]==28)&(mask[:,256]!=0)&(packet[:,2]==0)&((packet[:,1]&4)>0))
            if ids.size:
                boxes = obs[ids,k:k+2304].reshape(len(ids),48,48)
                close = np.all(boxes[:,:,[2,8,18,21,26,47]]==[1,1,1,10/32,0,0],axis=2)
                roots[ids[(close&(boxes[:,:,33]*64<=7)).any(axis=1)]] = t
            need(np.array_equal(np.flatnonzero(active & packet[:,3]),np.flatnonzero(roots==t)),'event')
            if leg:
                aa[roots==t,1] = 0
            lib.gpu_eval_step(pool,done,C.byref(count))
            for item in done[:count.value]:
                idx = item.task_idx
                row = rows[idx]
                need(idx not in ends and row['ticks']==item.ticks and
                     row['outcome']==gpu.OUTCOMES[item.outcome],'terminal')
                ends.add(idx)
        need(len(ends)==248,'unfinished')
        return roots,rows
    finally:
        lib.gpu_eval_close(pool)


def main(seal):
    need(os.environ['CUDA_VISIBLE_DEVICES']=='' and not any(k.startswith('BOPL') for k in os.environ),'env')
    record = h.read(OUT/'complete.json')
    plan = spec()
    need(h.sha(OUT/'complete.json')==seal and digest(plan)==record['pin'],'seal')
    need(all(h.sha(OUT/k)==v for k,v in record['files'].items()),'tapes')
    os.environ.update(r.environment(OUT))
    lib = gpu._load_lib()
    pairs = []
    for i,kw in enumerate(plan['tasks']):
        need(not any((d/'PAUSE').exists() for d in (OUT,r.A,r.ROOT)),'pause')
        a,x = replay(lib,kw,i,0)
        b,y = replay(lib,kw,i,1)
        need(np.array_equal(a,b),'unpaired roots')
        pairs.extend((4*int(t),left,right) for t,left,right in zip(a,x,y,strict=True) if t>=0)
    cost = dict(a=1,b=0,draw=.5)
    net = sum(cost[y['outcome']]-cost[x['outcome']] for _,x,y in pairs)
    need(len(pairs)==record['summary']['changed'] and
         np.isclose(net*100/992,record['summary']['pp']),'score')
    def totals(side):
        return dict(points=sum(cost[row[side]['outcome']] for row in pairs),
                    losses_by_tick={str(horizon):sum(row[side]['ticks']<=row[0]+horizon and
                        row[side]['outcome']=='b' for row in pairs) for horizon in [20,84,180]},
                    games_past_180=sum(row[side]['ticks']>row[0]+180 for row in pairs))
    return dict(seal=seal,replayed=2*248*len(plan['tasks']),triggered=len(pairs),
                maps=len({x['map'] for _,x,_ in pairs}),raw=totals(1),release=totals(2))


if __name__=='__main__':
    print(json.dumps(main(sys.argv[1]),indent=2))
