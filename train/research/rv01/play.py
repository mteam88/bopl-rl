"""RV01, historical self-play only. No reads of current training or eval assets."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
A = ROOT / 'native/artifacts/rl'
SIM = ROOT / 'native/target/release/libbopl_sim.so'
PANELS = [
    ('legacy', A/'renew_ab/legacy_12401/checkpoints/policy-032768000.bin',
     '6408f50ba01cc1e1b4a783ad4a17942b98905bd8bd723a5cc7aad8b89fbdf907', 24576000, 0, 168),
    ('base', A/'zero_ab/base0_12201/checkpoints/policy-016384000.bin',
     '5017841f1e1e070c60b8a4915427831737c239552268a971263c16ae190ed7ce', 12288000, 168, 280),
]
LIBPATH = Path(os.environ['BOPL_RESEARCH_LIBRARY'])
sys.path.insert(0, str(ROOT/'eval'))
import environment
from native_policy import load, writer_ablation
from search_policy import Handle

BLOCK = environment.LIB.rv_block
BLOCK.argtypes = [C.c_void_p, C.c_uint64] + [C.c_int]*3 + [np.ctypeslib.ndpointer(np.int32,shape=(5,6),flags='C')]
BLOCK.restype = C.c_int


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    files = [SIM, ROOT/'native/fixtures/movement.rep',
             ROOT/'train/eval_binding.c', ROOT/'train/policy_eval.c', ROOT/'sim/abi/bopl_rl.c',
             ROOT/'native/tools/reference.py']
    for _,weights,*_ in PANELS:
        files.extend([weights,Path(str(weights)+'.json')])
    files += [ROOT/'eval'/p for p in ('environment.py','layout.py','telemetry.py','evaluation_protocol.py',
                                     'search_policy.py','native_policy.py','elo_ladder.py','kill_credit.py')]
    for folder in ('train', 'sim/abi'):
        files.extend(sorted((ROOT/folder).glob('*.h')))
    files += [HERE/p for p in ('PROTOCOL.md','screen.c','run.sh','play.py','score.py','test_score.py')]
    return dict(numpy=np.__version__, binary=sha(LIBPATH),
                files={str(p.relative_to(ROOT)):sha(p) for p in files})


def write(path,data):
    with path.open('x') as f:
        print(json.dumps(data,sort_keys=True,allow_nan=False),file=f)


def lane(env, h, cfg, idx, warmup, rounds, audit_all=False):
    maps = cfg['training_maps']
    kits, pool = (cfg['loadouts'][k] for k in ('kits','pool'))
    rng = np.random.default_rng([93170010,idx])
    total = resets = 0
    def reset():
        nonlocal resets
        level = int(rng.choice(maps))
        mixed = bool(rng.random()<.3)
        lineup = ([rng.permutation(kits[rng.integers(len(kits))]).tolist() for _ in range(2)]
                  if mixed else rng.choice(pool,(2,3)).tolist())
        seed = 301000000 + 10000*idx + resets
        env.configure_loadouts(dict(fixed=[2,4,14],pool=[],lineups=[sum(lineup,[])],no_dup=False,mirror_share=0))
        env.reset(seed,level)
        h.reset(seed)
        assert env.loadouts==lineup and env.state.header.episode_ticks==0 and not env.ended
        resets += 1
        return dict(level=level,mixed=mixed,kits=lineup,seed=seed)
    fixture = reset()
    for t in range(-((warmup+127)//128),rounds):
        remain = min(warmup,128) if t<0 else 128
        if t<0: warmup-=remain
        row = dict(lane=idx, block=t, total=total, age=int(env.state.header.episode_ticks)//4, **fixture)
        while remain:
            # Disjoint high bits: lane and global decision in that lane. Low 3 reserved for tape id.
            key = ((idx+10001)<<32) | (total<<3)
            measure = t>=0 and remain==128
            audit = audit_all or (measure and (idx+t)%16==0)
            out = np.zeros((5,6),np.int32)
            err = BLOCK(h.ptr,key,remain,measure,audit,out)
            if err:
                raise RuntimeError(f'{err} at {idx=} {t=} {remain=} {fixture=}')
            used = int(out[0,0]); assert 0<used<=remain and bool(out[0,2])==env.ended
            if measure:
                row.update(audit=audit,source=out[0].tolist(),fresh=out[1:].tolist())
            total += used
            remain -= used
            if env.ended:
                fixture = reset()
        if t>=0:
            yield row


def main():
    if not __debug__ or os.environ['CUDA_VISIBLE_DEVICES'] or os.sched_getaffinity(0)!={8} or os.nice(0)<15:
        raise RuntimeError('assertions / CPU confinement')
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke',action='store_true')
    mode.add_argument('--freeze',action='store_true')
    mode.add_argument('--pin')
    args = ap.parse_args()
    start = time.process_time()
    if not args.smoke:
        manifest=freeze()
        if args.freeze:
            write(HERE/'pin.json',manifest)
            print(sha(HERE/'pin.json')); return
        assert sha(HERE/'pin.json')==args.pin and manifest==json.loads((HERE/'pin.json').read_text())
    from score import ROUNDS, stagger, summarize
    with tempfile.TemporaryDirectory() as ws:
        environment.configure(ws,SIM)
        for name,weights,identity,steps,first,stop in PANELS:
            assert sha(weights)==identity
            model, meta=load(weights,library=LIBPATH)
            cfg=meta['config']
            assert meta['learner_steps']==steps and cfg['learner_delay_ticks']==0
            if first==0:
                assert cfg['observation_delay_ticks']==0 and not cfg['init_weights']
            else:
                assert cfg['observation_delay_ticks']==9 and cfg['init_weights']['sha256']==(
                    'b6b0a6a1cec4583362f06882bb050e659df44fb906c8c564279be111e09c2e1e')
            assert writer_ablation(model)==112 and not model.actflags and model.aim_ar and len(cfg['training_maps'])==111
            with environment.Environment(delay=0,limit=10800,reward=cfg['reward']) as env:
                for p in range(2):
                    env.set_layout(p,4,ablate=112); env.set_actflags(p,0)
                assert env.forks()
                h=Handle(env,model,rollouts=2)
                h.configure(k=1,n=1,depth=1)
                try:
                    if args.smoke:
                        one=list(lane(env,h,cfg,980,149,3,True))
                        two=list(lane(env,h,cfg,980,149,3,False))
                        for x,y in zip(one,two):
                            assert x.pop('audit'); y.pop('audit'); assert x==y
                        print(name,'off-schedule replay + clone parity OK, CPU s', time.process_time()-start)
                        continue
                    raw=HERE/f'{name}.jsonl'
                    with raw.open('x',buffering=1) as out:
                        for i in range(first,stop):
                            for x in lane(env,h,cfg,i,stagger(i),ROUNDS):
                                print(json.dumps(x,separators=(',',':')),file=out)
                            if (i+1)%8==0:
                                print(i+1, '/', stop, 'CPU s', round(time.process_time()-start,2))
                    assert freeze()==manifest
                    report=summarize([json.loads(line) for line in raw.read_text().splitlines()],first,stop)
                    report.update(panel=name,weights=identity,learner_steps=steps,
                                  roots_sha256=sha(raw),pin=args.pin,cumulative_cpu_s=time.process_time()-start)
                    file=HERE/f'{name}.json'
                    write(file,report)
                    print('Completed',name,sha(file))
                finally:
                    h.close()


if __name__=='__main__': main()
