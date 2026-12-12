"""Unscored gate and timing probe. No sampled search action ever reaches the game."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT/d) for d in ('eval','league','native/tools')]
import games
from environment import Environment
from native_policy import load, writer_ablation
from search_policy import Handle


def replay(policy, g, timings):
    fixture = dict(fixed=[2,4,14], pool=[], lineups=[g['lineup']], no_dup=False, mirror_share=0.)
    values = []
    history = hashlib.sha256()
    with Environment(seed=g['seed'], map_id=g['level'], delay=0, limit=10800, loadouts=fixture) as env:
        assert env.loadouts[0]+env.loadouts[1] == g['lineup']
        for p in range(2):
            env.set_layout(p, 4, ablate=writer_ablation(policy))
            env.set_actflags(p, policy.actflags)
        real = Handle(env, policy, rollouts=1)
        dummy = Handle(env, policy, rollouts=4)
        try:
            real.configure(k=1, n=1, depth=6)
            real.reset((g['seed'] << 32) | 103)
            dummy.reset((g['seed'] << 32) | 913)
            while not env.ended:
                i = len(values)
                start = time.thread_time_ns()
                actions = np.asarray([real.act(0), real.act(1)], dtype=np.float32)
                middle = time.thread_time_ns()
                v = real.counters()
                values.append([v['root_value_0'], v['root_value_1']])
                # Same root recurrent history; switch a *discarded* independent
                # handle to native search every 64 decisions. Never take its action.
                k = 4 if (i + g['seed'])%64 == 0 else 1
                dummy.configure(k=k,n=1,depth=6)
                cpu = time.thread_time_ns()
                wall = time.monotonic_ns()
                dummy.act((i//64)%2)
                timings['search_wall' if k==4 else 'copy_wall'].append(time.monotonic_ns()-wall)
                timings['search' if k==4 else 'copy'].append(time.thread_time_ns()-cpu)
                assert bool(dummy.searched.value) == (k==4)
                assert all(dummy.counters()[key] == v[key] for key in ('root_value_0','root_value_1'))
                history.update(actions)
                cpu = time.thread_time_ns()
                env.step(actions)
                timings['play'].append(middle-start+time.thread_time_ns()-cpu)
                history.update(env.telemetry)
            assert len(values) == g['decisions'] and history.hexdigest() == g['history']
            return np.asarray(values)
        finally:
            real.close()
            dummy.close()


def main():
    pilot=json.loads((HERE.parent/'rank_retest/pilot.json').read_text())
    for path,digest in pilot['sha256'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == digest, path
    timings={k:[] for k in ('play','copy','search','copy_wall','search_wall')}
    g=pilot['games']
    assert len(g)==32
    wall=time.monotonic()
    cpu=time.thread_time()
    with tempfile.TemporaryDirectory(prefix='rank-bench-') as tmp:
        games.configure(tmp)
        policy,_=load(ROOT/'native/artifacts/rl/v5_h512_142b/v5-142b-ema.bin')
        vs=[replay(policy, game, timings) for game in g]
    print('Raw histories matched', len(g),'CPU s',round(time.thread_time()-cpu,3),'wall s',round(time.monotonic()-wall,3))
    for key,x in timings.items():
        data=np.asarray(x)/1e6
        print(key,len(x),'ms: mean, p50 p95 p99 max',round(data.mean(),4),np.round(np.quantile(data,[.5,.95,.99,1.]),4))
    # Fixed gate: lowest decile of each seat's own value, pooled across the
    # first 16 games. No outcome or fork-return information used to set cutoff.
    ref=np.concatenate(vs[:16]).flatten()
    threshold=float(np.quantile(ref,.1))
    assert np.isfinite(threshold)
    print('threshold',threshold)
    leads=[2,6,12,24,32]
    for lo in (0,16):
        cost=total=0
        hits=[]
        n_per_game=[]
        for game,v in zip(g[lo:lo+16],vs[lo:lo+16]):
            assert np.isfinite(v).all()
            eligible=v<=threshold
            n_per_game.extend(eligible.sum(axis=0))
            cost+=eligible.sum()
            total+=eligible.size
            if game['winner'] is not None:
                hits.append(eligible[-np.asarray(leads),1-game['winner']])
        hit=np.asarray(hits)
        print('block',lo,'trigger',cost,total,'searches/seat-game mean max',np.mean(n_per_game),max(n_per_game),
              'losing windows hit',hit.sum(axis=0),'of',len(hit),'games with >=1 hit',hit.any(axis=1).sum())


if __name__ == '__main__':
    main()
