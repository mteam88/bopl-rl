"""X01. Reconstruct the 32 public raw trajectories only; emit aggregates, never individual rows."""
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

from proxy import Proxy, THRESHOLD

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT/d) for d in ('eval','league','native/tools')]
import games
import layout
from environment import Environment, LIB
from native_policy import load, writer_ablation
from policy_v4 import PolicyV4
from search_policy import Handle

TRUTH = slice(layout.V4_PRIVILEGED_OFFSET, layout.V4_OBS_SIZE)
LEADS = [2,6,12,24,32]
LIB.x01_snapshot.argtypes = [C.c_void_p, C.c_int] + [np.ctypeslib.ndpointer(np.float32, flags='C')]*4
LIB.x01_snapshot.restype = C.c_int


def torch_check(ref, row, state, out, truth_value, perturb):
    """One-step comparison from identical pre-state. Validate the critic separately on C y."""
    obs = torch.from_numpy(row[None].copy())
    y, nxt = ref.trunk(obs, torch.from_numpy(state[:,None,:]))
    belief = ref.belief_pred(y)
    proxy_obs = obs.clone()
    proxy_obs[:,TRUTH] = belief
    value = ref.value(y, proxy_obs).item()
    yc = torch.from_numpy(out[2][None])
    proxy_obs[:,TRUTH] = ref.belief_pred(yc)
    head = ref.value(yc, proxy_obs).item()
    control = ref.value(yc, torch.from_numpy(perturb[None])).item()
    plain = ref.value(yc, obs).item()
    proxy_obs[:,TRUTH] = 0
    zero = ref.value(yc, proxy_obs).item()
    return dict(y=float(np.abs(y.numpy()[0]-out[2]).max()), state=float(np.abs(nxt.numpy()[:,0]-out[1]).max()),
                belief=float(np.abs(belief.numpy()[0]-out[3]).max()), value=abs(value-out[0][-1].item()),
                head=abs(head-out[0][-1].item()), privileged=abs(plain-truth_value),
                gate_disagrees=bool((value <= THRESHOLD) != (float(out[0][-1]) <= THRESHOLD)),
                control_moves=abs(control-plain) > 1e-5, zero_abs=abs(zero-truth_value),
                proxy_abs=abs(head-truth_value), zero_gate=zero <= THRESHOLD, true_gate=truth_value <= THRESHOLD)


def replay(proxy, ref, g, audits, timings):
    fixture = dict(fixed=[2,4,14], pool=[], lineups=[g['lineup']], no_dup=False, mirror_share=0.)
    policy = proxy.policy
    values = np.empty((g['decisions'],2,2), np.float64)
    history = hashlib.sha256()
    states = [proxy.initial(), proxy.initial()]
    rng = np.random.default_rng([g['seed'], 980])  # negative-control data only
    with Environment(seed=g['seed'], map_id=g['level'], delay=0, limit=10800, loadouts=fixture) as env:
        assert env.loadouts[0]+env.loadouts[1] == g['lineup']
        for p in range(2):
            env.set_layout(p, 4, ablate=writer_ablation(policy))
            env.set_actflags(p, policy.actflags)
        raw = Handle(env, policy, rollouts=1)
        try:
            raw.configure(k=1,n=1,depth=6)
            raw.reset((g['seed'] << 32) | 103)
            for i in range(g['decisions']):
                assert not env.ended
                actions = np.asarray([raw.act(0),raw.act(1)], np.float32)
                v = raw.counters()
                for p in range(2):
                    obs = env.rows[p]
                    poisoned = obs.copy()
                    poisoned[TRUTH] = rng.uniform(-10,10,48)
                    start = time.thread_time_ns()
                    out = proxy.step(poisoned, states[p])
                    timings.append(time.thread_time_ns()-start)
                    other = proxy.outputs()
                    assert LIB.x01_snapshot(raw.ptr, p, *other) == 0
                    # Compare separate full recurrent history with poisoned truth
                    # against the native two-seat path with real truth on every row.
                    for j,(a,b) in enumerate(zip(out,other)):
                        assert a.tobytes() == b.tobytes(), (i,p,j,np.abs(a-b).max())
                    truth = v[f'root_value_{p}']
                    values[i,p] = [truth, out[0][-1]]
                    if i%64 == 0:
                        audits.append(torch_check(ref, obs, states[p], out, truth, poisoned))
                    states[p] = out[1]
                history.update(actions)
                env.step(actions)
                history.update(env.telemetry)
            assert env.ended and history.hexdigest() == g['history']
            assert raw.counters()['rollouts'] == 0
            return values
        finally:
            raw.close()


def metrics(gs, xs):
    vals = np.concatenate(xs).reshape(-1,2)
    assert np.isfinite(vals).all()
    a,b = vals.T
    assert a.std() > 0 and b.std() > 0
    truth, pred = a<=THRESHOLD, b<=THRESHOLD
    tp = int((truth & pred).sum())
    m = dict(rows=len(a), truth=int(truth.sum()), proxy=int(pred.sum()), both=tp,
             precision=tp/int(pred.sum()) if pred.any() else None, recall=tp/int(truth.sum()) if truth.any() else None,
             corr=float(np.corrcoef(a,b)[0,1]), bias=float((b-a).mean()), mae=float(abs(b-a).mean()),
             abs95=float(np.quantile(abs(b-a),.95)), proxy_q10=float(np.quantile(b,.1)),
             misses_per_game_max=int(max(((x[:,:,0]<=THRESHOLD)&(x[:,:,1]>THRESHOLD)).sum() for x in xs)))
    for winner in (False,True):
        hit = np.array([x[-np.asarray(LEADS),g['winner'] if winner else 1-g['winner']]<=THRESHOLD
                        for g,x in zip(gs,xs) if g['winner'] is not None])
        m['winner' if winner else 'loser'] = dict(games=len(hit), windows=len(hit)*len(LEADS),
                truth_proxy_hits=hit.sum((0,1)).tolist(), games_with_hit=hit.any(axis=1).sum(axis=0).tolist(),
                proxy_by_lead=hit[:,:,1].sum(axis=0).tolist())
    return m


@torch.inference_mode()
def main():
    assert __debug__ and os.nice(0) >= 15 and not os.environ['CUDA_VISIBLE_DEVICES']
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    f = HERE.parent/'rank_retest/pilot.json'
    pilot = json.loads(f.read_text())
    for path,digest in pilot['sha256'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == digest, path
    gs = pilot['games']
    assert len(gs)==32 and pilot['delay']==0
    audits,timings = [],[]
    with tempfile.TemporaryDirectory(prefix='x01-') as tmp:
        games.configure(tmp)
        policy,_ = load(ROOT/'native/artifacts/rl/v5_h512_142b/v5-142b-ema.bin', library=os.environ['BOPL_RESEARCH_LIBRARY'])
        assert policy.actflags == pilot['actflags'] == 0 and writer_ablation(policy)==pilot['writer_ablation']==112
        proxy = Proxy(policy)
        ref = PolicyV4(policy.weights.copy(), policy.hidden, policy.num_layers, policy.aim_fourier, policy.aim_ar, **policy.v4_shape)
        xs = [replay(proxy,ref,g,audits,timings) for g in gs]
    assert float(np.quantile(np.concatenate(xs[:16])[:,:,0],.1)) == THRESHOLD
    checks = {k:max(d[k] for d in audits) for k in ('y','state','belief','value','head','privileged')}
    print(json.dumps(dict(pilot_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), threshold=THRESHOLD,
                          actor_observations=len(timings), cpu_seconds=time.process_time(), torch_samples=len(audits),
                          torch_max_abs=checks, torch_gate_flips=sum(d['gate_disagrees'] for d in audits),
                          positive_controls=sum(d['control_moves'] for d in audits),
                          sampled_proxy_mae=float(np.mean([d['proxy_abs'] for d in audits])),
                          sampled_zero_mae=float(np.mean([d['zero_abs'] for d in audits])),
                          sampled_zero_flips=sum(d['true_gate']!=d['zero_gate'] for d in audits),
                          step_us=np.quantile(np.asarray(timings)/1000,[.5,.95,.99]).tolist(),
                          leads=LEADS, first=metrics(gs[:16],xs[:16]), second=metrics(gs[16:],xs[16:]),
                          all=metrics(gs,xs)), allow_nan=False, indent=2))
    assert checks['head'] < 2e-5 and checks['value'] < 2e-4 and checks['privileged'] < 2e-5
    assert any(d['control_moves'] for d in audits)


if __name__ == '__main__':
    main()
