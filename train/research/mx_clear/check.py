"""CPU supplement to corrected Mx01 verify-canary. No training modules or simulations."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

A = Path('native/artifacts/rl')
ROOT = A/'mirror01-canary'
ROUTE = A/'bank-route-01'
PIN = 'c1346258da6f5c80c06a0eb6b252c94cce66c79dd78667e73f990444ca7c404c'
BASE = 'b6b0a6a1cec4583362f06882bb050e659df44fb906c8c564279be111e09c2e1e'
N = 2457600


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def header(path):
    log = path.read_text()
    for item in ('policy v4/v5 chain', 'packed observation rows',
                 '5 groups, 64 of 112 rows per buffer, H=512, layers=1, zero_copy=0 (actions 0), tf32=0, bf16=0',
                 'memcpys captured in the graph', 'v4 train graph: slot 0', 'v4 train graph: slot 1'):
        assert item in log, (path, item)
    assert not re.search(r'fallback|error|failure|illegal|split|\b(?:nan|inf)\b|non[- ]?finite', log, re.I)


def route(proof):
    assert digest(ROUTE/'route.json') == proof['receipt']
    receipt = read(ROUTE/'route.json')
    assert receipt['a'] == BASE and receipt['seed'] == 57371 and receipt['reset_state']
    runs = []
    for arm in ('AAA','AAB','ABA','ABB'):
        log, trace = ROUTE/(arm+'.log'), ROUTE/(arm+'.npz')
        assert digest(log) == proof['logs'][arm] and digest(trace) == receipt['traces'][arm]
        header(log)
        with np.load(trace, allow_pickle=False) as data:
            runs.append(dict(data))
    a,b,c,d = runs
    for left,right in ((a,c),(b,d)):
        assert all(np.array_equal(left[k],right[k]) for k in left)
    assert np.array_equal(a['start'],b['start']) and np.array_equal(a['hashes'][0],b['hashes'][0])
    targets = a['start'][:,5] == 3
    assert np.flatnonzero(targets).tolist() == list(range(7,128,8))
    assert np.array_equal(a['end'][~targets],b['end'][~targets])
    rows = a['start'][:32][targets[:32],8].tolist()
    assert rows == [11,23,35,47]
    other = np.delete(np.arange(48), rows)
    for k in ('hashes','actions'):
        assert np.array_equal(a[k][:,other],b[k][:,other])
    for r in rows:
        x,y = a['actions'][1,r], b['actions'][1,r]
        assert a['hashes'][1,r] != b['hashes'][1,r] and x[20] == y[20] == 1
        assert np.array_equal(x[:17],y[:17]) and not np.allclose(x[17:20],y[17:20])
    return dict(route_sha=proof['receipt'], changed_aim_first_decision=rows, controls=len(other))


def rng(seed):
    while True:
        seed ^= (seed << 13) & 0xffffffff
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xffffffff
        yield seed


def deals(path, mirror, maps, ledger, receipt):
    trace = np.fromfile(path,'<i4').reshape(101,128,10)
    counts, banks = Counter(), Counter()
    forced = accidental = hidden = 0
    ids = sorted(set(range(2,39)) - {12,15})
    for w, series in enumerate(trace.transpose(1,0,2)):
        draw = rng(((14529 ^ w) * 747796405 + 2891336453) & 0xffffffff)
        side = rng((w * 2654435761 ^ 14529 ^ 0x9e3779b9) & 0xffffffff)
        bank = w // 2 % 4 if w % 2 else -1
        assert series[0,0] == 2 and (np.diff(series[:,0]) >= 0).all()
        seen = set(series[:,0])
        stream = []
        for i in range(1,series[-1,0]+1):
            next(draw)
            level = maps[next(draw)%111]
            seat = next(side)%2 if w%2 else 0
            copy = mirror and next(draw)%1000000 < 500000
            kit = [ids[next(draw)%35] for _ in range(3)]
            foe = kit if copy else [ids[next(draw)%35] for _ in range(3)]
            stream.append([i,level,seat,*kit,*foe,bank])
            if 2 <= i < series[-1,0]:
                counts[str(level)] += 1
                banks[bank] += 1
                forced += int(copy)
                accidental += int(not copy and kit == foe)
                hidden += int(i not in seen)
        assert np.array_equal(np.array(stream)[series[:,0]-1],series)
    complete = receipt['completed']
    assert counts == ledger['counts']['map_matches'] and sum(counts.values()) == complete['games']
    assert hidden == receipt['within_rollout_unobserved_setups'] and forced == complete['forced']
    assert accidental == complete['accidental'] and len(counts) == 111
    assert [banks[i] for i in range(4)] == [v['hist_n'] for v in ledger['pool']['banks']]
    return dict(finished=sum(counts.values()), self_games=banks[-1], bank_games=[banks[i] for i in range(4)],
                unobserved=hidden, forced=forced, accidental=accidental, forced_bounds=receipt['forced_learner_bounds'])


def motion(start, end):
    # eval/layout.py policy_v4_tensors; h512, AR 16 x 9, 16 buttons, 5 hold; float indices.
    a,b = [np.fromfile(p,'<f4') for p in (start,end)]
    assert a.shape == b.shape == (3775744,) and np.isfinite(a).all() and np.isfinite(b).all()
    out = {}
    for name,lo,hi in [('aim',2011392,2085120),('buttons',2085120,2093312),
                       ('hold',2093312,2095872),('mingru',2989312,3775744)]:
        delta = (a[lo:hi].astype(float)-b[lo:hi]).reshape(-1,512)
        assert np.any(delta)
        if name == 'hold':
            out['changed_hold_indices'] = np.flatnonzero(np.any(delta,axis=1)).tolist()
        out[name] = dict(changed=int(np.count_nonzero(delta)), total=delta.size,
                         rows_changed=int(np.any(delta,axis=1).sum()), rms=float(np.mean(delta**2)**.5))
    return out


def check():
    if not __debug__:
        raise ValueError('assertions required')
    close = read(ROOT/'complete.json')
    assert digest(ROOT/'plan.json') == close['allocation']
    plan = read(ROOT/'plan.json')
    spec = plan['spec']
    raw = json.dumps(spec,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n'
    assert sha256(raw.encode()).hexdigest() == PIN == plan['pin']
    assert spec['environment']['BOPL_GPU_SPLIT']=='0' and spec['parent']['sha256'] == BASE
    result = dict(pin=PIN, closure_sha=digest(ROOT/'complete.json'), **route(plan['upstream']['route']))
    for arm in ('ordinary','mirror'):
        key = arm+'_14529'
        dest = ROOT/key
        root = dest/'train'
        assert digest(dest/'receipt.json') == close['records'][key]
        r = read(dest/'receipt.json')
        for path,value in r['outputs'].items():
            assert digest(dest/path) == value
        header(dest/'train.log')
        cfg = read(root/'config.json')
        e = cfg['native']['env']
        assert e['learner_delay'] == cfg['learner_delay_ticks'] == cfg['observation_delay_ticks'] == 0
        assert e['observation_delay']==9 and e['action_repeat']==4 and e['mirror_share_ppm']==500000*(arm=='mirror')
        exp = read(root/'exposure.json')
        assert exp['device_load_sha256'] == exp['device_final_sha256'] == exp['bank_weights_sha256'] == [BASE]*4
        assert exp['bank_delay_ticks']==[0]*4 and exp['learner_delay_ticks']==exp['swaps']==0
        assert exp['rollout_checks']==100 and exp['reset_checks']==1 and exp['learner_steps']==N
        metrics = [json.loads(line) for line in (root/'metrics.jsonl').read_text().splitlines()]
        json.dumps(metrics,allow_nan=False)
        assert [m['update'] for m in metrics] == [1,100] and not any(metrics[-1]['set_overflow_total'])
        initial, final = sorted((root/'checkpoints').glob('*.bin'))
        assert digest(initial) == BASE and digest(final) == r['endpoint']['sha256']
        rate = N/read(root/'result.json')['elapsed']
        assert rate >= 54614
        result[arm] = dict(final=digest(final), actor=motion(initial, final), learner_per_s=rate,
                           deals=deals(dest/'deals.bin',arm=='mirror',sorted(cfg['training_maps']),read(root/'pool/state.json'),r['deals']),
                           last={k:metrics[-1][k] for k in ('cuda_memory_mb','kl','gradient_norm','learner_sps','entropy_hold')})
    return result


if __name__ == '__main__':
    print(json.dumps(check(),indent=2,sort_keys=True))
