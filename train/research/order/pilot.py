"""O00: run with OPENBLAS_NUM_THREADS=1, no GPU or simulator required."""
import hashlib
from itertools import permutations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / 'native/artifacts/rl/zero_ab'
MATCHUPS = ('base0-0_vs_parent-0', 'base0-0_vs_base9-0', 'shared0-0_vs_base0-0')
POOL = [i for i in range(1, 39) if i not in (12, 15)]
POINTS = {'a': 1, 'draw': .5, 'b': 0}


def load(block, matchup, pins):
    label = f'{matchup}_{block}'
    def read(ext):
        path = D / (label + ext)
        raw = path.read_bytes()
        pins[path.name] = hashlib.sha256(raw).hexdigest()
        return raw
    header = json.loads(read('.json'))
    base = 1283250 + 2000*(block - 12201)
    assert header['kw'] == dict(seed_base=base, pairs=1000, n_threads=10, n_slots=512,
                                delay_a=0, delay_b=0, use_bf16=False)
    rows = sorted(map(json.loads, read('.jsonl').splitlines()), key=lambda r: (r['pair'], r['side']))
    assert len(rows) == 2000
    assert all(r['a'] == header['a'] and r['b'] == header['b'] for r in rows)
    if matchup == MATCHUPS[0]:
        assert Path(header['b']).name == 'v5-142b-ema.bin'
    assert all(sum(r['outcome'] == k for r in rows) == header['result'][stat]
               for k, stat in zip(('a', 'b', 'draw'), ('wins', 'losses', 'draws')))
    rng = np.random.default_rng(base)
    out = {}
    for i, (a, b) in enumerate(zip(rows[::2], rows[1::2])):
        kit = tuple(map(int, rng.choice(POOL, 6)))
        for side, row in enumerate((a, b)):
            assert (row['seed'], row['pair'], row['side'], row['map']) == (base+i, i, side, a['map'])
            assert tuple(row['kits']) == kit and tuple(row['a_kit']) == kit[side*3:side*3+3]
        if 1 not in kit:
            out[base+i, a['map'], kit[:3], kit[3:]] = (a, b)
    assert len({k[1] for k in out}) == 124
    return out


def features(kit):
    slots = np.eye(39)[list(kit)]
    return np.r_[slots.sum(axis=0), (slots - slots.mean(axis=0)).ravel()]


def fit(groups):
    assert all(g.keys() == groups[0].keys() for g in groups)
    x, y = [], []
    for key in groups[0]:
        x.append(features(key[2]) - features(key[3]))
        y.append(np.mean([POINTS[a['outcome']] - POINTS[b['outcome']] for a, b in
                          (g[key] for g in groups)]) / 2)
    x = np.asarray(x)
    return np.linalg.solve(x.T @ x + np.diag([10]*39 + [100]*117), x.T @ y)


def select(beta, kit):
    orders = sorted(set(permutations(kit)))
    return max(orders, key=lambda t: round(float(features(t) @ beta), 12)), len(orders)


def estimate(beta, own, rival, y):
    best, n = select(beta, own)
    w = n * int(best == own)
    x, z, r = features(own), features(best), features(rival)
    mx, mz = .5 + (x-r) @ beta, .5 + (z-r) @ beta
    return [y, mz + w*(y-mx) - y, (w-1)*(y-.5), (x[39:] @ beta[39:])*(y-.5), w]


def summary(beta, data, sd_draw):
    pairs, maps, weights = [], [], []
    for (_, level, x, y), rows in data.items():
        legs = []
        for r, own, rival in zip(rows, (y, x), (x, y)):
            point = .5 if sd_draw and r['ticks'] >= 6960 else 1 - POINTS[r['outcome']]
            *leg, w = estimate(beta, own, rival, point)
            legs.append(leg)
            weights.append(w)
        pairs.append(np.mean(legs, axis=0))
        maps.append(level)
    mu = np.mean(pairs, axis=0)
    sums = np.zeros((124, len(mu)))
    np.add.at(sums, maps, pairs - mu)
    radius = 1.96 * np.sqrt(124) * sums.std(axis=0, ddof=1) / len(pairs)
    return dict(pairs=len(pairs), matches=int(np.count_nonzero(weights)),
                leg_ess=sum(weights)**2 / np.dot(weights, weights).item(),
                estimates={k: dict(mean=v, radius=r) for k,v,r in zip(
                    ('raw','delta','importance_delta','covariance'), mu, radius)})


def main():
    pins = {}
    train = [load(12201, m, pins) for m in MATCHUPS]
    test = load(12202, MATCHUPS[0], pins)
    assert set(k[0] for k in train[0]).isdisjoint(k[0] for k in test)
    beta = fit(train)
    print(json.dumps(dict(fit_pairs=len(train[0]), test=summary(beta, test, False),
                          sd_draw=summary(beta, test, True), rbp=select(beta,(16,28,14))[0],
                          sha256=pins), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
