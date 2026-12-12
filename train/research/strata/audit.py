"""Exact conditional sampling moments on four historical learn_audit streams. CPU only."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'native/artifacts/rl/learn_audit'
T, N, M, SEED = 128, 192, 48, 2112
GAMMA, LAMBDA, ALPHA, EPS = .995, .90, .8, 1e-6
STATS = ('hl_center_projection', 'mean_advantage', 'mean_squared_advantage', 'has_terminal')


def gae(v, r, d):
    # Cache stores post-action rewards/dones alongside their acting states.
    a = np.zeros_like(v)
    for t in range(v.shape[1] - 2, -1, -1):
        a[:, t] = r[:, t] - v[:, t] + GAMMA * (1 - d[:, t]) * (
            v[:, t + 1] + LAMBDA * a[:, t + 1])
    return a


def hl_mean(y):
    """Expected bin center under the v4 critic's smoothed target, in float64."""
    edges = np.linspace(-2.5, 2.5, 22)
    cdf = ndtr((edges - np.clip(y[..., None], -2.5, 2.5)) / (.75 * 5 / 21))
    mass = np.maximum(1e-7, np.diff(cdf, axis=-1))
    return (mass @ ((edges[:-1] + edges[1:]) / 2)) / mass.sum(axis=-1)


def strata(p, m):
    """Q[pool, stratum, row] = probability of row given stratum and pool."""
    edges = np.pad(np.cumsum(p, axis=1), ((0, 0), (1, 0))) * m
    q = np.diff(np.clip(edges[:, None, :] - np.arange(m)[None, :, None], 0, 1), axis=2)
    np.testing.assert_allclose(q.sum(axis=2), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(q.mean(axis=1), p, atol=1e-12, rtol=0)
    return q


def moments(q, z, repeats):
    """Average within-pool moments, independent draws with possibly different laws."""
    m = q.shape[1]
    unseen = np.prod(1 - q, axis=1)
    distinct = (1 - unseen).sum(axis=1).mean()
    coverage = (1 - unseen**repeats).mean()
    var = (q @ (z**2) - (q @ z)**2).mean(axis=(0, 1)) / m
    return distinct, coverage, var


def compare(p, z):
    q = strata(p, M)
    iid = moments(np.broadcast_to(p[:, None, :], q.shape), z, N // M)
    strat = moments(q, z, N // M)
    if np.any(iid[2] <= 0) or np.any(strat[2] > iid[2] + 1e-12):
        raise ValueError('Undefined variance ratio or invalid variance increase')
    return {
        'unique_per_minibatch': {'iid': round(float(iid[0]), 5), 'stratified': round(float(strat[0]), 5)},
        'fraction_seen_four_minibatches': {'iid': round(float(iid[1]), 7), 'stratified': round(float(strat[1]), 7)},
        'variance_reduction_pct': dict(zip(STATS, np.round(100 * (1 - strat[2] / iid[2]), 4).tolist())),
    }


def audit(name, reference):
    with np.load(DATA / name, allow_pickle=False) as cache:
        if str(cache['checkpoint']) != reference['checkpoint'] or int(cache['seed']) != int(name[-9:-4]):
            raise ValueError(f'{name}: unexpected checkpoint or seed')
        v, r, d = (np.asarray(cache[k], dtype='<f8') for k in ('values', 'rewards', 'done'))
    digest = hashlib.sha256()
    for x in (v, r, d):
        if x.shape != (49152, 2) or not np.isfinite(x).all():
            raise ValueError(f'{name}: invalid historical stream')
        digest.update(x.tobytes())
    ends = np.flatnonzero(d[:, 0])
    if not np.array_equal(d[:, 0], d[:, 1]) or len(ends) != reference['matches']:
        raise ValueError(f'{name}: inconsistent match boundaries')
    v, r, d = (x.T.reshape(-1, T) for x in (v, r, d))
    a = gae(v, r, d)
    y = v + a
    target = hl_mean(y)
    z = np.stack(((v - target).mean(1), a.mean(1), (a**2).mean(1), d[:, :-1].max(1)), axis=1)
    pr = np.abs(a).sum(1)**ALPHA + EPS
    # Only the precision check excludes the final partial game and bootstrap states.
    keep = np.arange(v.size // 2) <= ends[-1]
    keep = np.tile(keep.reshape(-1, T), (2, 1))
    keep[:, -1] = False
    result = {
        'file': name, 'v_r_d_sha256': digest.hexdigest(), 'complete_games': len(ends),
        'target_check': {'count': int(keep.sum()), 'clipped': int((abs(y[keep]) > 2.5).sum()),
                         'mean_abs_encoding_error': float(f'{abs(target[keep] - y[keep]).mean():.7g}')},
    }
    for order, ids in [('shuffled', np.random.default_rng(SEED).permutation(len(v))),
                       ('seat_then_time', np.arange(len(v)))]:
        idx = ids.reshape(-1, N)
        p = pr[idx] / pr[idx].sum(axis=1, keepdims=True)
        result[order] = compare(p, z[idx])
    return result


if __name__ == '__main__':
    refs = json.loads((Path(__file__).resolve().parents[1] / 'learn_audit/result.json').read_text())
    by_name = {ref['file']: ref for ref in refs}
    names = [f'{kind}{seed}.npz' for kind in ('fresh', 'mature') for seed in (48801, 48802)]
    report = {'recipe': {'horizon': T, 'rows_per_stream': 768, 'rows_per_pool': N,
                         'draws_per_minibatch': M, 'shuffle_seed': SEED, 'gamma': GAMMA,
                         'lambda': LAMBDA, 'alpha': ALPHA, 'epsilon': EPS},
              'streams': [audit(name, by_name[name]) for name in names]}
    print(json.dumps(report, indent=2, allow_nan=False))
