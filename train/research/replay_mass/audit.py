"""Offline actor-coefficient audit. Only NumPy and four archived streams."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from train.research.reward_geometry import audit as rg

PIN = '178b42d9372c4ab28901d28c031a947f5a98513985e5b471b103c3513571ec6f'
N, M, T, ALPHA = 192, 96, 128, .8
SHUFFLES, SEED = 32, 2112


def guard():
    if not __debug__:
        raise RuntimeError('assertions required')
    assert os.sched_getaffinity(0) == {7} and os.nice(0) >= 19 and not os.environ['CUDA_VISIBLE_DEVICES']
    assert all(os.environ[k] == '1' for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'))
    for folder in (ROOT, HERE.parent, HERE, rg.ART, *rg.ART.glob('*/')):
        assert not (folder/'PAUSE').exists(), folder


def read_pinned(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f'input drift: {path}')
    return data


def load(rec):
    from io import BytesIO
    path = rg.ART / rec['cache']['path']
    with np.load(BytesIO(read_pinned(path, rec['cache']['sha256'])), allow_pickle=False) as f:
        assert str(f['checkpoint']) == rec['weights_sha256'] and path.stem.endswith(str(int(f['seed'])))
        v, r, d = (f[key] for key in ('values', 'rewards', 'done'))
    assert all(x.shape == (49152, 2) and np.isfinite(x).all() for x in (v, r, d))
    assert np.isin(d, [0, 1]).all() and np.array_equal(d[:, 0], d[:, 1])
    a, lead = rg.gae(*(x.T.reshape(-1, T) for x in (v.astype(float), r.astype(float), d.astype(bool))))
    late = lead < 15
    assert (a[:, -1] == 0).all() and not late[:, -1].any()
    assert int(late.sum()) == rec['terminal_windows']['15']['positions']
    assert abs((a[late]**2).sum() / (a*a).sum() - rec['terminal_windows']['15']['historical']['squared_share']) < 1e-6
    return a, late


def pools(rng, paired):
    # One permutation consumes every seat row once. Paired mode: 64 same-world
    # pairs and 64 singles per pool; singles' opposing seats go in other pools.
    if not paired:
        return rng.permutation(768).reshape(4, N)
    x = rng.permutation(384)
    pairs = x[:256].reshape(4, 64)
    singles = x[256:].reshape(4, 32)
    return np.hstack([pairs, pairs+384, singles, np.roll(singles, 1, axis=0)+384])


def distribution(a):
    q = np.abs(a).sum(1)**ALPHA + 1e-6
    return q / q.sum()


def normalized(a, masked):
    src = a[:, :-1] if masked else a
    out = np.zeros_like(a)
    out[:, :src.shape[1]] = (src - src.mean()) / (src.std(ddof=1) + 1e-8)
    return out


def coefficients(z, p, idx, beta, masked=True):
    w = (len(p) * p[idx]) ** -beta
    return z * w[:, None] / (len(idx)*(z.shape[1] - int(masked)))


def variance(z, p, m):
    # Each row's count has marginal variance m*p*(1-p). The target lives in
    # original row x time coordinates, so its squared error has no cross terms.
    g = z / (len(p) * (z.shape[1]-1))
    return ((g*g).sum(1) * (1/p-1)).sum() / m


def mass(c, late):
    x = np.abs(c)
    sq = x*x
    return [x.sum(), sq.sum(), x[late].sum(), sq[late].sum(), x[:, -1].sum(), sq[:, -1].sum()]


def contrast(old, new):
    # Same draws, signed coefficients. Sign flips exclude bootstrap-only entries.
    flips = (old[:, :-1] * new[:, :-1]) < 0
    scale = np.abs(old).sum() / np.abs(new).sum()
    return [np.abs(old-new).sum(), np.abs(old).sum(), flips.mean(), np.abs(old[:, :-1][flips]).sum(),
            np.abs(old-scale*new).sum()]


def summarize(masses, deltas, variances, unique):
    result = {}
    for name, rows in masses.items():
        rows = np.array(rows)
        l1, l2sq, late, late2, boot, boot2 = rows.mean(0)
        result[name] = dict(mean_l1=l1, sd_l1=rows[:, 0].std(), mean_l2_squared=l2sq,
                            late_l1_share=late/l1, late_squared_share=late2/l2sq,
                            bootstrap_l1_share=boot/l1, bootstrap_squared_share=boot2/l2sq,
                            p95_batch_bootstrap_l1_share=np.quantile(rows[:, 4]/rows[:, 0], .95))
    changes = {}
    for name, rows in deltas.items():
        change, base, flip_rate, flip_mass, rescaled = np.mean(rows, axis=0)
        changes[name] = dict(relative_l1_change=change/base, valid_position_flip_rate=flip_rate,
                             old_l1_share_flipped=flip_mass/base, matched_scale_l1_change=rescaled/base)
    v, u = np.mean(variances, axis=0)
    return dict(expected_distinct_per_draw_batch=np.mean(unique), fixed_beta1_variance_ratio=v/u,
                coefficients=result, contrasts=changes)


def measure(a, late, paired=False):
    from collections import defaultdict
    draws = np.random.default_rng(SEED+1)
    splits = np.random.default_rng(SEED)
    masses, deltas = defaultdict(list), defaultdict(list)
    variances, unique = [], []
    for rep in range(SHUFFLES):
        if rep % 8 == 0:
            guard()
        for group in pools(splits, paired):
            src = a[group]
            p = distribution(src)
            uniform = np.full(N, 1/N)
            z = normalized(src, True)
            variances.append((variance(z, p, M), variance(z, uniform, M)))
            unique.append((1-(1-p)**M).sum())
            idx = draws.choice(N, M, replace=True, p=p)
            sample = src[idx]
            end = late[group[idx]]
            native, masked = normalized(sample, False), normalized(sample, True)
            for beta in (.2, 1.):
                raw = coefficients(native, p, idx, beta, False)
                valid = coefficients(masked, p, idx, beta)
                fixed = coefficients(z[idx], p, idx, beta)
                for name, c in [('native', raw), ('masked', valid), ('pool', fixed)]:
                    masses[f'{name}_{beta:g}'].append(mass(c, end))
                deltas[f'native_to_masked_{beta:g}'].append(contrast(raw, valid))
                deltas[f'masked_to_pool_{beta:g}'].append(contrast(valid, fixed))
            uid = draws.choice(N, M, replace=True)
            uc = coefficients(normalized(src[uid], True), uniform, uid, 1.)
            masses['uniform_masked'].append(mass(uc, late[group[uid]]))
            deltas["uniform_masked_to_pool"].append(contrast(uc, coefficients(z[uid], uniform, uid, 1.)))
    return summarize(masses, deltas, variances, unique)


def run():
    guard()
    assert (rg.GAMMA, rg.LAM, rg.T) == (.995, .9, T)
    rg.check_indexing()
    records = json.loads(read_pinned(HERE.parent/'reward_geometry/result.json', PIN))['streams']
    assert len(records) == 4
    report = dict(pins_sha256=PIN, gae_sha256=sha256(Path(rg.__file__).read_bytes()).hexdigest(),
                  numpy=np.__version__, pool=N, draws=M, horizon=T, alpha=ALPHA, shuffles=SHUFFLES,
                  split_seed=SEED, draw_seed=SEED+1, minibatches_per_layout=4*SHUFFLES, streams={})
    for rec in records:
        a, late = load(rec)
        primary = measure(a, late)
        paired = measure(a, late, paired=True)
        primary.update(sha256=rec['cache']['sha256'], seat_positions=a.size, valid_positions=a[:, :-1].size,
                       late_positions=int(late.sum()), raw_adv_late_l1_share=np.abs(a[late]).sum()/np.abs(a).sum(),
                       raw_adv_late_squared_share=(a[late]**2).sum()/(a*a).sum(),
                       paired_sensitivity=dict(fixed_beta1_variance_ratio=paired['fixed_beta1_variance_ratio'],
                          native_beta1=paired['coefficients']['native_1'], contrasts=paired['contrasts']))
        report['streams'][Path(rec['cache']['path']).stem] = primary
    guard()
    return report


if __name__ == '__main__':
    def rounded(x):
        if isinstance(x, dict):
            return {k: rounded(v) for k, v in x.items()}
        return round(float(x), 9) if isinstance(x, (float, np.floating)) else x
    print(json.dumps(rounded(run()), indent=2, allow_nan=False))
