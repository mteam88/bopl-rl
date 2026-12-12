"""E00 local choice diagnostic, not a whole-game or human-strength estimate.

Select with one continuation draw and score with the other at depth six.
Shared critic, world and opponent-model bias survive this cross-scoring.
"""
import operator

import numpy as np


MAPS = 124
CAP = 64
SEED = 81673999
DRAWS = 10_000
METRICS = ('vs_raw', 'vs_uniform', 'override_rate', 'stream_disagreement', 'differs_from_h6')
DEPTHS = ('h1', 'h3', 'h6', 'h1_minus_h6', 'h3_minus_h6')


def _game(q, target=None):
    if not len(q):
        return np.zeros((3, len(METRICS)))
    # Gate._rank uses NumPy's first maximum: raw first, then original menu order.
    idx = q.argmax(axis=-1)                              # roots × selecting draw × depth
    other = (q[:, :, 2] if target is None else target)[:, ::-1]                           # roots × scoring draw × option
    selected = np.take_along_axis(other, idx, axis=-1)
    override = idx != 0
    raw = other[..., :1]
    sham = np.where(override, other[..., 1:].mean(-1, keepdims=True), raw)
    return np.stack(((selected-raw).mean((0, 1)), (selected-sham).mean((0, 1)),
                     override.mean((0, 1)), (idx[:, 0] != idx[:, 1]).mean(0),
                     (idx != idx[..., 2:3]).mean((0, 1))), axis=1)


def _summary(values, weights, bootstrap):
    # Sum within map first; both twins and (for 'all') both tracks move together.
    numer = (values * weights[..., None, None]).sum(1).reshape(MAPS, -1)
    denom = weights.sum(1)
    if not denom.sum():
        return None  # exposure mean undefined when every game has zero opportunities
    mean = (numer.sum(0) / denom.sum()).reshape(len(DEPTHS), -1)
    counts = bootstrap @ denom
    valid = counts > 0
    samples = (bootstrap[valid] @ numer) / counts[valid, None]
    ci = np.quantile(samples, [.025, .975], axis=0).reshape(2, *mean.shape)
    result = {'valid_resamples': int(valid.sum())}
    for d, name in enumerate(DEPTHS):
        result[name] = {metric: dict(mean=float(mean[d, j]), ci95=ci[:, d, j].tolist())
                        for j, metric in enumerate(METRICS)}
    return result


def analyze(records, targets=None):
    """Ordered (eligible, float64 Q[sampled, A/B, 1/3/6, raw/alt1/alt2/alt3]).

    Optional aligned targets are privileged h6 scores [sampled, A/B, option],
    even for proxy and accrued-only selectors. Each map supplies generalist twins then stress twins. The caller verifies
    ordering and uniform sampling without replacement. Primary: average over
    sampled opportunities within game, zero for empty games, then equal games.
    Exposure sensitivity weights these means by *eligible*, not reservoir size.
    Rate metrics use the same zero convention. CIs are pointwise, not simultaneous.
    """
    if len(records) != MAPS * 4:
        raise ValueError('expected 124 complete four-game map groups')
    if targets is not None and len(targets) != len(records):
        raise ValueError('misaligned scoring targets')
    eligible = np.empty(len(records), np.int64)
    games = []
    for i, (n, q) in enumerate(records):
        n = operator.index(n)
        if (n < 0 or q.dtype != np.float64 or q.shape != (min(n, CAP), 2, 3, 4)
                or not np.isfinite(q).all()):
            raise ValueError(f'invalid eligibility, reservoir or Q values at game {i}')
        eligible[i] = n
        target = None if targets is None else targets[i]
        if targets is not None and (not isinstance(target, np.ndarray) or target.dtype != np.float64
                                    or target.shape != (len(q),2,4) or not np.isfinite(target).all()):
            raise ValueError(f'invalid h6 target at game {i}')
        games.append(_game(q, target))
    eligible = eligible.reshape(MAPS, 4)
    values = np.stack(games).reshape(MAPS, 4, 3, len(METRICS))
    # Form paired contrasts before resampling, never difference marginal bounds.
    values = np.concatenate((values, values[:, :, :2] - values[:, :, 2:3]), axis=2)
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = rng.integers(MAPS, size=(DRAWS, MAPS))
    bootstrap = np.array([np.bincount(row, minlength=MAPS) for row in draws], dtype=np.float64)
    out = dict(maps=MAPS, cap=CAP, bootstrap=dict(seed=SEED, draws=DRAWS,
               method='paired whole-map PCG64 percentile; pointwise 95%'))
    for name, col in [('all', slice(None)), ('generalist', slice(2)), ('stress', slice(2, 4))]:
        n, v = eligible[:, col], values[:, col]
        out[name] = dict(games=n.size, empty_games=int((n == 0).sum()), eligible=int(n.sum()),
                         sampled=int(np.minimum(n, CAP).sum()),
                         equal_game=_summary(v, np.ones_like(n), bootstrap),
                         exposure=_summary(v, n, bootstrap))
    return out
