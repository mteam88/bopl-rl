"""Exploratory post-closure E00 terminal-only selector. No rollouts or fitting."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'fork_effect'))
import cross_score as cs


COLUMNS = {'terminal': 5, 'critic': 0, 'accrued': 2, 'raw_loss_gate': 5}
METRICS = ('override', 'signed_vs_raw', 'signed_vs_matched_uniform', 'q_vs_raw', 'accrued_vs_raw')
TRACKS = {'all': slice(None), 'generalist': slice(2), 'stress': slice(2, 4)}


def outcomes(a):
    # E00: signed zero can mean three different things. Keep these separate here.
    return np.select([a[..., 5] == -1, a[..., 5] == 1, a[..., 4] == 1, a[..., 3] == 1],
                     ['loss', 'win', 'timeout', 'draw'], default='open')


def choose(a, col, depth, loss_only=False):
    # Axis one indexes the SELECTING draw. Raw first, then original proposal order.
    idx = a[:, :, depth, :, col].argmax(-1)
    if loss_only:
        idx = np.where(a[:, :, depth, 0, 5] == -1, idx, 0)
    root, draw = np.indices(idx.shape)
    target = a[:, ::-1, 2]
    chosen, raw = target[root, draw, idx], target[:, :, 0]
    d = chosen - raw
    matched = np.where(idx != 0, target[:, :, 1:, 5].mean(-1), raw[..., 5])
    metrics = np.stack([idx != 0, d[..., 5], chosen[..., 5] - matched, d[..., 0], d[..., 2]], -1)
    selecting = a[:, :, depth]
    reason = np.char.add(np.char.add(outcomes(selecting[:, :, 0]), '->'),
                         outcomes(selecting[root, draw, idx]))
    effect = np.char.add(np.char.add(outcomes(raw), '->'), outcomes(chosen))
    return metrics, reason, effect


def counts(mask, game, diff):
    g, draw = np.nonzero(mask)
    ids = game[g]
    signed = diff[mask]
    return dict(comparisons=len(g), roots=len(np.unique(g)), games=len(np.unique(ids)),
                maps=len(np.unique(ids // 4)), A_to_B=int((draw == 0).sum()), B_to_A=int(draw.sum()),
                better=int((signed > 0).sum()), worse=int((signed < 0).sum()),
                tied=int((signed == 0).sum()), signed_sum=int(signed.sum()))


def summary(x, weights, bootstrap):
    # x: per-game means, explicitly zero for empty games. Keep map twins together.
    num = (x * weights[..., None]).sum(1)
    den = weights.sum(1)
    mean = num.sum(0) / den.sum()
    res = (bootstrap @ num) / (bootstrap @ den)[:, None]
    ci = np.quantile(res, [.025, .975], axis=0)
    return {k: dict(mean=float(y), ci95=z.tolist()) for k, y, z in zip(METRICS, mean, ci.T, strict=True)}


def analyze(series, labels):
    n = np.array(list(map(len, series)))
    size = np.array([len(a) for _, _, a in labels])
    np.testing.assert_array_equal(size, np.minimum(n, cs.CAP))
    game = np.repeat(np.arange(len(n)), size)
    a = np.concatenate([a for _, _, a in labels])
    draws = np.random.default_rng(cs.SEED).integers(cs.MAPS, size=(cs.DRAWS, cs.MAPS))
    bootstrap = np.stack([np.bincount(row, minlength=cs.MAPS) for row in draws])
    result = dict(maps=cs.MAPS, games=len(n), empty_games=int((size == 0).sum()),
                  sampled=len(a), eligible=int(n.sum()), seed=cs.SEED, draws=cs.DRAWS,
                  method='Exploratory; paired whole-map percentile, pointwise 95%')
    paired = {}
    for name, col in COLUMNS.items():
        for depth, horizon in enumerate(('h1', 'h3', 'h6')):
            if depth != 2 and name != 'terminal':
                continue
            key = f'{name}_{horizon}'
            loss_only = name == 'raw_loss_gate'
            metrics, reason, effect = choose(a, col, depth, loss_only)
            total = np.zeros((len(n), len(METRICS)))
            np.add.at(total, game, metrics.mean(1))
            means = (total / np.maximum(1, size[:, None])).reshape(cs.MAPS, 4, -1)
            # Independent E00 reducer: verify sign, opposite draw, h6 scoring and tie order.
            def ranks(b):
                if not loss_only:
                    return b[..., col]
                return np.where(b[..., :1, 5] < 0, b[..., 5], 0.)
            ref = np.array([cs._game(ranks(b), b[:, :, 2, :, 5])[depth, :3]
                            for _, _, b in labels])
            np.testing.assert_allclose(ref, means.reshape(len(n), -1)[:, [1, 2, 0]], atol=1e-13)
            if depth == 2:
                paired[name] = means
            result[key] = {}
            changed = metrics[..., 0] == 1
            delta = metrics[..., 1]
            for track, sl in TRACKS.items():
                keep = changed & np.isin(game % 4, np.arange(4)[sl])[:, None]
                w = n.reshape(cs.MAPS, 4)[:, sl]
                x = means[:, sl]
                row = dict(equal_game=summary(x, np.ones_like(w), bootstrap),
                           exposure=summary(x, w, bootstrap), overrides=counts(keep, game, delta))
                if loss_only:
                    active = (a[:, :, 2, 0, 5] == -1) & np.isin(game % 4, np.arange(4)[sl])[:, None]
                    row['raw_losses'] = counts(active, game, delta)
                    row['directions'] = int(2 * size.reshape(cs.MAPS, 4)[:, sl].sum())
                if name == 'terminal' and depth == 2:
                    for label, by in [('selecting', reason), ('scoring', effect),
                                      ('joint', np.char.add(np.char.add(reason, ' / '), effect))]:
                        row[label] = {str(k): counts(keep & (by == k), game, delta)
                                      for k in np.unique(by[keep])}
                        assert sum(t['comparisons'] for t in row[label].values()) == row['overrides']['comparisons']
                    row['improved'] = counts(keep & (delta > 0), game, delta)
                    row['worsened'] = counts(keep & (delta < 0), game, delta)
                result[key][track] = row
    for base in ('critic', 'accrued', 'raw_loss_gate'):
        diff = paired['terminal'] - paired[base]
        result[f'terminal_minus_{base}_h6'] = {
            track: summary(diff[:, sl], np.ones_like(n.reshape(cs.MAPS, 4)[:, sl]), bootstrap)
            for track, sl in TRACKS.items()}
    return result


if __name__ == '__main__':
    import report
    receipt, _, series, _, labels = report.check(report.PIN)
    assert receipt['sha256'] == '42cf8639a0a199d3cb6bce16ceadc5e68fde2d5539dca3ad317401cbc075d359'
    print(json.dumps(dict(receipt=receipt, **analyze(series, labels)), indent=2, allow_nan=False))
