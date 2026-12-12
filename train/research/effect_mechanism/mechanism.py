"""Describe E00 cross-draw Q differences after full admission. No causal attribution."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fork_effect'))
import cross_score


def _partition(a, menu, weight, depth):
    # Index by SCORING stream. Pick on its opposite, then take ALL event fields
    # and the depth-six score from this stream, including the raw comparison.
    pick = a[:, ::-1, depth, :, 0].argmax(-1)
    root, stream = np.indices(pick.shape)
    chosen = a[root, stream, :, pick, :]
    raw = a[:, :, :, 0, :]
    diff = chosen - raw
    q, reward = diff[:, :, 2, 0], diff[:, :, 2, 2]
    values = np.stack([np.ones_like(q), q, np.maximum(q, 0), np.minimum(q, 0),
                       reward, q-reward], axis=-1) * weight[:, None, None]

    # Cumulative count vectors at 1/3/6, not just their totals at the end.
    changed = (diff[..., 13:16] != 0).any(-1)
    acts = chosen[:, :, 2] + raw[:, :, 2]
    activation = np.select([pick == 0, changed[..., 0], changed[..., 1:].any(-1),
                            acts[..., 13:16].any(-1), acts[..., 21:24].any(-1)],
                           ['raw', 'own_first', 'own_later', 'own_matched', 'rival_only'],
                           default='neither')
    own, rival = diff[:, :, 2, 12], diff[:, :, 2, 20]
    deaths = np.select([pick == 0, (own != 0) & (rival != 0), own < 0, own > 0,
                        rival < 0, rival > 0, (acts[..., 12] + acts[..., 20]) > 0],
                       ['raw', 'both_changed', 'fewer_self', 'more_self', 'fewer_rival',
                        'more_rival', 'matched'], default='none')
    other = menu[root, pick]
    jump = ((other[..., 1] ^ menu[:, None, 0, 1]) & 1) != 0
    aim = other[..., 0] != menu[:, None, 0, 0]
    packet = np.select([jump & aim, jump, aim], ['both', 'jump', 'aim'], default='neither')

    def summary(mask):
        totals = values[mask].T.copy().sum(1)  # contiguous reduction for pairwise summation
        mass, net, positive, negative, reward, leaf = map(float, totals)
        return dict(comparisons=int(mask.sum()), mass=mass, net=net, positive=positive,
                    negative=negative, reward=reward, leaf=leaf)

    def groups(keys, keep):
        rows = {str(k): summary(keep & (keys == k)) for k in np.unique(keys[keep])}
        for k, v in summary(keep).items():
            np.testing.assert_allclose(sum(row[k] for row in rows.values()), v, atol=1e-11, rtol=0)
        return rows

    all_rows = np.ones_like(pick, dtype=bool)
    joint = np.char.add(np.char.add(activation, '/'), deaths)
    return dict(total=summary(all_rows), activation=groups(activation, all_rows),
                deaths=groups(deaths, all_rows), joint=groups(joint, all_rows),
                no_activation_packet=groups(packet, activation == 'neither'))


def analyze(series, labels):
    """Pass only the series and labels returned by fork_effect/report.check."""
    counts = np.array([len(idx) for idx, _, _ in labels])
    effects = np.concatenate([a for _, _, a in labels])
    menus = np.concatenate([t['menu'][idx] for t, (idx, _, _) in zip(series, labels, strict=True)])
    weights = np.repeat(1 / (2 * len(counts) * np.maximum(1, counts)), counts)
    # Independently recompute E00's equal-game column, retaining zero-root games.
    ref = np.mean([cross_score._game(a[..., 0])[:, 0] for _, _, a in labels], axis=0)
    result = dict(games=len(counts), empty_games=int((counts == 0).sum()), sampled=len(menus))
    for d, h in enumerate(('h1', 'h3', 'h6')):
        result[h] = _partition(effects, menus, weights, d)
        t = result[h]['total']
        np.testing.assert_allclose([t['net'], t['positive']+t['negative'], t['reward']+t['leaf'], t['mass']],
                                   [ref[d], ref[d], ref[d], np.mean(counts > 0)], atol=1e-11, rtol=0)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pin', required=True)
    import report
    receipt, _, series, _, labels = report.check(parser.parse_args().pin)
    print(json.dumps(dict(receipt=receipt, **analyze(series, labels)), allow_nan=False, indent=2))
