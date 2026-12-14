"""Independent KB11 score reconstruction over complete, verified pairs."""
from collections import Counter, defaultdict
from math import sqrt
from statistics import mean, stdev

import numpy as np

from check_kb10_score import MAPS, ORDERS, RIVALS, endpoint

ARMS = ('base', 'release')
MEASURES = ('delta_pp', 'early_pp', 'late_as_draw_pp', 'dash_pp', 'rock_pp')


def observe(row):
    kit, t = tuple(row['kit']), row['root']
    arms = {name: dict(endpoint(row[name]), dash=0, rock=0) for name in ARMS}
    a, b = (row[name]['tape'] for name in ARMS)
    if t == -1:
        assert row['base']['ticks'] == row['release']['ticks'] and arms['base'] == arms['release']
        assert np.array_equal(a, b)
        return arms
    assert 1 <= t <= 75 and t < min(len(a), len(b))
    assert np.array_equal(a[:t], b[:t])
    prior = a[t-1, 12:15]
    assert tuple(prior) == tuple(int(slot == 20) for slot in kit)
    original, changed = a[t], b[t]
    assert tuple(original[6:9]) == kit and original[2] == 0
    meteor, dash = 2 << kit.index(20), 2 << kit.index(2)
    code = int(original[1])
    assert code & meteor and code & dash
    expected = original.copy()
    expected[1] = code ^ meteor
    assert (int(original[22]) >> int(expected[1])) & 1
    assert np.array_equal(expected[:12], changed[:12]) and np.array_equal(expected[22:], changed[22:])
    for arm, packet in zip(ARMS, (original, changed), strict=True):
        assert (packet[12:15] >= 0).all()
        arms[arm]['dash'] = int(packet[12 + kit.index(2)] > 0)
        arms[arm]['rock'] = int(packet[12 + kit.index(9)] > 0)
    return arms


def points(counts):
    full = counts['wins'] - counts['losses']
    return (full, counts['early_wins'] - counts['early_losses'],
            full - counts['late_wins'] + counts['late_losses'],
            2 * counts['dash'], 2 * counts['rock'])


def summarize(rows):
    totals = {name: Counter() for name in ARMS}
    levels = Counter()
    paired = {key: [0] * MAPS for key in MEASURES}
    edits = better = worse = gains = losses = 0
    for level, edited, arms in rows:
        levels[level] += 1
        for name in ARMS:
            totals[name].update(arms[name])
        delta = [x-y for x, y in zip(points(arms['release']), points(arms['base']), strict=True)]
        for name, value in zip(MEASURES, delta, strict=True):
            paired[name][level] += value
        if edited:
            edits += 1
            better += int(delta[0] > 0)
            worse += int(delta[0] < 0)
            gains += int(delta[3] > 0)
            losses += int(delta[3] < 0)
    assert len(levels) == MAPS and len(set(levels.values())) == 1
    # Half points, averaged within each map over every assigned start.
    scale = 50 / levels[0]
    result = dict(starts=len(rows), edits=edits, better=better, worse=worse, equal=edits-better-worse,
                  dash_gain=gains, dash_loss=losses, **{k: dict(v) for k, v in totals.items()})
    for key, values in paired.items():
        result[key] = [scale * mean(values), 1.96 * scale * stdev(values) / sqrt(MAPS)]
    return result


def reconstruct(stream):
    if not __debug__:
        raise RuntimeError('KB11 reconstruction requires assertions')
    groups = defaultdict(list)
    seen = set()
    for row in stream:
        level, side, rival, order, t = (row[k] for k in ('map', 'side', 'rival', 'order', 'root'))
        assert all(type(x) is int for x in (level, side, order, t))
        assert 0 <= level < MAPS and side in (0, 1) and rival in RIVALS and 0 <= order < 6
        assert tuple(row['kit']) == ORDERS[order]
        key = level, side, rival, order
        assert key not in seen
        seen.add(key)
        pair = (level, t != -1, observe(row))
        for label in ('all', rival, f'seat{side}', f'order{order}'):
            groups[label].append(pair)
        if tuple(row['kit']) == (20, 2, 9):
            groups['order3/' + rival].append(pair)
    assert len(seen) == 2976 and len(groups) == 13
    return dict(games=2*len(seen), groups={label: summarize(rows) for label, rows in groups.items()})
