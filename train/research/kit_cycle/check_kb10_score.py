"""Independent KB10 reconstruction on verified, trimmed pairs. No simulator imports."""
from collections import Counter, defaultdict
from itertools import permutations
from math import sqrt
from statistics import mean, stdev

import numpy as np

ORDERS = tuple(permutations((9, 20, 2)))
RIVALS = ('dc', 'r2')
MAPS = 124
ARMS = ('base', 'early')
TURN = ('same_activation', 'both_continue', 'aim_changed', 'buttons_changed',
        'rival_changed', 'repeat_base', 'repeat_early', 'over45', 'same_buttons',
        'aim_changed_same_buttons')


def endpoint(game):
    t, w = game['ticks'], game['outcome']
    assert type(t) is int and 1 <= t <= 10800 and w in ('a', 'b', 'draw')
    assert t < 10800 or w == 'draw'
    assert game['tape'].shape == ((t + 3)//4, 24)
    return dict(wins=int(w == 'a'), losses=int(w == 'b'), draws=int(w == 'draw'),
                timeouts=int(t == 10800), early_wins=int(w == 'a' and t <= 600),
                early_losses=int(w == 'b' and t <= 600), late_wins=int(w == 'a' and t >= 6960),
                late_losses=int(w == 'b' and t >= 6960))


def feedback(base, early, root):
    """Only an edit with two live successors contributes next-decision events."""
    events = dict.fromkeys(TURN, 0)
    if root == -1:
        assert np.array_equal(base, early)
        return events
    assert 0 <= root < min(75, len(base), len(early))
    assert np.array_equal(base[:root], early[:root])
    b, e = int(base[root, 1]), int(early[root, 1])
    assert (e & b) == e and b != e and (b & 1) == (e & 1)
    assert (e & 14) in (2, 4, 8)
    dropped = b ^ e
    events['same_activation'] = int(np.array_equal(base[root, 12:15], early[root, 12:15]))
    if min(len(base), len(early)) == root + 1:
        return events
    events['both_continue'] = 1
    left, right = base[root+1], early[root+1]
    x, y = int(left[0]), int(right[0])
    events['aim_changed'] = int(x != y)
    if x and y:
        arc = min(abs(x-y), 255-abs(x-y))
        events['over45'] = int(8*arc > 255)
    events['buttons_changed'] = int(left[1] != right[1])
    events['same_buttons'] = int(left[1] == right[1])
    events['aim_changed_same_buttons'] = int(x != y and left[1] == right[1])
    events['rival_changed'] = int(not np.array_equal(left[3:6], right[3:6]))
    for arm, row in zip(ARMS, (left, right), strict=True):
        events['repeat_'+arm] = int(bool(int(row[1]) & dropped))
    return events


def summarize(rows):
    counts = {arm: Counter() for arm in ARMS}
    follow = Counter()
    edits = better = worse = 0
    measures = ('delta_pp', 'early_pp', 'late_as_draw_pp', 'repeat_pp')
    paired = {key: [0]*MAPS for key in measures}
    starts = Counter()
    for m, changed, arms, events in rows:
        starts[m] += 1
        follow.update(events)
        for arm in ARMS:
            counts[arm].update(arms[arm])
        def points(key):
            v = arms[key]
            full = v['wins'] - v['losses']
            return (full, v['early_wins'] - v['early_losses'],
                    full - v['late_wins'] + v['late_losses'], 2*events['repeat_'+key])
        delta = [a-b for a, b in zip(points('early'), points('base'), strict=True)]
        for key, value in zip(measures, delta, strict=True):
            paired[key][m] += value
        if changed:
            edits += 1
            better += int(delta[0] > 0)
            worse += int(delta[0] < 0)
        else:
            assert arms['base'] == arms['early']
    assert len(starts) == MAPS and len(set(starts.values())) == 1
    # Each unit of signed score is half a win. Repetition already has double weight.
    factor = 50 / starts[0]
    out = dict(starts=len(rows), edits=edits, better=better, worse=worse, equal=edits-better-worse,
               base=dict(counts['base']), early=dict(counts['early']), **follow)
    for name, values in paired.items():
        out[name] = [factor*mean(values), 1.96*factor*stdev(values)/sqrt(MAPS)]
    return out


def reconstruct(stream):
    if not __debug__:
        raise RuntimeError('KB10 reconstruction requires assertions')
    groups = defaultdict(list)
    seen = set()
    for row in stream:
        level, side, rival, order, t = (row[k] for k in ('map', 'side', 'rival', 'order', 'root'))
        assert all(type(x) is int for x in (level, side, order, t))
        assert 0 <= level < MAPS and side in (0, 1) and rival in RIVALS and 0 <= order < 6
        assert tuple(row['kit']) == ORDERS[order] and -1 <= t < 75
        key = level, side, rival, order
        assert key not in seen
        seen.add(key)
        arms = {name: endpoint(row[name]) for name in ARMS}
        if t == -1:
            assert row['base']['ticks'] == row['early']['ticks']
        details = feedback(row['base']['tape'], row['early']['tape'], t)
        for label in ('all', rival, f'seat{side}', f'order{order}'):
            groups[label].append((level, t >= 0, arms, details))
    assert len(seen) == 2976 and len(groups) == 11
    return dict(games=2*len(seen), groups={name: summarize(rows) for name, rows in groups.items()})
