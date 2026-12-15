"""Independent KB14 arithmetic on validated paired tapes. Standard library only."""
from collections import Counter, defaultdict
from itertools import permutations
from math import sqrt
from statistics import mean, stdev

ORDERS = tuple(permutations((16, 28, 14)))
RIVALS = ('dc', 'r2')
MAPS = 124
ARMS = ('base', 'early')
MEASURES = ('delta_pp', 'early_pp', 'late_as_draw_pp', 'roll_pp', 'quiet_pp', 'active_pp')


def endpoint(game):
    ticks, result = game['ticks'], game['outcome']
    assert type(ticks) is int and 1 <= ticks <= 10800 and result in ('a', 'b', 'draw')
    assert game['tape'].shape == ((ticks+3)//4, 24)
    assert ticks < 10800 or result == 'draw'
    win, loss = result == 'a', result == 'b'
    counts = dict(wins=int(win), losses=int(loss), draws=int(result == 'draw'),
                  timeouts=int(ticks == 10800), early_wins=int(win and ticks <= 600),
                  early_losses=int(loss and ticks <= 600), late_wins=int(win and ticks >= 6960),
                  late_losses=int(loss and ticks >= 6960))
    # Centered win points. Replacing unresolved or late finishes with draws yields zero.
    points = {'a': 50, 'draw': 0, 'b': -50}[result]
    return counts, (points, points if ticks <= 600 else 0, points if ticks < 6960 else 0)


def observation(row):
    """Count incidence once even when a four-tick window includes several activations."""
    t = row['root']
    base, early = row['base'], row['early']
    a, b = base['tape'], early['tape']
    ca, pa = endpoint(base)
    cb, pb = endpoint(early)
    delta, first, recoded = (x-y for x, y in zip(pb, pa, strict=True))
    changed = t == 31
    if not changed:
        assert t == -1 and base['ticks'] == early['ticks'] and ca == cb
        assert a.tobytes() == b.tobytes()
        left = right = quiet = False
    else:
        assert t < min(len(a), len(b)) and a[:t].tobytes() == b[:t].tobytes()
        slot = ORDERS[row['order']].index(16)
        expected = a[t].tolist()
        assert expected[1] in (0, 1)
        expected[1] |= 2 << slot
        assert expected[:12] == b[t, :12].tolist() and expected[22:] == b[t, 22:].tolist()
        left, right = int(a[t, 12+slot]) > 0, int(b[t, 12+slot]) > 0
        quiet = not any(any(events) for events in a[:t, 17:20].tolist())
    counts = dict(edits=int(changed), better=int(delta > 0), worse=int(delta < 0),
                  equal=int(changed and delta == 0), roll_base=int(left), roll_early=int(right),
                  roll_gains=int(right and not left), roll_losses=int(left and not right),
                  quiet_edits=int(quiet))
    measures = delta, first, recoded, 100*(right-left), delta if quiet else 0, 0 if quiet else delta
    return row['map'], ca, cb, counts, measures


def summarize(rows):
    cells = defaultdict(list)
    total, base, early = Counter(), Counter(), Counter()
    for m, ca, cb, counts, values in rows:
        base.update(ca)
        early.update(cb)
        total.update(counts)
        cells[m].append(values)
    assert len(cells) == MAPS and len({len(cell) for cell in cells.values()}) == 1
    out = dict(starts=len(rows), base=dict(base), early=dict(early), **total)
    for i, name in enumerate(MEASURES):
        # Every start contributes, including zeros outside a subgroup or without an edit.
        by_map = [mean(v[i] for v in cell) for cell in cells.values()]
        out[name] = [float(mean(by_map)), 1.96*stdev(by_map)/sqrt(MAPS)]
    return out


def reconstruct(stream):
    if not __debug__:
        raise RuntimeError('KB14 reconstruction requires assertions')
    seen, groups = set(), defaultdict(list)
    for row in stream:
        m, side, rival, order, t = (row[k] for k in ('map', 'side', 'rival', 'order', 'root'))
        assert all(type(i) is int for i in (m, side, order, t))
        assert 0 <= m < MAPS and side in (0, 1) and rival in RIVALS and 0 <= order < len(ORDERS)
        assert tuple(row['kit']) == ORDERS[order] and t in (-1, 31)
        key = m, side, rival, order
        assert key not in seen
        seen.add(key)
        values = observation(row)
        for label in ('all', rival, f'order{order}', f'seat{side}'):
            groups[label].append(values)
    assert len(seen) == 2976 and len(groups) == 11
    return dict(games=2*len(seen), groups={key: summarize(rows) for key, rows in groups.items()})
