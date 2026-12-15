"""Independent scalar KB18 scoring on checked assignments and trimmed tapes."""
from collections import Counter, defaultdict
from math import sqrt
from statistics import mean, stdev

from check_kb14_score import MAPS, ORDERS, RIVALS, endpoint

EVENTS = ('beam', 'beam4', 'beam16', 'beam600')
MEASURES = ('delta_pp', 'early_pp', 'late_as_draw_pp') + tuple(name+'_pp' for name in EVENTS)


def events(tape, t, kit):
    """First attributable Beam after sampling, including the edited decision."""
    slot = kit.index(28)
    # A late edit can extend the +15 check beyond the tick-600 cutoff.
    for j in range(t, min(len(tape), max(150, t+16))):
        if tape[j, 12+slot] > 0 and tuple(tape[j, 6:9]) == kit:
            return j == t, j <= t+3, j <= t+15, j <= 149
    return (False,)*len(EVENTS)


def observation(row):
    t, kit = row['root'], ORDERS[row['order']]
    base, early = row['base'], row['early']
    a, b = base['tape'], early['tape']
    ca, pa = endpoint(base)
    cb, pb = endpoint(early)
    measures = [y-x for x, y in zip(pa, pb, strict=True)]
    delta = measures[0]
    counts = dict(edits=int(t != -1), better=int(delta > 0), worse=int(delta < 0),
                  equal=int(t != -1 and delta == 0), both_live=0, jump_start=0, same_activation=0)
    if t == -1:
        assert base['ticks'] == early['ticks'] and ca == cb and a.tobytes() == b.tobytes()
        left = right = (False,)*len(EVENTS)
    else:
        assert 32 <= t <= 149 and t < min(len(a), len(b))
        assert a[:t].tobytes() == b[:t].tobytes()
        expected = a[t].tolist()
        assert expected[1] in (0, 1) and tuple(expected[6:9]) == kit
        counts.update(jump_start=expected[1], both_live=int(t+1 < min(len(a), len(b))),
                      same_activation=int(expected[12:15] == b[t, 12:15].tolist()))
        expected[1] |= 2 << kit.index(28)
        assert expected[:12] == b[t, :12].tolist() and expected[22:] == b[t, 22:].tolist()
        left, right = events(a, t, kit), events(b, t, kit)
    for name, before, after in zip(EVENTS, left, right, strict=True):
        counts[name+'_base'] = int(before)
        counts[name+'_early'] = int(after)
        measures.append(100*(after-before))
    return row['map'], ca, cb, counts, measures


def summarize(rows):
    total, base, early = Counter(), Counter(), Counter()
    cells = defaultdict(Counter)
    for m, ca, cb, counts, measures in rows:
        base.update(ca)
        early.update(cb)
        total.update(counts)
        cells[m].update(dict(zip(MEASURES, measures, strict=True)))
    assert len(cells) == MAPS and len(rows) % MAPS == 0
    # A complete assignment has the same number of starts in each map.
    per_map = len(rows)//MAPS
    result = dict(starts=len(rows), base=dict(base), early=dict(early), **total)
    for name in MEASURES:
        sums = [cell[name] for cell in cells.values()]
        result[name] = [mean(sums)/per_map, 1.96*stdev(sums)/sqrt(MAPS)/per_map]
    return result


def reconstruct(stream):
    if not __debug__:
        raise RuntimeError('KB18 reconstruction requires assertions')
    seen, groups = set(), defaultdict(list)
    for row in stream:
        m, side, rival, order, t = (row[k] for k in ('map', 'side', 'rival', 'order', 'root'))
        assert all(type(i) is int for i in (m, side, order, t))
        assert 0 <= m < MAPS and side in (0, 1) and rival in RIVALS and 0 <= order < len(ORDERS)
        assert tuple(row['kit']) == ORDERS[order]
        key = m, side, rival, order
        assert key not in seen
        seen.add(key)
        values = observation(row)
        for label in ('all', rival, f'order{order}', f'seat{side}'):
            groups[label].append(values)
    assert len(seen) == 2976 and len(groups) == 11
    return dict(games=2*len(seen), groups={key: summarize(rows) for key, rows in groups.items()})
