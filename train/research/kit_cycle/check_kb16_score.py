"""Independent KB16 reconstruction on validated pairs, with scalar button counts."""
from collections import Counter, defaultdict
from math import sqrt
from statistics import mean, stdev

from check_kb14_score import ARMS, MAPS, ORDERS, RIVALS, endpoint

EVENTS = ('roll', 'other', 'next_roll', 'roll4')
MEASURES = ('delta_pp', 'early_pp', 'late_as_draw_pp', 'jump_on_pp', 'jump_off_pp') + tuple(k+'_pp' for k in EVENTS)


def events(tape, t, slot):
    """Only observed activations count. A short tape can still contribute one."""
    now = tape[t, 12:15].tolist()
    other = any(n > 0 for i, n in enumerate(now) if i != slot)
    request = t+1 < len(tape) and bool(int(tape[t+1, 1]) & (2 << slot))
    roll4 = any(n > 0 for n in tape[t:t+4, 12+slot].tolist())
    return now[slot] > 0, other, request, roll4


def observation(row):
    t = row['root']
    base, early = row['base'], row['early']
    a, b = base['tape'], early['tape']
    ca, pa = endpoint(base)
    cb, pb = endpoint(early)
    delta, first, recoded = (x-y for x, y in zip(pb, pa, strict=True))
    edited = t != -1
    counts = dict(edits=int(edited), better=int(delta > 0), worse=int(delta < 0),
                  equal=int(edited and delta == 0), both_live=0, jump_start=0, same_activation=0)
    if edited:
        assert 31 <= t <= 59 and t < min(len(a), len(b))
        assert a[:t].tobytes() == b[:t].tobytes()
        slot = ORDERS[row['order']].index(16)
        bit = 2 << slot
        expected = a[t].tolist()
        code = expected[1]
        assert (code & bit) and (code & (14 ^ bit))
        expected[1] = code & ~bit
        assert expected[:12] == b[t, :12].tolist() and expected[22:] == b[t, 22:].tolist()
        counts.update(both_live=int(min(len(a), len(b)) > t+1), jump_start=code & 1,
                      same_activation=int(expected[12:15] == b[t, 12:15].tolist()))
        left, right = events(a, t, slot), events(b, t, slot)
    else:
        assert base['ticks'] == early['ticks'] and ca == cb and a.tobytes() == b.tobytes()
        left = right = (False,)*len(EVENTS)
    # Centered results are already in points. Keep all assigned starts in each split.
    on = delta if counts['jump_start'] else 0
    measures = [delta, first, recoded, on, delta-on]
    for name, before, after in zip(EVENTS, left, right, strict=True):
        counts[name+'_base'] = int(before)
        counts[name+'_early'] = int(after)
        measures.append(100*(after-before))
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
        # Unchanged pairs contribute zero to the numerator and one to the denominator.
        by_map = [mean(v[i] for v in cell) for cell in cells.values()]
        out[name] = [float(mean(by_map)), 1.96*stdev(by_map)/sqrt(MAPS)]
    return out


def reconstruct(stream):
    if not __debug__:
        raise RuntimeError('KB16 reconstruction requires assertions')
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
