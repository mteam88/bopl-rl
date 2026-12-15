"""Independent KB17 arithmetic using integer map totals for every matched arm."""
from collections import Counter, defaultdict
from math import sqrt

PILOTS = ('mixed7', 'ordinary7', 'mixed8', 'ordinary8')
CONDITIONS = ('supported', 'missing')
RIVALS = ('dc', 'r2')
MAPS = 124
FIELDS = ('supported', 'missing', 'interaction', 'early', 'late_draw')


def interval(values, starts):
    """Equal starts per map, with the pair means summed before taking the width."""
    assert len(values) == MAPS and starts % MAPS == 0
    total = sum(values)
    spread = MAPS * sum(x*x for x in values) - total*total
    return [total / starts, 1.96 * sqrt(spread / (MAPS-1)) / starts]


def summarize(rows):
    points = defaultdict(Counter)
    counts = defaultdict(Counter)
    shifts = defaultdict(Counter)
    for m, pilot, condition, outcome, ticks in rows:
        c = counts[condition, pilot]
        c[outcome] += 1
        c['timeouts'] += int(ticks == 10800)
        score = {'a': 50, 'b': -50, 'draw': 0}[outcome]
        # A draw contributes zero after centering. Keep every start in each numerator.
        sign = 1 if pilot.startswith('mixed') else -1
        totals = points[pilot[-1], m]
        totals[condition] += sign*score
        change = sign*score if condition == 'missing' else -sign*score
        shifts[pilot][m] += sign*change
        totals['interaction'] += change
        if ticks <= 600:
            totals['early'] += change
        if ticks < 6960:
            totals['late_draw'] += change

    n = len(rows)//8
    raw = {}
    for condition in CONDITIONS:
        raw[condition] = {}
        for pilot in PILOTS:
            c = counts[condition, pilot]
            assert c['a'] + c['b'] + c['draw'] == n
            raw[condition][pilot] = dict(wins=c['a'], losses=c['b'], draws=c['draw'],
                                         timeouts=c['timeouts'], score_pct=(100*c['a'] + 50*c['draw'])/n)
    effects = {}
    for pair, seeds in [('ks07', '7'), ('ks08', '8'), ('mean', '78')]:
        effects[pair] = {}
        for field in FIELDS:
            values = [sum(points[s, m][field] for s in seeds) for m in range(MAPS)]
            effects[pair][field] = interval(values, n*len(seeds))
    delta = {p: interval([shifts[p][m] for m in range(MAPS)], n) for p in PILOTS}
    return dict(starts=n, raw=raw, effects_pp=effects, change_pp=delta)


def reconstruct(stream):
    if not __debug__:
        raise RuntimeError('KB17 reconstruction requires assertions')
    seen, cells = set(), defaultdict(list)
    for row in stream:
        b, m, side, ticks = (row[k] for k in ('block', 'map', 'side', 'ticks'))
        pilot, rival, condition, outcome = (row[k] for k in ('pilot', 'rival', 'condition', 'outcome'))
        assert all(type(x) is int for x in (b, m, side, ticks))
        assert 0 <= b < 4 and 0 <= m < MAPS and side in (0, 1)
        assert pilot in PILOTS and rival == RIVALS[b % 2] and condition in CONDITIONS
        assert 1 <= ticks <= 10800 and outcome in ('a', 'b', 'draw')
        assert ticks < 10800 or outcome == 'draw'
        key = b, m, side, pilot, condition
        assert key not in seen
        seen.add(key)
        for label in ('all', rival, f'seat{side}', f'block{b//2}'):
            cells[label].append((m, pilot, condition, outcome, ticks))
    assert len(seen) == 7936 and len(cells) == 7
    groups = {label: summarize(rows) for label, rows in cells.items()}

    def interaction(label, pair):
        return groups[label]['effects_pp'][pair]['interaction']

    estimate, width = interaction('all', 'mean')
    prioritize = (estimate + width < 0
                  and all(interaction('all', p)[0] < 0 for p in ('ks07', 'ks08'))
                  and all(interaction(r, 'mean')[0] < 0 for r in RIVALS))
    return dict(games=len(seen), groups=groups, prioritize=prioritize)
