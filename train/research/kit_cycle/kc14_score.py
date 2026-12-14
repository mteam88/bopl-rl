"""KC14. Reuse the complete KC13 panel and change the assignment contrast."""
from unittest.mock import patch

import numpy as np

import kc12_score as previous
from kc09_score import COUNTER, MAPS, ORDERS, contrast, need
from kc11_score import BLOCKS

PILOTS = ('founder', 'ordinary', 'mixed', 'coverage', 'kc05', 'student', 'prior',
          'oldblend', 'pair', 'blend', 'coverblend')
RIVALS = ('dc', 'k2')
CANDIDATES = ('mixed', 'coverage', 'prior')


def difference(raw, actor, ref):
    return raw[PILOTS.index(actor)] - raw[PILOTS.index(ref)]


def interactions(cells):
    random, _, n = cells['roll/random']
    counter, _, m = cells['roll/counter']
    need((n, m) == (36, 12), 'Roll split')
    paired = random - 3*counter
    return {actor: contrast(difference(paired, actor, ref), n)
            for actor, ref in [('coverage', 'mixed'), ('prior', 'oldblend')]}


def pooled(counts, delta):
    """Per-rival games are uneven across maps. Linearize the ratio of totals."""
    need(counts.shape == delta.shape == (MAPS,) and np.isin(counts, [12, 24]).all()
         and counts.sum() == 2232, 'rival support')
    points = 50*delta
    mean = points.sum()/counts.sum()
    residual = points - counts*mean
    width = 1.96*residual.std(ddof=1)/(MAPS**0.5 * counts.mean())
    return [float(mean), float(width)]


def gates(cells, rivals):
    def clears(label, actor, ref, minimum=None, lower=False):
        raw, _, per_map = cells[label]
        d = difference(raw, actor, ref)
        total = int(d.sum())
        if minimum is None:
            return total > 0
        if 50*total < minimum*MAPS*per_map:
            return False
        if not lower:
            return True
        variance = MAPS*int(d @ d) - total**2
        return total > 0 and (50*total)**2 * (MAPS-1) > 98**2 * variance

    allocation = (clears('roll/random', 'coverage', 'mixed', 2, lower=True)
                  and all(rivals[r][0] > 0 for r in RIVALS)
                  and clears('overall', 'coverage', 'mixed')
                  and all(clears(k, 'coverage', 'mixed', -2) for k in ('roll/counter', 'bow')))

    def direct(actor, midpoint):
        return (all(clears('overall', actor, ref, 3, lower=True)
                    and all(clears(f'overall/{r}', actor, ref) for r in RIVALS)
                    for ref in ('ordinary', 'kc05', midpoint))
                and all(clears('overall', actor, ref) for ref in ('student', 'prior', 'pair'))
                and all(clears(f, actor, 'founder', 0) for f in ORDERS)
                and all(clears(f, actor, ref, -2) for f in ('other', 'brawl', 'brawl/all')
                        for ref in ('ordinary', 'founder')))

    passed = dict(mixed=direct('mixed', 'blend'), coverage=direct('coverage', 'coverblend'))
    preference = ('coverage', 'mixed') if allocation else ('mixed', 'coverage')
    nominee = next((name for name in preference if passed[name]), None)
    return dict(passed=passed, allocation=allocation, nominee=nominee, rival_random_pp=rivals)


def score(stream):
    # The inherited scorer checks complete world, seat, order and actor pairing.
    # Keep the two extra uneven subsets separate from its balanced map summaries.
    counts = np.zeros((len(RIVALS), 2, MAPS), dtype=np.int64)
    signed = np.zeros_like(counts)

    def track():
        for batch in stream:
            yield batch
            family, actor, rival, rows = batch
            if family != 'roll' or actor not in ('mixed', 'coverage'):
                continue
            i, j = RIVALS.index(rival), int(actor == 'coverage')
            for row in rows:
                offset = 3*(1-row['side'])
                if tuple(row['kits'][offset:offset+3]) != COUNTER['roll']:
                    counts[i, j, row['map']] += 1
                    signed[i, j, row['map']] += {'a': 1, 'b': -1, 'draw': 0}[row['outcome']]

    def decide(cells):
        need(np.array_equal(counts[:, 0], counts[:, 1]) and (counts.sum(0) == 36).all(), 'rival pairing')
        delta = signed[:, 1] - signed[:, 0]
        raw = cells['roll/random'][0]
        need(np.array_equal(delta.sum(0), difference(raw, 'coverage', 'mixed')), 'rival totals')
        return gates(cells, {r: pooled(counts[i, 0], delta[i]) for i, r in enumerate(RIVALS)})

    with patch.multiple(previous, PILOTS=PILOTS, CANDIDATES=CANDIDATES, RIVALS=RIVALS,
                        interactions=interactions, gates=decide):
        return previous.score(track())
