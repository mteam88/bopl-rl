"""KC16 exact mixed vs standard and single-actor gates on paired map sums."""
from unittest.mock import patch

import kc12_score as previous
from kc09_score import COUNTER, MAPS, ORDERS, need
from kc11_score import BLOCKS

PILOTS = ('founder', 'ordinary', 'mixed', 'standard', 'kc05', 'student', 'prior',
          'previous', 'pair', 'blend', 'stdblend')
RIVALS = ('dc', 'k2')
CANDIDATES = ('mixed', 'standard')


def gates(cells):
    def clears(label, ref, minimum=None, lower=False):
        raw, _, per_map = cells[label]
        delta = raw[PILOTS.index('mixed')] - raw[PILOTS.index(ref)]
        total = int(delta.sum())
        if minimum is None:
            return total > 0
        if 50*total < minimum*MAPS*per_map:
            return False
        if not lower:
            return True
        variance = MAPS*int(delta @ delta) - total**2
        return total > 0 and (50*total)**2 * (MAPS-1) > 98**2 * variance

    def gain(ref, minimum):
        return (clears('overall', ref, minimum, lower=True)
                and all(clears(f'overall/{r}', ref) for r in RIVALS))

    primary = gain('standard', 1)
    passed = (primary and all(gain(ref, 3) for ref in ('ordinary', 'kc05', 'blend'))
              and all(clears('overall', ref) for ref in ('student', 'prior', 'previous', 'pair'))
              and all(clears(f, 'founder', 0) for f in ORDERS)
              and all(clears(f, ref, -2) for f in ('other', 'brawl', 'brawl/all')
                      for ref in ('ordinary', 'founder')))
    return dict(primary=primary, passed=dict(mixed=passed), nominee='mixed' if passed else None)


def score(stream):
    # Reuse the paired world and map checks. KC16 has no interaction gate.
    with patch.multiple(previous, PILOTS=PILOTS, CANDIDATES=CANDIDATES, RIVALS=RIVALS,
                        interactions=lambda cells: {}, gates=gates):
        result = previous.score(stream)
    need(result.pop('interactions') == {}, 'unexpected contrast')
    return result
