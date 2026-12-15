"""Independent KC16 reconstruction from validated physical games. CPU only."""
from unittest.mock import patch

import numpy as np

from check_kc11_score import MAPS, contrast
import check_kc12_score as prior

PILOTS = ('founder', 'ordinary', 'mixed', 'standard', 'kc05', 'student', 'prior',
          'previous', 'pair', 'blend', 'stdblend')
RIVALS = ('dc', 'k2')
CANDIDATES = ('mixed', 'standard')  # Report both sets of contrasts. Only mixed is eligible.


def panel(stream):
    """Join physical seats, checking all shared worlds, rotations and map counts."""
    with patch.multiple(prior, PILOTS=PILOTS, RIVALS=RIVALS):
        return prior.panel(stream)


def decisions(groups):
    def margin(label, ref):
        return groups[label]['mixed']['minus_pp'][ref][0]

    def gain(ref, minimum):
        mean, width = groups['overall']['mixed']['minus_pp'][ref]
        return (mean >= minimum and mean > width and
                all(margin('overall/'+r, ref) > 0 for r in RIVALS))

    primary = gain('standard', 1)
    qualifies = (primary and all(gain(ref, 3) for ref in ('ordinary', 'kc05', 'blend'))
                 and all(margin('overall', ref) > 0 for ref in ('student', 'prior', 'previous', 'pair'))
                 and all(margin(f, 'founder') >= 0 for f in ('roll', 'bow'))
                 and all(margin(f, ref) >= -2 for f in ('other', 'brawl', 'brawl/all')
                         for ref in ('founder', 'ordinary')))
    return dict(primary=primary, passed=dict(mixed=qualifies), nominee='mixed' if qualifies else None)


def reconstruct(stream):
    data, subsets, weights = panel(stream)
    groups = {}
    for label, indices in subsets.items():
        ticks, points = data[:, indices, :].transpose(2, 0, 1)
        cell = groups[label] = {}
        # Counts always use physical games, including when scoring balances families.
        for name, t, y in zip(PILOTS, ticks, points, strict=True):
            row = cell[name] = dict(games=len(indices), timeouts=int((t == 10800).sum()))
            for prefix, mask in [('', t > 0), ('early_', t <= 600), ('late_', t >= 6960)]:
                counts = np.bincount(y[mask], minlength=3)
                for field, count in zip(('losses', 'draws', 'wins'), counts, strict=True):
                    row[prefix+field] = int(count)

        w = weights[indices] if label.split('/')[0] == 'overall' else np.ones(len(indices), int)
        mass = w.reshape(MAPS, -1).sum(1)
        assert (mass == mass[0]).all()
        per_map = int(mass[0])
        for field, key, values in [('score', 'minus_pp', points),
                                   ('late_as_draw', 'late_minus_pp', np.where(ticks >= 6960, 1, points))]:
            sums = (values*w).reshape(len(PILOTS), MAPS, -1).sum(2)
            for name, total in zip(PILOTS, sums, strict=True):
                cell[name][field] = int(total.sum()) / (2 * MAPS * per_map)
                if name in CANDIDATES:
                    cell[name][key] = {ref:contrast(total - other, per_map)
                                       for ref, other in zip(PILOTS, sums, strict=True)}
    return dict(groups=groups, **decisions(groups))
