"""Independent KC12 reconstruction from validated batches. No native code or model access."""
from unittest.mock import patch

import numpy as np

import check_kc11_score as old


PILOTS = ('founder', 'ordinary', 'mixed', 'targeted', 'kc05', 'student', 'prior', 'oldblend',
          'pair', 'blend', 'targetblend')
RIVALS = ('dc', 'k2')
CANDIDATES = ('mixed', 'targeted', 'prior')
BOW = ('bow', 'bow/dc', 'bow/k2')


def panel(stream):
    """Recover the Cartesian product from physical seats using the frozen KC11 checker."""
    if not __debug__:
        raise RuntimeError('KC12 check requires assertions')
    with patch.multiple(old, PILOTS=PILOTS, RIVALS=RIVALS):
        data, subsets, weights = old.panel(stream)
    for label in BOW:
        for half, orders in [('first', range(3)), ('last', range(3, 6))]:
            # Restore map order after combining the three permutations.
            indices = sorted(i for j in orders for i in subsets[f'{label}/order{j}'])
            assert len(indices) == old.MAPS * (24 if label == 'bow' else 12)
            subsets[f'{label}/{half}'] = indices
    assert len(subsets) == 107
    return data, subsets, weights


def decisions(groups):
    def delta(label, actor, ref):
        return groups[label][actor]['minus_pp'][ref][0]

    def direct(actor, midpoint):
        for ref in ('ordinary', 'kc05', midpoint):
            mean, width = groups['overall'][actor]['minus_pp'][ref]
            if not (mean >= 3 and mean > width and
                    all(delta(f'overall/{r}', actor, ref) > 0 for r in RIVALS)):
                return False
        return (all(delta('overall', actor, ref) > 0 for ref in ('student', 'prior', 'pair')) and
                all(delta(f, actor, 'founder') >= 0 for f in ('roll', 'bow')) and
                all(delta(f, actor, ref) >= -2 for f in ('other', 'brawl', 'brawl/all')
                    for ref in ('ordinary', 'founder')))

    mean, width = groups['bow/last']['targeted']['minus_pp']['mixed']
    allocation = (mean >= 2 and mean > width and
                  all(delta(f'bow/{r}/last', 'targeted', 'mixed') > 0 for r in RIVALS) and
                  delta('overall', 'targeted', 'mixed') > 0 and
                  all(delta(f, 'targeted', 'mixed') >= -2 for f in ('roll', 'bow/first')))
    passed = dict(mixed=direct('mixed', 'blend'), targeted=direct('targeted', 'targetblend'))
    preferred = ('targeted', 'mixed') if allocation else ('mixed', 'targeted')
    nominee = next((name for name in preferred if passed[name]), None)
    return dict(allocation=allocation, passed=passed, nominee=nominee)


def reconstruct(stream):
    data, subsets, weights = panel(stream)
    groups, halves = {}, {}
    for label, indices in subsets.items():
        ticks, points = data[:, indices, :].transpose(2, 0, 1)
        w = weights[indices] if label.split('/')[0] == 'overall' else np.ones(len(indices), int)
        mass = w.reshape(old.MAPS, -1).sum(axis=1)
        assert np.all(mass == mass[0])
        per_map = int(mass[0])
        cell = groups[label] = {}
        for i, name in enumerate(PILOTS):
            row = cell[name] = dict(games=len(indices), timeouts=int((ticks[i] == 10800).sum()))
            for value, field in enumerate(('losses', 'draws', 'wins')):
                mask = points[i] == value
                row[field] = int(mask.sum())
                row['early_' + field] = int((mask & (ticks[i] <= 600)).sum())
                row['late_' + field] = int((mask & (ticks[i] >= 6960)).sum())
        for field, key, values in [('score', 'minus_pp', points),
                                   ('late_as_draw', 'late_minus_pp', np.where(ticks >= 6960, 1, points))]:
            maps = (values * w).reshape(len(PILOTS), old.MAPS, -1).sum(axis=2)
            for i, name in enumerate(PILOTS):
                cell[name][field] = int(maps[i].sum()) / (2 * old.MAPS * per_map)
                if name in CANDIDATES:
                    cell[name][key] = {ref: old.contrast(maps[i] - maps[j], per_map)
                                       for j, ref in enumerate(PILOTS)}
            if field == 'score' and label.endswith(('/first', '/last')):
                halves[label] = dict(zip(PILOTS, maps, strict=True))

    interactions = {}
    for label in BOW:
        first, last = halves[label + '/first'], halves[label + '/last']
        # Pair the two halves on each map before taking a standard error.
        swing = {a: last[a] - first[a] for a in PILOTS}
        n = 24 if label == 'bow' else 12
        interactions[label] = dict(targeted=old.contrast(swing['targeted'] - swing['mixed'], n),
                                   prior=old.contrast(swing['oldblend'] - swing['prior'], n))
    return dict(groups=groups, interactions=interactions, **decisions(groups))
