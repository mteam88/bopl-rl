"""Independent KC14 audit on validated batches. No artifact or simulator access."""
from math import sqrt
from unittest.mock import patch

import numpy as np

import check_kc12_score as prior
from check_kc11_score import MAPS, contrast

PILOTS = ('founder', 'ordinary', 'mixed', 'coverage', 'kc05', 'student', 'prior',
          'oldblend', 'pair', 'blend', 'coverblend')
CANDIDATES = ('mixed', 'coverage', 'prior')
RIVALS = ('dc', 'k2')


def panel(stream):
    """Rebuild physical seat pairs and the 107 map-ordered KC13 groups."""
    with patch.object(prior, 'PILOTS', PILOTS):
        return prior.panel(stream)


def decisions(groups, rival_random_pp):
    def delta(label, actor, ref):
        return groups[label][actor]['minus_pp'][ref][0]

    def direct(actor, midpoint):
        for ref in ('ordinary', 'kc05', midpoint):
            mean, width = groups['overall'][actor]['minus_pp'][ref]
            if not (mean >= 3 and mean > width and
                    all(delta('overall/'+r, actor, ref) > 0 for r in RIVALS)):
                return False
        return (all(delta('overall', actor, ref) > 0 for ref in ('student', 'prior', 'pair')) and
                all(delta(f, actor, 'founder') >= 0 for f in ('roll', 'bow')) and
                all(delta(f, actor, ref) >= -2 for f in ('other', 'brawl', 'brawl/all')
                    for ref in ('ordinary', 'founder')))

    mean, width = groups['roll/random']['coverage']['minus_pp']['mixed']
    allocation = (mean >= 2 and mean > width and
                  all(rival_random_pp[r][0] > 0 for r in RIVALS) and
                  delta('overall', 'coverage', 'mixed') > 0 and
                  all(delta(f, 'coverage', 'mixed') >= -2 for f in ('roll/counter', 'bow')))
    passed = dict(mixed=direct('mixed', 'blend'), coverage=direct('coverage', 'coverblend'))
    preferred = ('coverage', 'mixed') if allocation else ('mixed', 'coverage')
    nominee = next((name for name in preferred if passed[name]), None)
    return dict(allocation=allocation, passed=passed, nominee=nominee)


def roll_effects(data, subsets):
    # The independent panel sorts worlds by map and validates one counter per map.
    random = np.asarray(subsets['roll/random']).reshape(MAPS, 36)
    counter = np.asarray(subsets['roll/counter']).reshape(MAPS, 12)
    interactions = {}
    rivals = {}
    for actor, ref in [('coverage', 'mixed'), ('prior', 'oldblend')]:
        delta = data[PILOTS.index(actor), :, 1] - data[PILOTS.index(ref), :, 1]
        # Bring both terms to the same denominator before pairing within map.
        swing = delta[random].sum(1) - 3 * delta[counter].sum(1)
        interactions[actor] = contrast(swing, 36)
        if actor == 'coverage':
            for rival in RIVALS:
                hit = np.isin(random, subsets['roll/'+rival])
                n = hit.sum(1)
                assert np.isin(n, (12, 24)).all() and n.sum() == 2232
                # Ratio of totals. Center cluster sums using each map's actual mass.
                totals = 50 * (delta[random] * hit).sum(1)
                mean = int(totals.sum()) / 2232
                width = 1.96 * (totals - n*mean).std(ddof=1) / (sqrt(MAPS) * 18)
                rivals[rival] = [mean, float(width)]
    return interactions, rivals


def reconstruct(stream):
    data, subsets, weights = panel(stream)
    groups = {}
    for label, indices in subsets.items():
        ticks, points = data[:, indices, :].transpose(2, 0, 1)
        w = weights[indices] if label.split('/')[0] == 'overall' else np.ones(len(indices), int)
        mass = w.reshape(MAPS, -1).sum(axis=1)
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
            maps = (values * w).reshape(len(PILOTS), MAPS, -1).sum(axis=2)
            for i, name in enumerate(PILOTS):
                cell[name][field] = int(maps[i].sum()) / (2 * MAPS * per_map)
                if name in CANDIDATES:
                    cell[name][key] = {ref: contrast(maps[i] - maps[j], per_map)
                                       for j, ref in enumerate(PILOTS)}
    interactions, rivals = roll_effects(data, subsets)
    return dict(groups=groups, interactions=interactions, rival_random_pp=rivals,
                **decisions(groups, rivals))
