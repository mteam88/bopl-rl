"""Independent KC11 scoring from validated batches. No model or artifact access."""
from collections import Counter, defaultdict
from itertools import permutations
from math import sqrt

import numpy as np


PILOTS = ('founder', 'ordinary', 'mixed', 'roll', 'bow', 'kc05', 'student', 'prior', 'blend', 'pair')
RIVALS = ('dc', 'r2')
TARGETS = {'roll': (16, 28, 14), 'bow': (4, 37, 26)}
COUNTERS = {'roll': (3, 2, 10), 'bow': (4, 2, 30)}
BRAWL = ((9, 20, 2), (20, 6, 2), (9, 37, 2), (20, 11, 2))
ORIGINAL = {tuple(sorted(kit)): kit for kit in BRAWL}
MAPS = 124


def decisions(groups):
    # Each mean comes from one division after integer weighting and subtraction.
    def delta(label, actor, ref):
        return groups[label][actor]['minus_pp'][ref][0]

    def gain(label, actor, ref, minimum):
        value, half = groups[label][actor]['minus_pp'][ref]
        return (value >= minimum and value > half and
                all(delta(f'{label}/{r}', actor, ref) > 0 for r in RIVALS))

    teachers = {}
    for f in TARGETS:
        teachers[f] = (gain(f, f, 'mixed', 2) and delta(f, f, 'ordinary') >= 3 and
                       all(delta(f'{f}/order{i}', f, 'founder') >= -5 for i in range(6)))
    mixed = (all(gain('overall', 'mixed', ref, 3) for ref in ('ordinary', 'kc05', 'blend')) and
             all(delta('overall', 'mixed', ref) > 0 for ref in ('student', 'prior')) and
             all(delta(f, 'mixed', 'founder') >= 0 for f in TARGETS) and
             all(delta(f, 'mixed', ref) >= -2 for f in ('other', 'brawl')
                 for ref in ('ordinary', 'founder')))
    return dict(mixed=mixed), teachers


def panel(stream):
    """Recover worlds from physical seats. Expand their full Cartesian product afresh."""
    worlds = {}
    games = {name: {} for name in PILOTS}
    for family, actor, rival, rows in stream:
        assert family in (*TARGETS, 'other', 'brawl') and rival in RIVALS and len(rows) == 248
        played = games[actor]
        for row in rows:
            m, seat, seed, t = (row[k] for k in ('map', 'side', 'seed', 'ticks'))
            assert all(type(v) is int for v in (m, seat, seed, t))
            assert 0 <= m < MAPS and seat in (0, 1) and 1 <= t <= 10800
            slots = tuple(row['kits'])
            assert len(slots) == 6
            kit, enemy = (slots[3:], slots[:3]) if seat else (slots[:3], slots[3:])
            assert kit == tuple(row['a_kit'])
            if family == 'brawl':
                base = ORIGINAL[tuple(sorted(kit))]
            else:
                base = TARGETS.get(family, kit)
            world = m, family, rival, base, enemy
            assert worlds.setdefault(seed, world) == world
            key = seed, seat, kit
            assert key not in played
            played[key] = t, {'a': 2, 'draw': 1, 'b': 0}[row['outcome']]

    counts, fixed, brawls = Counter(), Counter(), Counter()
    subsets = defaultdict(list)
    starts, weights = [], []
    # Each subset preserves map order. This makes the cluster reduction independent
    # of stream order, including changes to batch, actor and seat order.
    for seed, (m, family, rival, base, enemy) in sorted(worlds.items(), key=lambda x: x[1][0]):
        counts[m, family, rival] += 1
        if family == 'brawl':
            brawls[m, rival, base] += 1
        elif family in TARGETS and enemy == COUNTERS[family]:
            fixed[m, family] += 1
        orders = [base] if family == 'other' else permutations(base)
        for order, kit in enumerate(orders):
            for seat in (0, 1):
                labels = [family, f'{family}/{rival}', f'{family}/seat{seat}']
                if family == 'brawl':
                    idx = BRAWL.index(base)
                    labels = labels + [f'brawl/kit{idx}'] if order == 0 else []
                    labels += ['brawl/all', f'brawl/order{order}', f'brawl/dash{kit.index(2)}',
                               f'brawl/kit{idx}/order{order}']
                else:
                    labels += ['overall', f'overall/{rival}']
                    if family in TARGETS:
                        labels += [f'{family}/order{order}', f'{family}/{rival}/order{order}',
                                   family + ('/counter' if enemy == COUNTERS[family] else '/random')]
                for label in labels:
                    subsets[label].append(len(starts))
                starts.append((seed, seat, kit))
                weights.append(3 if family == 'other' else 2)
    for m in range(MAPS):
        for f in TARGETS:
            assert fixed[m, f] == 1
        for r in RIVALS:
            assert all(counts[m, f, r] == n for f, n in zip(('roll', 'bow', 'other', 'brawl'),
                                                            (2, 2, 8, 4), strict=True))
            assert all(brawls[m, r, kit] == 1 for kit in BRAWL)
    assert len(worlds) == 3968 and len(starts) == 27776 and len(subsets) == 101
    expected = set(starts)
    assert all(played.keys() == expected for played in games.values())
    data = np.array([[games[p][k] for k in starts] for p in PILOTS], dtype=np.int64)
    return data, subsets, np.array(weights)


def contrast(difference, per_map):
    """Convert summed half-points per map to percentage points and paired 1.96 SE."""
    total = int(difference.sum())
    # Center in integers so an exactly zero lower bound cannot turn positive
    # through floating-point subtraction of the sample mean.
    centered = MAPS * difference - total
    spread = sqrt(int(centered @ centered) / (MAPS * (MAPS - 1)))
    return [50 * total / (MAPS * per_map), 98 * spread / (MAPS * per_map)]


def reconstruct(stream):
    if not __debug__:
        raise RuntimeError('KC11 check requires assertions')
    data, subsets, weights = panel(stream)
    groups, primary = {}, {}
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
                if name in ('mixed', 'roll', 'bow'):
                    cell[name][key] = {ref: contrast(maps[i] - maps[j], per_map)
                                       for j, ref in enumerate(PILOTS)}
            if label in TARGETS:
                assert per_map == 48
                primary[label, key] = maps[PILOTS.index(label)] - maps[PILOTS.index('mixed')]

    passed, teachers = decisions(groups)
    output = dict(groups=groups, passed=passed, teachers=teachers)
    for field, key in [('primary_pp', 'minus_pp'), ('late_primary_pp', 'late_minus_pp')]:
        # Pair across families before calculating the uncertainty.
        output[field] = contrast(primary['roll', key] + primary['bow', key], 96)
    return output
