"""KC11 paired scores on complete batches from the raw fixture validator."""
from collections import defaultdict
from itertools import permutations
from math import lcm

import numpy as np

from kc09_score import BRAWL, COUNTER, FIELDS, MAPS, ORDERS, TRACKS, contrast, need

PILOTS = ('founder', 'ordinary', 'mixed', 'roll', 'bow', 'kc05', 'student', 'prior', 'blend', 'pair')
RIVALS = ('dc', 'r2')
CANDIDATES = ('mixed', 'roll', 'bow')
BLOCKS = dict(roll=4, bow=4, other=16, brawl=8)
BRAWL_INDEX = {kit: (i, j) for i, base in enumerate(BRAWL)
               for j, kit in enumerate(permutations(base))}


def summarize(parts):
    # Counts always describe actual games. Scale signed outcomes to a common
    # games-per-map denominator for the equal-weight macro and its map SE.
    totals = sum(parts).sum(axis=1)
    sizes = []
    for part in parts:
        n = part[:, :, :3].sum(axis=2)
        need(n[0, 0] > 0 and (n == n[0, 0]).all(), 'map imbalance')
        sizes.append(int(n[0, 0]))
    scale = lcm(*sizes)
    per_map = scale * len(parts)
    weighted = sum(x * (scale // n) for x, n in zip(parts, sizes, strict=True))
    raw = weighted[:, :, 0] - weighted[:, :, 1]
    late = raw - weighted[:, :, 6] + weighted[:, :, 7]
    result = {}
    for i, name in enumerate(PILOTS):
        row = result[name] = dict(zip(FIELDS, totals[i].tolist(), strict=True))
        row['games'] = int(totals[i, :3].sum())
        for score, field, data in [('score', 'minus_pp', raw), ('late_as_draw', 'late_minus_pp', late)]:
            row[score] = (MAPS * per_map + int(data[i].sum())) / (2 * MAPS * per_map)
            if name in CANDIDATES:
                row[field] = {ref: contrast(data[i] - data[j], per_map) for j, ref in enumerate(PILOTS)}
    return result, (raw, late, per_map)


def difference(data, actor, ref):
    return data[PILOTS.index(actor)] - data[PILOTS.index(ref)]


def primary(cells, field):
    # Pair within map before computing uncertainty. Opposite effects across
    # tasks can cancel on a map. This estimand uses two different teachers.
    parts = [cells[family] for family in ORDERS]
    scale = lcm(*(part[2] for part in parts))
    d = sum(difference(part[field], family, 'mixed') * (scale // part[2])
            for family, part in zip(ORDERS, parts, strict=True))
    return contrast(d, len(parts) * scale)


def gates(cells):
    def clears(label, actor, ref, minimum=None, lower=False):
        raw, _, per_map = cells[label]
        d = difference(raw, actor, ref)
        total = int(d.sum())
        if minimum is None:
            return total > 0
        if 50 * total < minimum * MAPS * per_map:
            return False
        if not lower:
            return True
        # Compare the positive mean to 1.96 paired SE exactly, including ties.
        variance = MAPS * int(d @ d) - total**2
        return total > 0 and (50 * total)**2 * (MAPS - 1) > 98**2 * variance

    def gain(label, actor, ref, minimum):
        return (clears(label, actor, ref, minimum, lower=True)
                and all(clears(f'{label}/{rival}', actor, ref) for rival in RIVALS))

    teachers = {}
    for family, orders in ORDERS.items():
        teachers[family] = (gain(family, family, 'mixed', 2)
                            and clears(family, family, 'ordinary', 3)
                            and all(clears(f'{family}/order{i}', family, 'founder', -5)
                                    for i in range(len(orders))))
    mixed = (all(gain('overall', 'mixed', ref, 3) for ref in ('ordinary', 'kc05', 'blend'))
             and all(clears('overall', 'mixed', ref) for ref in ('student', 'prior'))
             and all(clears(family, 'mixed', 'founder', 0) for family in ORDERS)
             and all(clears(family, 'mixed', ref, -2) for family in ('other', 'brawl')
                     for ref in ('ordinary', 'founder')))
    return {'mixed': mixed}, teachers


def score(stream):
    records = defaultdict(lambda: np.zeros((len(PILOTS), MAPS, len(FIELDS)), dtype=np.int64))
    worlds, played, brawl_seeds = {}, set(), {}
    for family, pilot, rival, rows in stream:
        need(family in BLOCKS and pilot in PILOTS and rival in RIVALS and len(rows) == MAPS * 2, 'batch')
        actor = PILOTS.index(pilot)
        for row in rows:
            m, side, seed = row['map'], row['side'], row['seed']
            need(type(m) is int and 0 <= m < MAPS and type(side) is int and side in (0, 1), 'map or seat')
            kit, kits = tuple(row['a_kit']), tuple(row['kits'])
            need(len(kits) == 6 and kits[3*side:3*side+3] == kit, 'seat assignment')
            other = kits[:3] if side else kits[3:]
            labels = [family, f'{family}/{rival}', f'{family}/seat{side}']
            identity, order = kit, 0
            if family in ORDERS:
                order = ORDERS[family].index(kit)
                identity = None
                labels.extend([f'{family}/order{order}', f'{family}/{rival}/order{order}',
                               family + ('/counter' if other == COUNTER[family] else '/random')])
            elif family == 'brawl':
                need(kit in BRAWL_INDEX, 'brawl kit')
                index, order = BRAWL_INDEX[kit]
                identity = BRAWL[index]
                need(brawl_seeds.setdefault((rival, m, index), seed) == seed, 'unpaired brawl seed')
                if order:
                    labels = []  # Original Brawl retention uses order zero alone.
                labels.extend(['brawl/all', f'brawl/order{order}', f'brawl/dash{kit.index(2)}',
                               f'brawl/kit{index}/order{order}'])
                if not order:
                    labels.append(f'brawl/kit{index}')
            world = (family, rival, row['b'], m, row['pair'], other, identity)
            need(worlds.setdefault(seed, world) == world, 'unpaired world')
            key = (seed, side, order, actor)
            need(key not in played, 'duplicate game')
            played.add(key)
            tick = row['ticks']
            need(type(tick) is int and 1 <= tick <= 10800 and row['outcome'] in ('a', 'b', 'draw'), 'result')
            result = ('a', 'b', 'draw').index(row['outcome'])
            for label in labels:
                cell = records[label][actor, m]
                cell[result] += 1
                if tick <= 600:
                    cell[3 + result] += 1
                elif tick >= 6960:
                    cell[6 + result] += 1
                if tick == 10800:
                    cell[9] += 1

    # With bounded world counts and no repeated (seed, seat, order, actor),
    # saturation requires every actor on both seats of every shared order.
    for family, n in BLOCKS.items():
        for rival in RIVALS:
            count = sum(w[:2] == (family, rival) for w in worlds.values())
            need(count == n * MAPS // 2, 'world coverage')
            expected = n * len(ORDERS.get(family, (None,)))
            need((records[f'{family}/{rival}'][:, :, :3].sum(2) == expected).all(), 'game coverage')
        if family in ORDERS:
            need((records[family + '/counter'][:, :, :3].sum(2) == 12).all(), 'counter coverage')
    need((records['brawl/all'][:, :, :3].sum(2) == BLOCKS['brawl'] * 2 * 6).all(), 'brawl coverage')
    groups, cells = {}, {}
    for label, record in records.items():
        groups[label], cells[label] = summarize([record])
    for suffix in ('', '/dc', '/r2'):
        label = 'overall' + suffix
        groups[label], cells[label] = summarize([records[f + suffix] for f in TRACKS])
    passed, teachers = gates(cells)
    return dict(groups=groups, primary_pp=primary(cells, 0), late_primary_pp=primary(cells, 1),
                passed=passed, teachers=teachers)
