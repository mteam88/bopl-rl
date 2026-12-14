"""KC12 paired scores and KS07 allocation and direct gates."""
from collections import defaultdict
from unittest.mock import patch

import numpy as np

import kc11_score as old
from kc09_score import COUNTER, FIELDS, MAPS, ORDERS, TRACKS, contrast, need
from kc11_score import BRAWL, BRAWL_INDEX, BLOCKS

PILOTS = ('founder', 'ordinary', 'mixed', 'targeted', 'kc05', 'student', 'prior',
          'oldblend', 'pair', 'blend', 'targetblend')
RIVALS = ('dc', 'k2')
CANDIDATES = ('mixed', 'targeted', 'prior')


def summarize(parts):
    with patch.multiple(old, PILOTS=PILOTS, CANDIDATES=CANDIDATES):
        return old.summarize(parts)


def difference(data, actor, ref):
    return data[PILOTS.index(actor)] - data[PILOTS.index(ref)]


def interactions(cells):
    result = {}
    for label in ('bow', 'bow/dc', 'bow/k2'):
        first, _, n = cells[label + '/first']
        last, _, m = cells[label + '/last']
        need(n == m, 'unequal halves')
        result[label] = dict(targeted=contrast(difference(last - first, 'targeted', 'mixed'), n),
                             prior=contrast(difference(first - last, 'prior', 'oldblend'), n))
    return result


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

    allocation = (clears('bow/last', 'targeted', 'mixed', 2, lower=True)
                  and all(clears(f'bow/{r}/last', 'targeted', 'mixed') for r in RIVALS)
                  and clears('overall', 'targeted', 'mixed')
                  and all(clears(k, 'targeted', 'mixed', -2) for k in ('roll', 'bow/first')))

    def direct(actor, midpoint):
        return (all(clears('overall', actor, ref, 3, lower=True)
                    and all(clears(f'overall/{r}', actor, ref) for r in RIVALS)
                    for ref in ('ordinary', 'kc05', midpoint))
                and all(clears('overall', actor, ref) for ref in ('student', 'prior', 'pair'))
                and all(clears(f, actor, 'founder', 0) for f in ORDERS)
                and all(clears(f, actor, ref, -2) for f in ('other', 'brawl', 'brawl/all')
                        for ref in ('ordinary', 'founder')))

    passed = dict(mixed=direct('mixed', 'blend'), targeted=direct('targeted', 'targetblend'))
    nominee = None
    if passed['targeted'] and (allocation or not passed['mixed']):
        nominee = 'targeted'
    elif passed['mixed']:
        nominee = 'mixed'
    return dict(passed=passed, allocation=allocation, nominee=nominee)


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
                if family == 'bow':
                    half = 'first' if kit.index(4) < kit.index(26) else 'last'
                    labels.extend([f'bow/{half}', f'bow/{rival}/{half}'])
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
    for suffix in ('', '/dc', '/k2'):
        label = 'overall' + suffix
        groups[label], cells[label] = summarize([records[f + suffix] for f in TRACKS])
    need(len(groups) == 107, 'group coverage')
    return dict(groups=groups, interactions=interactions(cells), **gates(cells))
