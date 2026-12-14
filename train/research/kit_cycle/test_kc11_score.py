"""Synthetic KC11 pairing, map uncertainty, slot diagnostics and gates."""
from copy import deepcopy
from itertools import islice, permutations
import json
import random
import unittest

import numpy as np

import kc11_score as s


def panel():
    rng = random.Random(11)
    batches = [(family, block, order, actor) for family, n in s.BLOCKS.items()
               for block in range(n) for order in range(1 if family == 'other' else 6)
               for actor in s.PILOTS]
    rng.shuffle(batches)
    for family, block, order, actor in batches:
        rival = s.RIVALS[block % 2]
        rows = []
        for m in range(124):
            seed = 100000 * list(s.BLOCKS).index(family) + 1000 * block + m
            enemy = (2, 3, 4)
            outcome, tick = 'draw', 601
            if family in s.ORDERS:
                kit = s.ORDERS[family][order]
                if m % 4 == block:
                    enemy = s.COUNTER[family]
                if actor == 'mixed' and m < 62:
                    outcome, tick = 'a', 600 if family == 'roll' else 6960
                if actor == family and (family == 'roll' or m >= 62):
                    outcome, tick = 'a', 6959 if family == 'roll' else 10800
            elif family == 'brawl':
                base = s.BRAWL[(m + block // 2) % 4]
                kit = list(permutations(base))[order]
                if actor == 'mixed':
                    outcome = 'a' if order == 0 else 'b'
            else:
                kit = (2, 2, 20)
            for side in (0, 1):
                rows.append(dict(map=m, pair=m, seed=seed, b=rival, side=side, a_kit=kit,
                                 kits=enemy + kit if side else kit + enemy, ticks=tick, outcome=outcome))
        rng.shuffle(rows)
        yield family, actor, rival, rows


def boundary_cells():
    # Each signed outcome unit is half a point here. Exercise exact arithmetic
    # at thresholds not attainable with the actual fixture denominators.
    cells = {}
    def put(label, **values):
        raw = np.zeros((len(s.PILOTS), s.MAPS), dtype=np.int64)
        for name, value in values.items():
            raw[s.PILOTS.index(name)] = value
        cells[label] = raw, raw, 100

    for suffix in ('', '/dc', '/r2'):
        put('overall' + suffix, mixed=6, pair=90, student=5, prior=5)
        for family in s.ORDERS:
            put(family + suffix, mixed=2, founder=2, **{family: 6})
    for family in s.ORDERS:
        for order in range(6):
            put(f'{family}/order{order}', founder=10)
    for family in ('other', 'brawl'):
        put(family, mixed=-4)
    return cells


class TestScore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = s.score(panel())

    def test_report(self):
        self.assertEqual(set(self.report), {'groups', 'primary_pp', 'late_primary_pp', 'passed', 'teachers'})
        self.assertEqual(json.loads(json.dumps(self.report, allow_nan=False)), self.report)
        self.assertEqual(self.report['passed'], {'mixed': True})
        self.assertEqual(self.report['teachers'], {'roll': True, 'bow': False})
        groups = self.report['groups']
        self.assertEqual(len(groups), 101)
        for actors in groups.values():
            self.assertEqual(set(actors), set(s.PILOTS))
            for actor, row in actors.items():
                for key in ('minus_pp', 'late_minus_pp'):
                    if actor in ('mixed', 'roll', 'bow'):
                        self.assertEqual(set(row[key]), set(s.PILOTS))
                        self.assertEqual(row[key][actor], [0, 0])
                    else:
                        self.assertNotIn(key, row)
        self.assertEqual(sum(r['games'] for k in ('overall', 'brawl/all')
                             for r in groups[k].values()), 277760)

    def test_paired_primary(self):
        # Matched specialist gains averaged within each map are -25 or +50.
        # Late-as-draw removes Bow's contribution on both halves of the maps.
        for key, spread in [('primary_pp', 37.5), ('late_primary_pp', 12.5)]:
            mean, half = self.report[key]
            self.assertEqual(mean, 12.5)
            self.assertAlmostEqual(half, 1.96 * spread / 123**.5)
        g = self.report['groups']
        self.assertEqual(g['bow']['bow']['minus_pp']['mixed'][0], 0)
        self.assertGreater(g['bow']['bow']['minus_pp']['mixed'][1], 0)
        self.assertEqual(g['bow']['bow']['late_minus_pp']['mixed'], [0, 0])
        self.assertEqual(g['roll']['roll']['late_wins'], 0)
        self.assertEqual(g['roll']['mixed']['early_wins'], 2976)
        self.assertEqual(g['bow']['mixed']['late_wins'], 2976)
        self.assertEqual(g['bow']['bow']['timeouts'], 2976)
        self.assertEqual(g['roll/seat0']['mixed']['games'], 2976)
        self.assertEqual(g['bow/r2/order5']['ordinary']['games'], 496)
        self.assertEqual(g['roll/counter']['mixed']['games'], 1488)
        self.assertEqual(g['bow/random']['mixed']['games'], 4464)

    def test_macro(self):
        g = self.report['groups']
        for suffix, factor in [('', 2), ('/dc', 1), ('/r2', 1)]:
            row = g['overall' + suffix]['mixed']
            self.assertEqual(row['games'], 7936 * factor)
            self.assertEqual(row['wins'], 2976 * factor)
            self.assertEqual(row['score'], 2/3)
            self.assertEqual(row['late_as_draw'], 7/12)
            for key, gain in [('minus_pp', 50/3), ('late_minus_pp', 25/3)]:
                mean, half = row[key]['ordinary']
                self.assertAlmostEqual(mean, gain)
                self.assertAlmostEqual(half, 1.96 * gain / 123**.5)
            self.assertEqual(row['minus_pp']['roll'][0], 0)

    def test_brawl(self):
        g = self.report['groups']
        self.assertEqual(g['brawl'], g['brawl/order0'])
        for split in ('dc', 'r2', 'seat0', 'seat1'):
            self.assertEqual(g['brawl/' + split]['mixed']['wins'], 992)
        self.assertEqual(g['brawl/all']['mixed']['games'], 11904)
        self.assertEqual(g['brawl/all']['mixed']['wins'], 1984)
        self.assertEqual(g['brawl/order3']['mixed']['losses'], 1984)
        for slot in range(3):
            row = g[f'brawl/dash{slot}']['mixed']
            self.assertEqual(row['games'], 3968)
            self.assertEqual(row['wins'], 1984 if slot == 2 else 0)
        for i in range(4):
            self.assertEqual(g[f'brawl/kit{i}'], g[f'brawl/kit{i}/order0'])
            for j in range(6):
                row = g[f'brawl/kit{i}/order{j}']['mixed']
                self.assertEqual(row['games'], 496)
                self.assertEqual(row['minus_pp']['founder'], [-50 if j else 50, 0])

    def test_thresholds(self):
        cells = boundary_cells()
        self.assertEqual(s.gates(cells), ({'mixed': True}, {'roll': True, 'bow': True}))
        noisy = np.tile([90, -90], 62)
        for label, actor, value, reject in [
            ('overall', 'ordinary', 1, 'mixed'), ('overall', 'blend', noisy, 'mixed'),
            ('overall/dc', 'kc05', 6, 'mixed'), ('overall/r2', 'blend', 7, 'mixed'),
            ('overall', 'student', 6, 'mixed'), ('overall', 'prior', 6, 'mixed'),
            ('roll', 'founder', 3, 'mixed'), ('bow', 'founder', 3, 'mixed'),
            ('other', 'ordinary', 1, 'mixed'), ('brawl', 'founder', 1, 'mixed'),
            ('roll', 'mixed', 3, 'roll'), ('bow', 'ordinary', 1, 'bow'),
            ('bow', 'bow', 6 + noisy, 'bow'), ('roll/dc', 'roll', 2, 'roll'),
            ('bow/r2', 'bow', 1, 'bow'), ('roll/order5', 'founder', 11, 'roll')]:
            with self.subTest(label=label, actor=actor):
                bad = deepcopy(cells)
                bad[label][0][s.PILOTS.index(actor)] = value
                passed, teachers = s.gates(bad)
                self.assertEqual({k for k, v in (passed | teachers).items() if not v}, {reject})

    def test_pairing(self):
        first, second = islice((b for b in panel() if b[0] == 'brawl' and
                               b[-1][0]['seed'] // 1000 == 300 and b[1] == 'mixed'), 2)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            s.score([first, first])
        with self.assertRaisesRegex(ValueError, 'coverage'):
            s.score([second, first])
        for key, value in [('seed', 98765432), ('b', 'changed'), ('pair', -1), ('map', 1)]:
            wrong = deepcopy(second)
            row = next(r for r in wrong[-1] if r['map'] == 0 and r['side'] == 0)
            row[key] = value
            with self.assertRaisesRegex(ValueError, 'unpaired'):
                s.score([first, wrong])
        for change_kit in (True, False):
            wrong = deepcopy(second)
            row = next(r for r in wrong[-1] if r['map'] == 0 and r['side'] == 0)
            if change_kit:
                row.update(a_kit=s.BRAWL[1], kits=s.BRAWL[1] + (2, 3, 4))
            else:
                row.update(kits=row['a_kit'] + (2, 3, 5))
            with self.assertRaisesRegex(ValueError, 'unpaired'):
                s.score([first, wrong])


if __name__ == '__main__':
    unittest.main()
