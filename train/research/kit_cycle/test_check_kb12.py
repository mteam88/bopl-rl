"""KB12 synthetic assignments, audit failure paths and paired map effects."""
import unittest
from unittest.mock import patch

import check_kb12 as v
from test_check_kb11_score import example


def synthetic():
    for level in range(124):
        for order in (3, 2):
            kit = v.ORDERS[order]
            for panel in (2, 0, 1):
                t = 1 if panel else -1
                a = example(kit, 8, 'draw', t)
                b = example(kit, 8, 'draw', t, True)
                if panel == 1:
                    # Equal map-specific terminal effects in both orders cancel in the contrast.
                    for arm in (a, b):
                        arm['tape'][t, 1] &= ~(2 << kit.index(9))
                    b['outcome'] = 'a' if level < 62 else 'b'
                    b['tape'][t, 12+kit.index(2)] = 1
                elif panel == 2:
                    b['tape'][t, 13] = 1
                    if order == 3:
                        a['outcome'] = 'b'
                        b['outcome'] = 'a' if level < 62 else 'draw'
                for rival in ('r2', 'dc'):
                    for side in (1, 0):
                        yield dict(map=level, kit=kit, panel=panel, rival=rival, order=order,
                                   side=side, root=t, base=a, release=b)


class Check(unittest.TestCase):
    def test_design(self):
        tasks = list(v.fixtures())
        self.assertEqual(v.sha256(v.c.canonical(tasks)).hexdigest(),
                         '671718b6a25778af380c01fdd0e1a55e1cc65a693a6c0587b1391661c48be837')
        self.assertEqual(v.prior.BASE, 639000000)
        self.assertEqual(len(tasks), 12)
        worlds = {}
        for j, (name, pilot, rival, order, kw, _) in enumerate(tasks):
            panel = j//4
            self.assertEqual((name, pilot), (f'p{panel}_{rival}_{order}_mixed', 'mixed'))
            self.assertEqual((rival, order), (('dc', 'r2')[j//2 % 2], 2 + j%2))
            self.assertEqual(kw['a_kits'], [list(v.ORDERS[order])]*124)
            seed = kw['seed_base']
            self.assertEqual(seed, 640000000 + panel*10000 + (rival == 'r2')*1000)
            for lane, level in enumerate(v.old.maps(seed)):
                cell = panel, rival, level, kw['b_kits'][lane]
                self.assertEqual(worlds.setdefault(seed+lane, cell), cell)
        self.assertEqual(len(worlds), 744)

    def test_reader(self):
        def fake(hashes):
            self.assertEqual(v.prior.ROOT, v.ROOT)
            for _, _, rival, order, kw, _ in v.prior.fixtures():
                for level in v.old.maps(kw['seed_base']):
                    for side in (0, 1):
                        yield dict(rival=rival, order=order, map=level, side=side)
        saved = v.prior.ROOT, v.prior.fixtures
        with patch.object(v.prior, 'records', fake):
            self.assertEqual([r['panel'] for r in v.records({})], [i//992 for i in range(2976)])
        self.assertEqual((v.prior.ROOT, v.prior.fixtures), saved)

    def test_score(self):
        result = v.reconstruct(synthetic())
        groups = result['groups']
        self.assertEqual(result['games'], 5952)
        self.assertEqual(len(groups), 11)
        self.assertEqual(groups['all']['edits'], 1984)
        self.assertEqual(groups['order3/dc']['starts'], 744)
        self.assertEqual(groups['order2/r2']['edits'], 496)
        self.assertAlmostEqual(result['order3_minus_2_pp'][0], 25)
        self.assertAlmostEqual(result['order3_minus_2_pp'][1], 1.96*25/3/123**0.5)
        for order in (2, 3):
            cell = groups[f'order{order}']
            self.assertEqual(cell['starts'], 1488)
            yes, no = (cell['rock_request'][k] for k in ('yes', 'no'))
            self.assertEqual((yes['edits'], no['edits']), (496, 496))
            self.assertAlmostEqual(yes['delta_pp'][0], 25 if order == 3 else 0)
            self.assertAlmostEqual(no['delta_pp'][0], 0)
            self.assertAlmostEqual(no['delta_pp'][1], 1.96*50/3/123**0.5)
            self.assertAlmostEqual(yes['dash_pp'][0], 100/3 if order == 3 else 0)
            self.assertAlmostEqual(yes['rock_pp'][0], 100/3 if order == 2 else 0)
            self.assertAlmostEqual(no['dash_pp'][0], 100/3)
            self.assertEqual(no['rock_pp'], [0, 0])

    def test_assignment(self):
        row = next(synthetic())
        for invalid in ([row], [row, row]):
            with self.assertRaises(AssertionError):
                v.reconstruct(invalid)
        def bad(change):
            yield dict(row, **change)
            raise RuntimeError('accepted invalid input')
        for change in (dict(panel=True), dict(panel=3), dict(order=1), dict(order=2),
                       dict(side=2), dict(map=-1), dict(root=0), dict(rival='other')):
            with self.assertRaises(AssertionError):
                v.reconstruct(bad(change))


if __name__ == '__main__':
    unittest.main()
