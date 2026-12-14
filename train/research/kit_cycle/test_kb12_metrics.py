"""Artificial paired panels with opposite map effects in the two orders."""
from itertools import product
import unittest

import kb12_metrics as study
from test_check_kb11_score import example


def panel():
    for p, order, rival, m, side in product((2, 0, 1), (3, 2), ('r2', 'dc'), reversed(range(124)), (1, 0)):
        kit = study.ORDERS[order]
        t = (1, 75, -1)[p]
        base = example(kit, 304, 'draw', t)
        if p == 0:
            win = (order == 3) == (m < 62)
            release = example(kit, 304, 'a' if win else 'b', t, True, dash=order == 3, rock=order == 2)
        elif p == 1:
            release = example(kit, 304, 'a', t, True, dash=2)
            for game in (base, release):
                game['tape'][t, 1] &= ~(2 << kit.index(9))
        else:
            release = base
        yield dict(map=m, panel=p, rival=rival, order=order, side=side, kit=kit, root=t,
                   base=base, release=release)


class TestPanels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = study.score(panel())

    def test_clustered_pairing(self):
        self.assertEqual(self.report['games'], 5952)
        groups = self.report['groups']
        self.assertEqual(len(groups), 11)
        self.assertEqual(groups['all']['delta_pp'], [50/3, 0])
        self.assertEqual(groups['all']['edits'], 1984)
        self.assertEqual(groups['all']['base']['draws'], 2976)
        self.assertEqual(groups['all']['release']['wins'], 1488)
        width = 1.96 * (50/3) / 123**0.5
        for order in ('order2', 'order3'):
            for rival in ('dc', 'r2'):
                self.assertEqual(groups[order+'/'+rival]['starts'], 744)
            row = groups[order]
            self.assertEqual(row['starts'], 1488)
            self.assertEqual(row['delta_pp'][0], 50/3)
            self.assertAlmostEqual(row['delta_pp'][1], width)
        effect, margin = self.report['order3_minus_2_pp']
        self.assertEqual(effect, 0)
        self.assertAlmostEqual(margin, 2*width)

    def test_original_request_contributions(self):
        for order in ('order2', 'order3'):
            group = self.report['groups'][order]
            split = group['rock_request']
            self.assertEqual(split['no'], dict(edits=496, delta_pp=[50/3, 0],
                                               dash_pp=[100/3, 0], rock_pp=[0, 0]))
            yes = split['yes']
            self.assertEqual(yes['edits'], 496)
            self.assertEqual(yes['delta_pp'][0], 0)
            self.assertEqual(yes['dash_pp'], [100/3 if order == 'order3' else 0, 0])
            self.assertEqual(yes['rock_pp'], [100/3 if order == 'order2' else 0, 0])
            for field in ('delta_pp', 'dash_pp', 'rock_pp'):
                self.assertAlmostEqual(yes[field][0]+split['no'][field][0], group[field][0])

    def test_reject_bad_stream(self):
        first = next(panel())
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            study.score([first, first])
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            study.score([first])
        for changes in (dict(panel=-1), dict(panel=3), dict(panel=True), dict(order=1, kit=study.ORDERS[1]),
                        dict(order=2), dict(map=124), dict(root=0), dict(root=76), dict(side=-1)):
            with self.assertRaisesRegex(ValueError, 'assignment'):
                study.score([dict(first, **changes)])
        with self.assertRaisesRegex(ValueError, 'unedited outcome'):
            study.score(dict(row, release=dict(row['release'], outcome='a')) if row['root'] == -1 else row
                        for row in panel())


if __name__ == '__main__':
    unittest.main()
