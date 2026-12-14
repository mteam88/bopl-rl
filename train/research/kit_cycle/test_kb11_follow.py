"""Synthetic checks of KB11 cumulative incidence and full-order denominators."""
import unittest

import numpy as np

import kb11_follow as follow
from test_check_kb11_score import audit, example, panel


def pairs():
    for row in panel():
        kit, root = row['kit'], row['root']
        if row['rival'] == 'dc' and root != -1:
            for name in follow.ARMS:
                game = row[name]
                game['tape'][root, 1] &= ~(2 << kit.index(9))
                game['tape'][root+3, 12+kit.index(2)] = 2
        yield row


class Follow(unittest.TestCase):
    def test_boundaries(self):
        kit = follow.ORDERS[3]
        a = example(kit, 63, 'draw', 1)
        b = example(kit, 64, 'a', 1, True)
        a['tape'][3, 13] = 2
        b['tape'][4, 14] = 3
        b['tape'][15, 6:9] = -1
        b['tape'][15, 13] = 1
        request, score, arm = follow.measure(dict(kit=kit, root=1, base=a, release=b))
        self.assertEqual((request, score), (1, 1))
        np.testing.assert_array_equal(arm, [[[0,0,0,0], [0,0,0,0]],
                                            [[1,0,0,0], [0,0,0,0]],
                                            [[1,0,1,0], [1,1,0,1]]])

    def test_contributions(self):
        original = audit.reconstruct(pairs())['groups']
        result = follow.analyze(pairs(), original)
        self.assertEqual(len(result), 9)
        for order in range(6):
            group = result[f'order{order}']
            yes, no = (group['rock_request'][k] for k in ('yes', 'no'))
            self.assertEqual(yes['starts'], 496)
            self.assertEqual((yes['edits'], no['edits']), (248, 124))
            self.assertEqual(yes['windows']['4']['short']['either'], 248)
            self.assertEqual(yes['delta_pp'], [12.5, 0])
            self.assertEqual(no['windows']['12']['dash']['loss'], 62)
            self.assertEqual(no['windows']['60']['dash']['loss'], 0)
            self.assertEqual(group['windows']['60']['dash']['pp'], [25, 0])
            self.assertEqual(group['dash_60_minus_4_pp'][0], 0)
            self.assertAlmostEqual(group['dash_60_minus_4_pp'][1], 1.96*25/123**.5)
        self.assertEqual(result['order3/dc']['edits'], 124)
        self.assertEqual(result['order3/r2']['edits'], 248)
        original['all']['dash_gain'] += 1
        with self.assertRaises(AssertionError):
            follow.reconcile(result['all'], original['all'])

    def test_no_edit_and_incomplete(self):
        row = next(r for r in panel() if r['root'] == -1)
        requested, score, events = follow.measure(row)
        self.assertEqual((requested, score, events.sum()), (-1, 0, 0))
        for invalid in ([row], [row, row], [dict(row, order=9)]):
            with self.assertRaises(AssertionError):
                follow.analyze(invalid, {})


if __name__ == '__main__':
    unittest.main()
