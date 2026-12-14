"""Synthetic coverage for the secondary transition analysis. No game files."""
from copy import deepcopy
from itertools import product
import unittest

import numpy as np

import kb10_meteor as q


def pair():
    kit = (20, 2, 9)
    tape = np.zeros((2, 24), dtype=np.int32)
    tape[:, 6:9] = kit
    tape[0, 12] = 1
    tape[0, 1], tape[1, 1] = 7, 15
    b = tape.copy()
    b[0, 1], b[1, 1], b[1, 13], b[1, 0] = 3, 13, 1, 8
    return dict(root=0, kit=kit, base=dict(tape=tape, ticks=8, outcome='b'),
                early=dict(tape=b, ticks=8, outcome='a'))


def panel():
    for m, rival, order, side in product(range(124), q.RIVALS, range(6), range(2)):
        r = pair()
        if not (order == q.FOCUS and m < 62 and rival == 'dc'):
            r.update(root=-1, kit=q.ORDERS[order], early=r['base'])
        yield dict(r, map=m, rival=rival, order=order, side=side)


class TestTransition(unittest.TestCase):
    def test_discovery(self):
        r = pair()
        edited = q.events(r, True)
        self.assertEqual(edited['edit_activation'], 1)
        self.assertEqual(edited['edit_release_only'], 1)
        self.assertEqual(edited['edit_both_pressed'], 1)
        r.update(other=r.pop('early'), ability=20)
        del edited['terminal_score']
        self.assertEqual(q.events(r, False), edited)

    def test_denominators(self):
        result = q.summarize(panel(), True)
        row = result['groups']['20/2/9']
        self.assertEqual((row['starts'], row['edits'], row['eligible']), (496, 124, 124))
        self.assertEqual(row['activation_pp'], row['pre_step']['code7']['unfiltered_pp'])
        self.assertEqual(row['request_pp'], [0, 0])
        self.assertEqual(row['edit']['only']['base_to_edit'], {'15_13':124})
        self.assertEqual(row['terminal_score']['conditional_pp'], 100)
        self.assertEqual(row['terminal_score']['contribution_pp'][0], 25)
        self.assertEqual(result['activation_vs_other_orders_pp'], row['activation_pp'])
        self.assertAlmostEqual(row['activation_pp'][1], 1.96*25/123**.5)
        self.assertEqual(result['groups']['20/2/9/dc']['activation_pp'][0], 50)
        self.assertIsNone(result['groups']['20/2/9/r2']['terminal_score']['conditional_pp'])
        self.assertAlmostEqual(result['groups']['all']['activation_pp'][0], 25/6)

    def test_asymmetric_support(self):
        for kind in ('ended', 'unknown', 'multiple'):
            r = pair()
            a = r['base']
            if kind == 'ended':
                a.update(tape=a['tape'][:1], ticks=4)
            elif kind == 'unknown':
                a['tape'][1, 6] = -1
            else:
                a['tape'][0, 14] = 1
            x = q.events(r, True)
            self.assertEqual(x['eligible'], 0)
            self.assertEqual(x['edit_activation'], 0)
            self.assertEqual(x['edit_unfiltered'], 1)
            self.assertEqual(x['base_ended'], int(kind == 'ended'))
            self.assertEqual(x['unknown'], int(kind == 'unknown'))

    def test_corrupt_assignment(self):
        row = next(panel())
        for stream in ([row], [row, deepcopy(row)], [dict(row, kit=(2, 9, 20))]):
            with self.assertRaises(AssertionError):
                q.summarize(stream, True)


if __name__ == '__main__':
    unittest.main()
