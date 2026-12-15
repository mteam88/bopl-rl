"""Invented paired games with map effects shared across orders, rivals and seats."""
from math import sqrt
from statistics import mean, stdev
import unittest

import numpy as np

import kb14_metrics as s


def pair(m, rival, order, side):
    kit = s.ORDERS[order]
    slot = kit.index(16)

    def game(ticks, outcome):
        tape = np.zeros(((ticks+3)//4, 24), np.int32)
        tape[:, 6:9] = kit
        tape[:, 22:24] = 65535
        if len(tape) > 31:
            tape[31, 1] = side
            tape[31, 9+slot] = 1
        return dict(tape=tape, ticks=ticks, outcome=outcome)

    t = 31
    if m == 0:
        a, b = game(600, 'b'), game(6960, 'a')
        a['tape'][31, 17] = 1
        b['tape'][31, 12+slot] = 2
    elif m == 1:
        a, b = game(10800, 'draw'), game(601, 'b')
        a['tape'][30, 19] = b['tape'][30, 19] = 1
        a['tape'][31, 12+slot] = 1
    elif m == 2:
        a, b = game(125, 'draw'), game(126, 'draw')
        a['tape'][31, 12+slot] = b['tape'][31, 12+slot] = 1
    else:
        t = -1
        a, b = game(124, 'a'), game(124, 'a')
    if t >= 0:
        b['tape'][31, 1] |= 2 << slot
    return dict(map=m, rival=rival, order=order, side=side, kit=list(kit), root=t, base=a, early=b)


def panel():
    for m in reversed(range(124)):
        for order in range(6):
            for rival in ('dc', 'r2'):
                for side in (0, 1):
                    yield pair(m, rival, order, side)


class Roll(unittest.TestCase):
    def test_paired_units(self):
        result = s.score(panel())
        self.assertEqual(result['games'], 5952)
        self.assertEqual(len(result['groups']), 11)
        for name, row in result['groups'].items():
            n = 24 if name == 'all' else 4 if name.startswith('order') else 12
            self.assertEqual(row['starts'], 124*n)
            self.assertEqual(row['edits'], 3*n)
            for key in ('better', 'worse', 'equal', 'roll_gains', 'roll_losses'):
                self.assertEqual(row[key], n)
            for key in ('roll_base', 'roll_early', 'quiet_edits'):
                self.assertEqual(row[key], 2*n)
            self.assertEqual(row['base']['timeouts'], n)
            self.assertEqual(row['early']['late_wins'], n)
            self.assertEqual(row['base']['early_losses'], n)
            for key, first in dict(delta_pp=[100, -50], early_pp=[50, 0], late_as_draw_pp=[50, -50],
                                   roll_pp=[100, -100], quiet_pp=[100, 0], active_pp=[0, -50]).items():
                maps = first + [0]*122
                np.testing.assert_allclose(row[key], [mean(maps), 1.96*stdev(maps)/sqrt(124)])

    def test_labels_and_blank_activation(self):
        def stream():
            for row in panel():
                if row['root'] >= 0 and (row['rival'], row['order'], row['side']) == ('r2', 5, 1):
                    row['early']['tape'][31, 14] = 0
                yield row
        groups = s.score(stream())['groups']
        self.assertEqual(groups['all']['roll_early'], 46)
        for label, n in [('r2', 22), ('dc', 24), ('order5', 6), ('order0', 8),
                         ('seat1', 22), ('seat0', 24)]:
            self.assertEqual(groups[label]['roll_early'], n)

    def test_invalid_rows(self):
        row = pair(0, 'dc', 0, 1)
        for rows, error in [([row], 'incomplete'), ([row, row], 'duplicate'),
                            ([dict(row, order=1)], 'assignment'), ([dict(row, root=30)], 'root'),
                            ([dict(row, root=-1)], 'non-edit drift')]:
            with self.assertRaisesRegex(ValueError, error):
                s.score(rows)
        for t, col, error in [(30, 19, 'prefix'), (31, 1, 'edit'), (31, 0, 'edit'),
                              (31, 4, 'edit'), (31, 22, 'edit')]:
            row = pair(0, 'dc', 0, 1)
            row['early']['tape'][t, col] ^= 1
            with self.assertRaisesRegex(ValueError, error):
                s.score([row])


if __name__ == '__main__':
    unittest.main()
