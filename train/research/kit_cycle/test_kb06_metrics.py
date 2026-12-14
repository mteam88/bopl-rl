"""Invented KB06 games only. No simulator or checkpoint access."""
from itertools import product
import json
import unittest

import numpy as np

import kb06_metrics as m


def game(order, ticks, outcome, root, add=False):
    kit = m.ORDERS[order]
    tape = np.zeros(((ticks+3)//4, 24), np.int32)
    tape[:, 6:9] = kit
    tape[0, 12+kit.index(26)] = 1
    tape[-1, 15:17] = [2, 1]
    if add:
        slot = kit.index(4)
        tape[root, 1] = 2 << slot
        tape[root, 12+slot] = 1
        tape[root, 15] += 1
    return dict(ticks=ticks, outcome=outcome, tape=tape)


def panel():
    # Four equal-size cells. Two opposing effects share the same maps.
    # Sharing immutable inputs across levels keeps full-length test tapes small.
    for rival, order, side in product(reversed(m.RIVALS), range(6), (1, 0)):
        for half in (0, 1):
            a, b, root = [
                ((600, 'b'), (6960, 'a'), 149),
                ((601, 'a'), (10800, 'draw'), 1),
                ((6959, 'a'), (600, 'a'), 149),
                ((7000, 'b'), (7000, 'b'), -1),
            ][2*half+side]
            base = game(order, *a, root)
            add = game(order, *b, root, add=root >= 0)
            for level in range(62*half, 62*(1+half)):
                yield dict(map=level, order=order, rival=rival, side=side, kit=list(m.ORDERS[order]),
                           root=root, base=base, add=add)


class Metrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = m.score(panel())

    def test_counts(self):
        self.assertEqual(self.report, json.loads(json.dumps(self.report, allow_nan=False)))
        self.assertEqual(self.report['games'], 5952)
        groups = self.report['groups']
        self.assertEqual(set(groups), {'all', 'dc', 'r2', 'seat0', 'seat1', *(f'order{i}' for i in range(6))})
        for label in ('all', 'dc', 'r2', *(f'order{i}' for i in range(6))):
            n = 2976 if label == 'all' else 496 if label.startswith('order') else 1488
            cell = groups[label]
            self.assertEqual((cell['starts'], cell['edits']), (n, 3*n//4))
            self.assertEqual([cell[k] for k in ('better', 'worse', 'equal')], [n//4]*3)
            self.assertEqual(cell['base'], dict(wins=n//2, losses=n//2, draws=0, timeouts=0,
                                                early_wins=0, early_losses=n//4, late_wins=0,
                                                late_losses=n//4, bow_at_edit=0, arrows=2*n, hits=n))
            self.assertEqual(cell['add'], dict(wins=n//2, losses=n//4, draws=n//4, timeouts=n//4,
                                               early_wins=n//4, early_losses=0, late_wins=n//4,
                                               late_losses=n//4, bow_at_edit=3*n//4, arrows=2*n+3*n//4, hits=n))

    def test_paired(self):
        for label, cell in self.report['groups'].items():
            full, early, late = {'seat0': (50, 50, 25), 'seat1': (-25, 0, -25)}.get(label, (12.5, 25, 0))
            self.assertEqual(cell['early_pp'], [early, 0])
            for field, expected in [('delta_pp', full), ('late_as_draw_pp', late)]:
                value, width = cell[field]
                self.assertEqual(value, expected)
                self.assertAlmostEqual(width, 1.96*abs(expected)/123**.5)

    def test_no_edits(self):
        groups = m.score(dict(x, root=-1, add=x['base']) for x in panel())['groups']
        for cell in groups.values():
            self.assertEqual([cell[k] for k in ('edits', 'better', 'worse', 'equal')], [0]*4)
            self.assertEqual(cell['delta_pp'], [0, 0])
            self.assertEqual(cell['add']['bow_at_edit'], 0)

    def test_refusals(self):
        x = next(panel())
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            m.score([x])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            m.score([x, x])
        for edit, reason in [(dict(root=0), 'edit index'), (dict(root=150), 'edit index'),
                             (dict(root=True), 'edit index'), (dict(root=-1), 'non-edit drift'),
                             (dict(map=124), 'cell'), (dict(side=False), 'cell'),
                             (dict(kit=m.ORDERS[2]), 'kit'), (dict(order=6), 'cell'),
                             (dict(add=dict(x['add'], outcome='a')), 'endpoint'),
                             (dict(add=dict(x['add'], outcome='ongoing')), 'endpoint'),
                             (dict(add=dict(x['add'], ticks=604)), 'tape')]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                m.score([dict(x, **edit)])
        x['add']['tape'][0, 0] += 1
        with self.assertRaisesRegex(ValueError, 'prefix drift'):
            m.score([x])


if __name__ == '__main__':
    unittest.main()
