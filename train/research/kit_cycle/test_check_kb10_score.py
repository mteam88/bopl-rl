"""Independent KB10 checks on invented endpoints and packets only."""
from copy import deepcopy
import unittest

import numpy as np

import check_kb10_score as audit


def example(kit, ticks, outcome, root, code):
    tape = np.zeros(((ticks+3)//4, 24), dtype=np.int32)
    tape[:, 6:9] = kit
    tape[:, 9:12] = 1
    tape[:, 22:] = 65535
    if root >= 0:
        tape[root, 1] = code
        tape[root, 12] = 1
    return dict(ticks=ticks, outcome=outcome, tape=tape)


def panel():
    for m in reversed(range(124)):
        for order, kit in enumerate(audit.ORDERS):
            for rival in ('r2', 'dc'):
                for side in (1, 0):
                    if rival == 'dc' and side == 0:
                        t = -1
                        b = e = example(kit, 10800, 'draw', t, 0)
                    elif rival == 'r2':
                        t = 0
                        b = example(kit, 4, 'draw', t, 15)
                        e = example(kit, 4 if side else 8, 'draw' if side else 'a', t, 3)
                        if not side:
                            e['tape'][0, 12] = 0
                            e['tape'][1, :6] = [240, 4, 2, 19, 1, 2]
                    else:
                        t = 74
                        if m < 62:
                            b = example(kit, 600, 'b', t, 15)
                            e = example(kit, 601, 'a', t, 3)
                            b['tape'][t+1, :2] = [1, 12]
                            e['tape'][t+1, :2] = [255, 3]
                        else:
                            b = example(kit, 6959, 'a', t, 15)
                            e = example(kit, 6960, 'b', t, 3)
                            b['tape'][t+1, :2] = [11, 8]
                            e['tape'][t+1, :2] = [43, 8]
                            e['tape'][t+1, 5] = 2
                    yield dict(map=m, side=side, order=order, kit=kit, rival=rival, root=t, base=b, early=e)


class TestScore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = audit.reconstruct(panel())

    def test_terminal_and_splits(self):
        self.assertEqual(self.report['games'], 5952)
        groups = self.report['groups']
        self.assertEqual(len(groups), 11)
        row = groups['all']
        self.assertEqual([row[k] for k in ('starts', 'edits', 'better', 'worse', 'equal')],
                         [2976, 2232, 1116, 372, 744])
        self.assertEqual(row['base'], dict(wins=372, losses=372, draws=2232, timeouts=744,
                                           early_wins=0, early_losses=372, late_wins=0, late_losses=0))
        self.assertEqual(row['early'], dict(wins=1116, losses=372, draws=1488, timeouts=744,
                                            early_wins=744, early_losses=0, late_wins=0, late_losses=372))
        for name, avg, spread in [('delta_pp', 12.5, 25), ('early_pp', 18.75, 6.25),
                                  ('late_as_draw_pp', 18.75, 18.75), ('repeat_pp', -12.5, 12.5)]:
            self.assertAlmostEqual(row[name][0], avg)
            self.assertAlmostEqual(row[name][1], 1.96*spread/123**.5)
        self.assertEqual(groups['seat0']['delta_pp'], [25., 0.])
        self.assertEqual(groups['dc']['starts'], 1488)
        self.assertEqual(groups['r2']['delta_pp'], [25., 0.])
        self.assertEqual(groups['seat1']['repeat_pp'][0], -25.)
        for order in range(6):
            cell = groups[f'order{order}']
            self.assertEqual(cell['starts'], 496)
            np.testing.assert_allclose(cell['repeat_pp'], row['repeat_pp'])

    def test_next_decision(self):
        row = self.report['groups']['all']
        self.assertEqual(row['same_activation'], 1488)
        self.assertEqual(row['both_continue'], 744)
        self.assertEqual(row['aim_changed'], 744)
        self.assertEqual(row['repeat_base'], 744)
        for key in ('repeat_early', 'over45', 'same_buttons', 'aim_changed_same_buttons',
                    'buttons_changed', 'rival_changed'):
            self.assertEqual(row[key], 372)
        self.assertEqual(self.report['groups']['r2']['repeat_pp'], [0., 0.])

    def test_angle_and_buttons(self):
        a = np.zeros((2, 24), dtype=np.int32)
        b = a.copy()
        a[0, 1], b[0, 1] = 14, 2
        a[1, 1], b[1, 1] = 0, 1
        for x, y, over in [(0, 200, 0), (1, 32, 0), (1, 33, 1), (1, 225, 0), (1, 224, 1), (1, 1, 0)]:
            a[1, 0], b[1, 0] = x, y
            result = audit.feedback(a, b, 0)
            self.assertEqual(result['over45'], over)
            self.assertEqual(result['aim_changed'], int(x != y))
            self.assertEqual(result['buttons_changed'], 1)
            self.assertEqual(result['repeat_early'], 0)
        self.assertEqual(audit.feedback(a, b[:1], 0)['both_continue'], 0)

    def test_invalid(self):
        first = next(panel())
        with self.assertRaises(AssertionError):
            audit.reconstruct([first])

        def invalid(*rows):
            yield from rows
            raise RuntimeError('invalid row passed before coverage check')

        with self.assertRaises(AssertionError):
            audit.reconstruct(invalid(first, first))
        for change in (dict(order=1), dict(root=75), dict(root=-2), dict(side=False),
                       dict(map=124), dict(rival='unknown'), dict(root=1), dict(root=-1)):
            with self.assertRaises(AssertionError):
                audit.reconstruct(invalid(dict(first, **change)))
        timeout = next(x for x in panel() if x['root'] == -1)
        for change in (dict(outcome='a'), dict(ticks=10799)):
            with self.assertRaises(AssertionError):
                audit.reconstruct(invalid(dict(timeout, early=dict(timeout['early'], **change))))
        bad = deepcopy(first['early'])
        bad['tape'][0, 1] = 2
        with self.assertRaises(AssertionError):
            audit.feedback(first['base']['tape'], bad['tape'], 0)


if __name__ == '__main__':
    unittest.main()
