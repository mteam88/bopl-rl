"""Test KB11 on artificial paired trajectories and known map effects only."""
from copy import deepcopy
import unittest

import numpy as np

import check_kb11_score as audit


def example(kit, ticks, outcome, root, release=False, dash=0, rock=0):
    tape = np.zeros(((ticks+3)//4, 24), dtype=np.int32)
    tape[:, 6:9] = kit
    tape[:, 9:12] = 1
    tape[:, 22:] = 65535
    if root != -1:
        tape[root-1, 1] = (2 << kit.index(20)) | (2 << kit.index(2))
        tape[root-1, 12 + kit.index(20)] = 1
        tape[root, 1] = 15 ^ ((2 << kit.index(20)) if release else 0)
        tape[root, 12 + kit.index(2)] = dash
        tape[root, 12 + kit.index(9)] = rock
    else:
        tape[0, 12 + kit.index(2)] = 1
    return dict(ticks=ticks, outcome=outcome, tape=tape)


def panel():
    for level in reversed(range(124)):
        for order, kit in enumerate(audit.ORDERS):
            for rival in ('r2', 'dc'):
                for side in (1, 0):
                    if rival == 'r2':
                        t = 1
                        a = example(kit, 5, 'draw', t, dash=side)
                        b = example(kit, 5, 'draw' if side else 'a', t, True, dash=2)
                    elif not side:
                        t = -1
                        a = b = example(kit, 10800, 'draw', t)
                    elif level < 62:
                        t = 75
                        a = example(kit, 600, 'b', t, rock=1)
                        b = example(kit, 601, 'a', t, True, dash=1)
                    else:
                        t = 75
                        a = example(kit, 6959, 'a', t, dash=1)
                        b = example(kit, 6960, 'b', t, True, rock=3)
                    yield dict(map=level, side=side, rival=rival, order=order, kit=kit,
                               root=t, base=a, release=b)


class Score(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = audit.reconstruct(panel())

    def test_outcomes(self):
        self.assertEqual(self.report['games'], 5952)
        row = self.report['groups']['all']
        self.assertEqual([row[k] for k in ('starts', 'edits', 'better', 'worse', 'equal')],
                         [2976, 2232, 1116, 372, 744])
        self.assertEqual(row['base'], dict(wins=372, losses=372, draws=2232, timeouts=744,
                                           early_wins=0, early_losses=372, late_wins=0, late_losses=0,
                                           dash=1116, rock=372))
        self.assertEqual(row['release'], dict(wins=1116, losses=372, draws=1488, timeouts=744,
                                              early_wins=744, early_losses=0, late_wins=0,
                                              late_losses=372, dash=1860, rock=372))
        self.assertEqual((row['dash_gain'], row['dash_loss']), (1116, 372))
        for name, avg, spread in [('delta_pp', 12.5, 25), ('early_pp', 18.75, 6.25),
                                  ('late_as_draw_pp', 18.75, 18.75), ('dash_pp', 25, 25),
                                  ('rock_pp', 0, 25)]:
            self.assertAlmostEqual(row[name][0], avg)
            self.assertAlmostEqual(row[name][1], 1.96*spread/123**.5)

    def test_assignment(self):
        groups = self.report['groups']
        self.assertEqual(len(groups), 13)
        for key in ('seat0', 'seat1', 'r2', 'dc'):
            self.assertEqual(groups[key]['starts'], 1488)
        for order in range(6):
            cell = groups[f'order{order}']
            self.assertEqual(cell['starts'], 496)
            self.assertEqual(cell['dash_pp'], groups['all']['dash_pp'])
        dc, r2 = groups['order3/dc'], groups['order3/r2']
        self.assertEqual((dc['starts'], dc['edits'], dc['dash_gain'], dc['dash_loss']),
                         (248, 124, 62, 62))
        self.assertEqual(r2['starts'], 248)
        self.assertEqual(r2['dash_pp'], [50., 0.])
        self.assertEqual(r2['delta_pp'], [25., 0.])

    def test_reject_bad_inputs(self):
        first = next(panel())
        def invalid(*rows):
            yield from rows
            raise RuntimeError('missed invalid pair')
        with self.assertRaises(AssertionError):
            audit.reconstruct([first])
        with self.assertRaises(AssertionError):
            audit.reconstruct(invalid(first, first))
        for change in (dict(order=4), dict(root=-1), dict(root=0), dict(root=76), dict(side=True),
                       dict(map=124), dict(rival='other')):
            with self.assertRaises(AssertionError):
                audit.reconstruct(invalid(dict(first, **change)))
        for arm, t, col in [('base', 1, 2), ('base', 1, 1), ('release', 1, 0),
                            ('release', 1, 1), ('release', 1, 4), ('release', 0, 12)]:
            bad = deepcopy(first)
            bad[arm]['tape'][t, col] ^= 1
            with self.assertRaises(AssertionError):
                audit.observe(bad)
        unedited = next(row for row in panel() if row['root'] == -1)
        for change in (dict(outcome='a'), dict(ticks=10799)):
            with self.assertRaises(AssertionError):
                audit.observe(dict(unedited, release=dict(unedited['release'], **change)))


if __name__ == '__main__':
    unittest.main()
