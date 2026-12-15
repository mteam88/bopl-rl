"""Synthetic checks of the independent KB14 paired reconstruction."""
from copy import deepcopy
import unittest

import numpy as np

import check_kb14_score as audit


def game(kit, result, ticks, edited=False, roll=0, active=False):
    tape = np.zeros(((ticks+3)//4, 24), dtype=np.int32)
    slot = kit.index(16)
    tape[:, 6:9] = kit
    tape[:, 22:] = 65535
    tape[31, 1] = 1 | ((2 << slot) if edited else 0)
    tape[31, 9+slot] = 1
    tape[31, 12+slot] = roll
    tape[31, 17] = 1  # Simultaneous opposing actions do not count as prior activations.
    if active:
        tape[30, 19] = 1
    return dict(tape=tape, outcome=result, ticks=ticks)


def panel():
    for m in reversed(range(124)):
        for order, kit in enumerate(audit.ORDERS):
            for rival in ('r2', 'dc'):
                for seat in (1, 0):
                    root = 31
                    if rival == 'dc' and not seat:
                        root = -1
                        a = b = game(kit, 'draw', 10800)
                    elif rival == 'dc':
                        a = game(kit, 'draw', 125)
                        b = game(kit, 'a', 125, True, 2)
                    elif seat:
                        a = game(kit, 'draw', 600, roll=1)
                        b = game(kit, 'draw', 600, True, 1)
                    elif m < 62:
                        a = game(kit, 'b', 600, active=True)
                        b = game(kit, 'a', 601, True, active=True)
                        b['tape'][31, 12+(kit.index(16)+1)%3] = 1
                    else:
                        a = game(kit, 'a', 6959, roll=1, active=True)
                        b = game(kit, 'b', 6960, True, active=True)
                    yield dict(map=m, side=seat, rival=rival, order=order, kit=kit,
                               root=root, base=a, early=b)


class CheckRoll(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = audit.reconstruct(panel())

    def test_outcomes_and_denominators(self):
        self.assertEqual(self.report['games'], 5952)
        groups = self.report['groups']
        self.assertEqual(len(groups), 11)
        g = groups['all']
        self.assertEqual([g[k] for k in ('starts', 'edits', 'better', 'worse', 'equal', 'quiet_edits')],
                         [2976, 2232, 1116, 372, 744, 1488])
        self.assertEqual(g['base'], dict(wins=372, losses=372, draws=2232, timeouts=744,
                                         early_wins=0, early_losses=372, late_wins=0, late_losses=0))
        self.assertEqual(g['early'], dict(wins=1116, losses=372, draws=1488, timeouts=744,
                                          early_wins=744, early_losses=0, late_wins=0, late_losses=372))
        self.assertEqual(groups['dc']['starts'], 1488)
        self.assertEqual(groups['dc']['delta_pp'], [25, 0])
        self.assertEqual(groups['seat1']['quiet_pp'], [25, 0])
        self.assertEqual(groups['seat0']['quiet_pp'], [0, 0])
        self.assertEqual(groups['r2']['quiet_edits'], 744)

    def test_paired_map_widths(self):
        g = self.report['groups']['all']
        for name, avg, spread in [('delta_pp', 12.5, 25), ('early_pp', 18.75, 6.25),
                                  ('late_as_draw_pp', 18.75, 18.75), ('roll_pp', 12.5, 12.5),
                                  ('quiet_pp', 12.5, 0), ('active_pp', 0, 25)]:
            self.assertAlmostEqual(g[name][0], avg)
            self.assertAlmostEqual(g[name][1], 1.96*spread/123**.5)

    def test_activation_by_slot(self):
        for order in range(6):
            g = self.report['groups'][f'order{order}']
            self.assertEqual([g[k] for k in ('starts', 'roll_base', 'roll_early', 'roll_gains', 'roll_losses')],
                             [496, 186, 248, 124, 62])
            self.assertAlmostEqual(g['roll_pp'][0], 12.5)

    def test_corruption(self):
        def require_failure(*rows):
            def stream():
                yield from rows
                raise RuntimeError('accepted bad input')
            with self.assertRaises(AssertionError):
                audit.reconstruct(stream())
        first = next(panel())
        with self.assertRaises(AssertionError):
            audit.reconstruct([first])
        require_failure(first, first)
        for change in (dict(root=30), dict(root=-1), dict(order=2), dict(rival='other'),
                       dict(side=True), dict(map=-1), dict(order=6)):
            require_failure(dict(first, **change))
        for t, field in ((30, 19), (31, 0), (31, 1), (31, 3), (31, 22)):
            row = deepcopy(first)
            row['early']['tape'][t, field] ^= 1
            require_failure(row)
        unchanged = next(row for row in panel() if row['root'] < 0)
        for change in (dict(ticks=10799), dict(outcome='a')):
            require_failure(dict(unchanged, early=dict(unchanged['early'], **change)))


if __name__ == '__main__':
    unittest.main()
