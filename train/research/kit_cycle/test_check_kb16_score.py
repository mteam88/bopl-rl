"""Synthetic full panels for the scalar KB16 verifier. No artifact access."""
from copy import deepcopy
import unittest

import numpy as np

import check_kb16_score as audit


def game(kit, result, ticks, t, *, omit=False, jump=False, roll=None, other=False, next_roll=False):
    tape = np.zeros(((ticks+3)//4, 24), dtype=np.int32)
    slot = kit.index(16)
    tape[:, 6:9] = kit
    tape[:, 22:] = 65535
    if t >= 0:
        tape[t, 1] = int(jump) | (2 << ((slot+1) % 3)) | (0 if omit else 2 << slot)
        tape[t, 9+slot] = 1
        if roll is not None:
            tape[t+roll, 12+slot] = 2
        if other:
            tape[t, 12+(slot+1)%3] = 2
        if next_roll:
            tape[t+1, 1] = 2 << slot
    return dict(tape=tape, outcome=result, ticks=ticks)


def panel():
    for m in reversed(range(124)):
        for order, kit in enumerate(audit.ORDERS):
            for rival in ('r2', 'dc'):
                for seat in (1, 0):
                    if rival == 'dc' and not seat:
                        t = -1
                        a = b = game(kit, 'draw', 10800, t)
                    elif rival == 'dc':
                        t = 59
                        a = game(kit, 'draw', 237, t, roll=0)
                        b = game(kit, 'a', 241, t, omit=True, next_roll=True, other=True)
                    elif seat:
                        t = 31
                        a = game(kit, 'draw', 600, t, jump=True, roll=1, next_roll=True)
                        b = game(kit, 'draw', 600, t, omit=True, jump=True, roll=3, next_roll=True)
                    elif m < 62:
                        t = 45
                        a = game(kit, 'b', 600, t)
                        b = game(kit, 'a', 601, t, omit=True, other=True, next_roll=True)
                    else:
                        t = 45
                        a = game(kit, 'a', 6959, t, jump=True, roll=0, next_roll=True)
                        b = game(kit, 'b', 6960, t, omit=True, jump=True, roll=4)
                    yield dict(map=m, side=seat, rival=rival, order=order, kit=kit,
                               root=t, base=a, early=b)


class CheckRoll(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = audit.reconstruct(panel())

    def test_outcomes_and_denominators(self):
        self.assertEqual(self.report['games'], 5952)
        groups = self.report['groups']
        self.assertEqual(len(groups), 11)
        g = groups['all']
        self.assertEqual([g[k] for k in ('starts', 'edits', 'better', 'worse', 'equal',
                                         'both_live', 'jump_start', 'same_activation')],
                         [2976, 2232, 1116, 372, 744, 1488, 1116, 744])
        self.assertEqual(g['base'], dict(wins=372, losses=372, draws=2232, timeouts=744,
                                         early_wins=0, early_losses=372, late_wins=0, late_losses=0))
        self.assertEqual(g['early'], dict(wins=1116, losses=372, draws=1488, timeouts=744,
                                          early_wins=744, early_losses=0, late_wins=0, late_losses=372))
        self.assertEqual(groups['dc']['starts'], 1488)
        self.assertEqual(groups['dc']['delta_pp'], [25, 0])
        self.assertEqual(groups['dc']['next_roll_pp'], [50, 0])
        self.assertEqual(groups['seat1']['jump_start'], 744)
        self.assertEqual(groups['seat0']['next_roll_pp'][0], 0)

    def test_paired_map_widths(self):
        g = self.report['groups']['all']
        for name, avg, spread in [('delta_pp', 12.5, 25), ('early_pp', 18.75, 6.25),
                                  ('late_as_draw_pp', 18.75, 18.75), ('jump_on_pp', -12.5, 12.5),
                                  ('jump_off_pp', 25, 12.5), ('roll_pp', -37.5, 12.5),
                                  ('other_pp', 37.5, 12.5), ('next_roll_pp', 25, 25),
                                  ('roll4_pp', -37.5, 12.5)]:
            self.assertAlmostEqual(g[name][0], avg)
            self.assertAlmostEqual(g[name][1], 1.96*spread/123**.5)

    def test_all_orders(self):
        for order in range(6):
            g = self.report['groups'][f'order{order}']
            self.assertEqual(g['starts'], 496)
            for name, before, after in [('roll', 186, 0), ('other', 0, 186),
                                        ('next_roll', 186, 310), ('roll4', 310, 124)]:
                self.assertEqual((g[name+'_base'], g[name+'_early']), (before, after))

    def test_censoring_and_boundaries(self):
        for kit in audit.ORDERS:
            slot = kit.index(16)
            for live in range(1, 6):
                for lag in range(live):
                    a = game(kit, 'draw', 4*(31+live), 31, roll=lag, next_roll=live > 1)
                    self.assertEqual(audit.events(a['tape'], 31, slot),
                                     (lag == 0, False, live > 1, lag < 4))

    def test_corruption(self):
        def reject(*rows):
            def stream():
                yield from rows
                raise RuntimeError('accepted bad input')
            with self.assertRaises(AssertionError):
                audit.reconstruct(stream())
        first = next(panel())
        with self.assertRaises(AssertionError):
            audit.reconstruct([first])
        reject(first, first)
        for change in (dict(root=30), dict(root=60), dict(root=-1), dict(order=2),
                       dict(rival='other'), dict(side=True), dict(map=-1), dict(order=6)):
            reject(dict(first, **change))
        for t, field in ((30, 19), (31, 0), (31, 1), (31, 3), (31, 22)):
            row = deepcopy(first)
            row['early']['tape'][t, field] ^= 1
            reject(row)
        for code in (1, 3, 5):
            row = deepcopy(first)
            row['base']['tape'][31, 1] = code
            reject(row)
        unchanged = next(row for row in panel() if row['root'] < 0)
        for change in (dict(ticks=10799), dict(outcome='a')):
            reject(dict(unchanged, early=dict(unchanged['early'], **change)))


if __name__ == '__main__':
    unittest.main()
