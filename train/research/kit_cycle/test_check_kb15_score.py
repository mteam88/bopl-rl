"""Synthetic full panels for the scalar KB15 verifier. No artifact access."""
from copy import deepcopy
import unittest

import numpy as np

import check_kb15_score as audit


def game(kit, result, ticks, t, *, stripped=False, jump=False, fired=0, run=1, next_jump=False):
    tape = np.zeros(((ticks+3)//4, 24), dtype=np.int32)
    slot = kit.index(16)
    tape[:, 6:9] = kit
    tape[:, 22:] = 65535
    if t >= 0:
        tape[t:t+run, 1] = 2 << slot
        tape[t, 1] |= int(jump) | (0 if stripped else 2 << ((slot+1) % 3))
        tape[t, 9+slot] = 1
        tape[t, 12+slot] = fired
        if next_jump:
            tape[t+1, 1] |= 1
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
                        a = game(kit, 'draw', 237, t, fired=2)
                        b = game(kit, 'a', 241, t, stripped=True, run=2, next_jump=True)
                    elif seat:
                        t = 31
                        a = game(kit, 'draw', 600, t, jump=True, fired=1, run=4, next_jump=True)
                        b = game(kit, 'draw', 600, t, stripped=True, jump=True, fired=1, run=2)
                        b['tape'][t+3, 1] = 2 << kit.index(16)  # A restart cannot complete the run.
                    elif m < 62:
                        t = 45
                        a = game(kit, 'b', 600, t, next_jump=True)
                        b = game(kit, 'a', 601, t, stripped=True, run=4)
                        b['tape'][t, 12+(kit.index(16)+1)%3] = 1
                    else:
                        t = 45
                        a = game(kit, 'a', 6959, t, fired=1, run=4)
                        b = game(kit, 'b', 6960, t, stripped=True, fired=1)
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
                         [2976, 2232, 1116, 372, 744, 1488, 744, 1116])
        self.assertEqual(g['base'], dict(wins=372, losses=372, draws=2232, timeouts=744,
                                         early_wins=0, early_losses=372, late_wins=0, late_losses=0))
        self.assertEqual(g['early'], dict(wins=1116, losses=372, draws=1488, timeouts=744,
                                          early_wins=744, early_losses=0, late_wins=0, late_losses=372))
        self.assertEqual(groups['dc']['starts'], 1488)
        self.assertEqual(groups['dc']['delta_pp'], [25, 0])
        self.assertEqual(groups['dc']['jump_edge_pp'], [50, 0])
        self.assertEqual(groups['seat1']['jump_start'], 744)
        self.assertEqual(groups['seat0']['keep2_pp'][0], 0)

    def test_paired_map_widths(self):
        g = self.report['groups']['all']
        for name, avg, spread in [('delta_pp', 12.5, 25), ('early_pp', 18.75, 6.25),
                                  ('late_as_draw_pp', 18.75, 18.75), ('roll_pp', -25, 0),
                                  ('keep2_pp', 25, 25), ('keep4_pp', -25, 25),
                                  ('jump_edge_pp', 12.5, 12.5)]:
            self.assertAlmostEqual(g[name][0], avg)
            self.assertAlmostEqual(g[name][1], 1.96*spread/123**.5)

    def test_all_orders(self):
        for order in range(6):
            g = self.report['groups'][f'order{order}']
            self.assertEqual(g['starts'], 496)
            for name, before, after in [('roll', 310, 186), ('keep2', 186, 310),
                                        ('keep4', 186, 62), ('jump_edge', 62, 124)]:
                self.assertEqual((g[name+'_base'], g[name+'_early']), (before, after))

    def test_censoring_and_jump_edges(self):
        kit = (28, 14, 16)
        for live in range(1, 6):
            a = game(kit, 'draw', 4*(31+live), 31, run=5, next_jump=live > 1)
            self.assertEqual(audit.events(a['tape'], 31, 2), (False, live >= 2, live >= 4, live >= 2))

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
