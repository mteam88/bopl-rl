"""Synthetic KB18 panels, including partial final windows and changed slot IDs."""
from copy import deepcopy
import unittest

import numpy as np

import check_kb18_score as audit


def game(kit, result, ticks, t, *, early=False, jump=False, lag=None):
    x = np.zeros(((ticks+3)//4, 24), np.int32)
    x[:, 6:9] = kit
    x[:, 22:] = 65535
    if t >= 0:
        roll, beam = kit.index(16), kit.index(28)
        x[31, 1] = (2 << roll) | (2 << beam)
        x[31, 9+roll] = x[31, 12+roll] = 1
        x[t, 9+beam] = 1
        x[t, 1] = int(jump) | ((2 << beam) if early else 0)
        if lag is not None:
            x[t+lag, 12+beam] = 2
    return dict(tape=x, outcome=result, ticks=ticks)


def panel():
    for m in reversed(range(124)):
        for order, kit in enumerate(audit.ORDERS):
            for rival in ('r2', 'dc'):
                for seat in (1, 0):
                    if rival == 'dc' and not seat:
                        t = -1
                        a = b = game(kit, 'draw', 10800, t)
                    elif rival == 'dc':
                        t = 149
                        a = game(kit, 'draw', 600, t, jump=True)
                        b = game(kit, 'a', 601, t, early=True, jump=True, lag=0)
                    elif seat:
                        t = 146
                        a = game(kit, 'draw', 600, t, lag=3)
                        b = game(kit, 'draw', 601, t, early=True, lag=4)
                    elif m < 62:
                        t = 32
                        a = game(kit, 'b', 600, t)
                        b = game(kit, 'a', 601, t, early=True, lag=15)
                    else:
                        t = 32
                        a = game(kit, 'a', 6959, t, lag=16)
                        b = game(kit, 'b', 6960, t, early=True, lag=1)
                        b['tape'][t+1, 6+kit.index(14)] = -1
                    yield dict(map=m, side=seat, rival=rival, order=order, kit=kit,
                               root=t, base=a, early=b)


class CheckBeam(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = audit.reconstruct(panel())

    def test_denominators(self):
        self.assertEqual(self.report['games'], 5952)
        groups = self.report['groups']
        self.assertEqual(len(groups), 11)
        g = groups['all']
        self.assertEqual([g[k] for k in ('starts', 'edits', 'better', 'worse', 'equal',
                                         'both_live', 'jump_start', 'same_activation')],
                         [2976, 2232, 1116, 372, 744, 1488, 744, 1488])
        self.assertEqual(g['base'], dict(wins=372, losses=372, draws=2232, timeouts=744,
                                         early_wins=0, early_losses=372, late_wins=0, late_losses=0))
        self.assertEqual(g['early'], dict(wins=1116, losses=372, draws=1488, timeouts=744,
                                          early_wins=0, early_losses=0, late_wins=0, late_losses=372))
        self.assertEqual(groups['dc']['delta_pp'], [25, 0])
        self.assertEqual(groups['r2']['beam4_pp'], [-50, 0])
        self.assertEqual(groups['seat1']['jump_start'], 744)
        self.assertEqual(groups['seat0']['starts'], 1488)

    def test_paired_map_widths(self):
        g = self.report['groups']['all']
        for name, avg, spread in [('delta_pp', 12.5, 25), ('early_pp', 6.25, 6.25),
                                  ('late_as_draw_pp', 18.75, 18.75), ('beam_pp', 25, 0),
                                  ('beam4_pp', 0, 0), ('beam16_pp', 37.5, 12.5),
                                  ('beam600_pp', 0, 25)]:
            self.assertAlmostEqual(g[name][0], avg)
            self.assertAlmostEqual(g[name][1], 1.96*spread/123**.5)

    def test_all_orders(self):
        for order in range(6):
            g = self.report['groups'][f'order{order}']
            self.assertEqual(g['starts'], 496)
            for name, before, after in [('beam', 0, 124), ('beam4', 124, 124),
                                        ('beam16', 124, 310), ('beam600', 186, 186)]:
                self.assertEqual((g[name+'_base'], g[name+'_early']), (before, after))

    def test_attribution_and_horizons(self):
        for kit in audit.ORDERS:
            for t in (32, 134, 146, 149):
                for lag in (0, 1, 3, 4, 15, 16, 149-t, 150-t):
                    x = game(kit, 'draw', 4*(t+lag)+1, t, lag=lag)['tape']
                    self.assertEqual(audit.events(x, t, kit), (lag == 0, lag <= 3, lag <= 15, t+lag <= 149))
                    x[-1, 6+kit.index(16)] = -1
                    self.assertFalse(any(audit.events(x, t, kit)))
            x = game(kit, 'draw', 601, 149, lag=0)['tape']
            x[149, 6:9] = -1
            x[150, 12+kit.index(28)] = 1
            self.assertEqual(audit.events(x, 149, kit), (False, True, True, False))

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
        for change in (dict(root=31), dict(root=150), dict(root=-1), dict(order=2),
                       dict(rival='other'), dict(side=True), dict(map=-1), dict(order=6)):
            reject(dict(first, **change))
        t = first['root']
        for j, field in ((t-1, 19), (t, 0), (t, 1), (t, 3), (t, 22)):
            row = deepcopy(first)
            row['early']['tape'][j, field] ^= 1
            reject(row)
        for code in (2, 4, 7, 15):
            row = deepcopy(first)
            row['base']['tape'][t, 1] = code
            reject(row)
        unchanged = next(row for row in panel() if row['root'] < 0)
        for change in (dict(ticks=10799), dict(outcome='a')):
            reject(dict(unchanged, early=dict(unchanged['early'], **change)))


if __name__ == '__main__':
    unittest.main()
