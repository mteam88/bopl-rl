"""Synthetic labels only. No simulator, shared library or stored games."""
import json
import unittest

import numpy as np

if __package__:
    from . import mechanism as m
else:
    import mechanism as m


def game(n):
    series = np.zeros(n, dtype=[('menu', 'i4', (4, 3))])
    effects = np.zeros((n, 2, 3, 4, 24))
    return series, (np.arange(n), None, effects)


class MechanismTest(unittest.TestCase):
    def test_opposite_deltas_events_and_ties(self):
        t, record = game(1)
        a, b = record[2][0]
        a[:, 1, 0], b[:, 2, 0] = 10, 20
        # A chooses 1, which loses on B. B chooses 2, which gains on A.
        b[2, 1, 0], a[2, 2, 0], a[2, 2, 2] = -2, 4, 3
        b[:, 1, 13], b[2, 1, 12] = 1, 1
        a[1:, 2, 14], a[2, 2, 20] = 1, 1
        a[2, 0, 14] = 1  # final vectors match; d3 still differed
        b[1, :, 0] = 1   # h3 tie -> raw; A's +4 disappears
        out = m.analyze([t], [record])
        z = out['h6']
        self.assertEqual(z['total'], dict(comparisons=2, mass=1, net=1, positive=2,
                                          negative=-1, reward=1.5, leaf=-.5))
        self.assertEqual(z['joint']['own_first/more_self']['net'], -1)
        self.assertEqual(z['joint']['own_later/more_rival']['net'], 2)
        self.assertEqual(out['h3']['activation']['raw']['mass'], .5)
        self.assertEqual(out['h3']['total']['net'], -1)
        self.assertEqual(out['h1'], z)

    def test_no_activation_packet_subset_and_weights(self):
        t, r = game(5)
        t['menu'][:, 1] = [[1,1,0], [0,1,0], [1,0,0], [0,2,0], [1,1,0]]
        a = r[2]
        a[..., 1, 0] = 3
        a[4, ..., 1, 21] = 1
        u, s = game(1)
        s[2][..., 1, 0] = 6
        s[2][..., :2, 13] = 1
        s[2][..., 0, 12] = 1
        e, empty = game(0)
        z = m.analyze([t,u,e], [r,s,empty])['h6']
        self.assertAlmostEqual(z['total']['net'], 3)
        self.assertAlmostEqual(z['activation']['own_matched']['net'], 2)
        self.assertAlmostEqual(z['joint']['own_matched/fewer_self']['net'], 2)
        self.assertAlmostEqual(z['activation']['rival_only']['net'], .2)
        for k in ('both', 'jump', 'aim', 'neither'):
            self.assertAlmostEqual(z['no_activation_packet'][k]['net'], .2)
        self.assertAlmostEqual(z['activation']['neither']['net'], .8)

    def test_packet_uses_sampled_indices_not_prefix(self):
        t, _ = game(8)
        t['menu'][6, 1] = [1, 0, 0]
        t['menu'][7, 1] = [0, 1, 0]
        _, (_, _, a) = game(2)
        a[0, ..., 1, 0], a[1, ..., 1, 0] = 4, 2
        z = m.analyze([t], [(np.array([6, 7]), None, a)])['h6']
        self.assertEqual(z['no_activation_packet']['aim']['net'], 2)
        self.assertEqual(z['no_activation_packet']['jump']['net'], 1)

    def test_empty(self):
        t, r = game(0)
        out = m.analyze([t], [r])
        self.assertEqual(out['h1']['total']['net'], 0)
        self.assertEqual(out['h6']['joint'], {})
        json.dumps(out, allow_nan=False)
