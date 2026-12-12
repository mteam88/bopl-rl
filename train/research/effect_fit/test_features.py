"""Synthetic tests only; no E00 artifacts, simulator or Torch imports."""
from itertools import permutations
import unittest

import numpy as np

if __package__:
    from . import features as f
else:
    import features as f


def slot(own, index, ability, ready=1):
    r = np.zeros(18, 'f')
    r[[0, 1, 3, 7, 14, 15, 17]] = [1, own, index/2, ready, 1, not own, ability]
    return r


class Pack(unittest.TestCase):
    def setUp(self):
        self.obs = obs = np.zeros((2, 4836), 'f')
        obs[0, [87, 88, 126, 131, 132, 155, 156, 169, 204, 4812]] = [.25, .5, 1, .7, -.2, 0, 1, 1, .34, .8]
        obs[0, 684:792].reshape(6, 18)[:] = [slot(True, 2, 4, 0), slot(True, 0, 12),
                                             slot(False, 2, 39), slot(False, 1, 30),
                                             slot(False, 1, 20), slot(True, 1, 10)]
        obs[0, [1116, 1116+47, 3420, 3420+41]] = [1, 39, 1, .25]
        self.lag = np.zeros((2, 3, 271), 'f')
        self.lag[0, 0, 0] = 1
        self.lag[0, 0, 1:] = obs[0, f.COLS]
        self.lag[0, 0, 1+21] = .125
        self.menu = np.array([[[0, 0, 0], [1, 2, 1], [255, 10, 0], [65, 9, 4]]] * 2, 'i')
        self.lp = -np.arange(24, dtype='f').reshape(2, 4, 3)

    def pack(self):
        return f.pack(self.obs, self.lag, self.menu, self.lp)

    def test_shapes_masks_and_batches(self):
        expected = dict(context=(1449,), action=(4, 143), entities=(48, 86),
                        slimes=(32, 42), entities_mask=(48,), slimes_mask=(32,))
        batch = self.pack()
        for sel in [slice(None, 0), slice(1, 2), slice(None, None, -1)]:
            got = f.pack(*(v[sel] for v in (self.obs, self.lag, self.menu, self.lp)))
            self.assertEqual(got.keys(), expected.keys())
            for k, shape in expected.items():
                self.assertEqual(got[k].shape, (len(self.obs[sel]), *shape))
                self.assertTrue(got[k].dtype == np.float32 and got[k].flags.c_contiguous)
                np.testing.assert_array_equal(got[k], batch[k][sel])
        for name in ['entities', 'slimes']:
            self.assertEqual(batch[name + '_mask'].sum(), 1)
            self.assertFalse(batch[name][batch[name + '_mask'] == 0].any())
        self.assertEqual(batch['entities'][0, 0, -1], 1)
        self.assertEqual(batch['slimes'][0, 0, -1], .25)

    def test_no_privileged_or_missing_values(self):
        before = self.pack()
        self.obs[:, 4764:4812] = np.nan
        self.obs[1, 1117:1164] = np.nan
        self.obs[1, 3421:3462] = np.nan
        self.obs[1, 110:126] = np.nan  # hidden rival player, position-known stays zero
        self.obs[1, 127:166] = np.nan
        self.obs[1, 684:702] = slot(False, 1, 13)
        self.lag[:, 1:, 1:] = np.nan
        for k, value in self.pack().items():
            np.testing.assert_array_equal(before[k], value)
        self.assertTrue(np.isnan(self.obs[:, 4764:4812]).all())

    def test_every_option_permutation(self):
        base = self.pack()
        for p in permutations(range(4)):
            got = f.pack(self.obs, self.lag, self.menu[:, p], self.lp[:, p])
            for k, value in got.items():
                np.testing.assert_array_equal(base[k][:, p] if k == 'action' else base[k], value)

    def test_controller_gaps_clone_boundary_and_lag(self):
        c = self.pack()['context'][0]
        s = c[516:798].reshape(6, 47)
        np.testing.assert_array_equal(s[:, 0], [1, 0, 1, 0, 1, 1])
        np.testing.assert_array_equal(s[:, 8:], f.ID[[12, 0, 4, 0, 30, 39]])
        np.testing.assert_array_equal(s[:, 4], [1, 0, 0, 0, 1, 1])
        np.testing.assert_array_equal(np.nonzero(c[798:])[0], [0, 22])
        self.assertEqual(c[798 + 22], .125)
        self.assertEqual(c[492], np.float32(.8))
        self.obs[0, 684+2*18:684+3*18] = slot(True, 0, 29)
        s = self.pack()['context'][0, 516:798].reshape(6, 47)
        np.testing.assert_array_equal(s[:, 8:], f.ID[[12, 0, 4, 0, 0, 0]])

    def test_choice_conditioning_reaches_right_fields(self):
        a = self.pack()['action'][0]
        np.testing.assert_array_equal(a[0, 16:19], [1, 0, 0])
        np.testing.assert_array_equal(a[1, 16:19], [0, 1, 0])
        np.testing.assert_allclose(a[1, 21:24], [1, .25, .7])
        np.testing.assert_allclose(a[1, 27:30], [0, .5, -.2])
        self.assertEqual(a[0, 33], 0)  # no aim: no ray
        self.assertEqual(a[1, 33], np.float32(.34))
        self.assertEqual(a[2, 33], np.float32(.34))  # wraps to ray zero
        np.testing.assert_array_equal(a[2, -78:-39], f.ID[12] + f.ID[4])
        np.testing.assert_array_equal(a[2, -39:], f.ID[12])
        np.testing.assert_array_equal(a[3, -78:-39], f.ID[4])
        self.assertFalse(a[3, -39:].any())

    def test_refuse_out_of_contract(self):
        for array, key, bad in [(self.menu, (0, 0, 0), 256), (self.menu, (0, 1, 1), -1),
                                (self.menu, (0, 2, 2), 5), (self.lp, (0, 0, 0), np.inf),
                                (self.obs, (0, 684+17), 2.5), (self.obs, (0, 684+3), 1.5),
                                (self.obs, (0, 1116+47), 40), (self.obs, (0, 3420), .25),
                                (self.obs, (0, 87), np.nan), (self.lag, (0, 1, 0), .5)]:
            saved = array[key]
            array[key] = bad
            with self.assertRaises(ValueError):
                self.pack()
            array[key] = saved
        with self.assertRaises(ValueError):
            f.pack(self.obs, self.lag[:1], self.menu, self.lp)


if __name__ == '__main__':
    unittest.main()
