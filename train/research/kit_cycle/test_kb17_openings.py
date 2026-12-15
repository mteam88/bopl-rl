import unittest

import numpy as np

from kb17_openings import PARTITION, compare, first, opening_summary, timing


def event(kit, slot, step=5, pressed=14, ready=(1, 1, 1)):
    x = np.zeros((151, 24), np.int32)
    x[:, 6:9] = kit
    x[step, 1] = pressed
    x[step, 9:12] = ready
    x[step, 12+slot] = 2
    return x


class Openings(unittest.TestCase):
    def test_boundary_and_unknown(self):
        kit = (1, 2, 3)
        self.assertIsNone(first(event(kit, 1, 150), kit))
        self.assertEqual(first(event(kit, 1, 149), kit).ability, 2)
        for col in (6, 13):
            x = event(kit, 0)
            x[6, 12] = 1
            x[5, col] = 7
            got = compare(first(x, kit), None)
            self.assertTrue(got['ambiguous'])
            self.assertFalse(got['supported_contest'])
            self.assertEqual(sum(got[k] for k in PARTITION), 1)

    def test_identity(self):
        k, r = (1, 2, 3), (2, 3, 1)
        a = first(event(k, 0), k)
        b = first(event(r, 0), r)
        row = compare(a, b)
        for key in ('different', 'same_slot', 'same_buttons', 'aligned',
                    'aligned_same_time', 'aligned_same_buttons'):
            self.assertTrue(row[key])
        self.assertTrue(compare(a, first(event(r, 2), r))['same'])
        self.assertFalse(compare(a, first(event(r, 1), r))['aligned'])
        self.assertTrue(compare(a, None)['supported_only'])
        self.assertTrue(compare(None, a)['missing_only'])
        self.assertTrue(compare(None, None)['neither'])

    def test_ready_subset_and_time(self):
        k, r = (1, 2, 3), (2, 3, 1)
        a = first(event(k, 0, pressed=7), k)
        b = first(event(r, 0, step=6, ready=(1, 0, 1)), r)
        row = compare(a, b)
        self.assertTrue(row['aligned_different_buttons'])
        self.assertFalse(row['aligned_same_time'])
        self.assertFalse(compare(a, first(event(r, 0, pressed=7), r))['aligned'])
        self.assertFalse(compare(a, first(event(r, 0, pressed=3), r))['missing_contest'])

    def test_map_width(self):
        x = np.zeros((124, 4, 2, 4), int)
        x[:62, ..., 0] = 1
        x[62:, ..., 1] = 1
        got = opening_summary(x)
        self.assertEqual(got['counts']['mixed7'], 496)
        self.assertAlmostEqual(got['mixed_minus_ordinary']['mean'][1], 98/np.sqrt(123))
        self.assertEqual(got['mixed_minus_ordinary']['mean'][0], 0)

    def test_late_contributions(self):
        x = np.zeros((124, 4, 2, 2, 4), int)
        t = np.full_like(x, 6959)
        x[:, ::2, :, 1, 0] = 50
        t[:, ::2, :, 1, 0] = 6960
        x[:, 1::2, :, 0, 2] = 50
        got = timing(x, t)
        self.assertEqual(got['all']['shift_pp']['mixed'], [0, 0])
        self.assertEqual(got['dc']['late']['missing']['counts']['mixed7'], 496)
        for k, v in [('total', 50), ('before6960', 25), ('from6960', 25)]:
            self.assertEqual(got['dc_minus_r2'][k]['mean'], [v, 0])


if __name__ == '__main__':
    unittest.main()
