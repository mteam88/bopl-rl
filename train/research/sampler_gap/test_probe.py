import unittest

from .probe import SINGLE, U32, compare, law, native, uniform32, warp


class SamplerTest(unittest.TestCase):
    def test_inversion(self):
        # Includes a decreasing boundary, exact ties and fallback below the last index.
        boundaries = [0.5, 0.5, 0.375, 0.625, 0.625]
        p, fallback = law(boundaries, 3, 8, lambda x: x / 8)
        self.assertEqual(p, [0.5, 0, 0, 0.5, 0])
        self.assertEqual(fallback, 3/8)

    def test_saturated_tail(self):
        row = [0.] + [-50.]*4
        mask = [True]*5
        self.assertLess(uniform32(U32-129), 1.)
        self.assertEqual(uniform32(U32-128), 1.)
        self.assertEqual(native(row, mask), [1., 0., 0., 0., 0.])
        p, fallback, _, _ = warp(row, mask)
        self.assertEqual(p[-1], fallback)
        self.assertEqual(fallback, 128/U32)

    def test_masked_seam(self):
        row = [0., 0., -2., -2., 0., -1.] + [0.]*10
        p, _, cuts, _ = warp(row, SINGLE)
        self.assertTrue(cuts[6] > max(cuts[:6]))
        self.assertEqual(p[6], 512/U32)
        self.assertEqual(native(row, SINGLE)[6], 0.)
        self.assertEqual(sum(p), 1.)
        # A locked/renewable singleton is safe, including fallback.
        self.assertEqual(compare(row, [i == 3 for i in range(16)])[:3], (0., 0., 0.))

    def test_shift_sensitivity(self):
        row = [0., 0., 0., -50., -50.]
        a, b = (compare([x+s for x in row], [True]*5) for s in (0, 1e6))
        self.assertLess(a[0], 1e-6)
        self.assertGreater(b[0], 0.02)
        self.assertEqual(a[1], b[1])
