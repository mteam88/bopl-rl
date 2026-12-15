import unittest

import numpy as np

from kb19_coupling import check_noise, mismatch, torch


class TestCoupling(unittest.TestCase):
    def test_exact(self):
        for p, q, mismatch_rate in [
            ([0, 1, 0], [0, 9, 0], 0), ([1, 0], [0, 1], 1),
            ([3, 1], [1, 3], .5), ([1, 1, 0], [0, 1, 1], 2/3),
        ]:
            self.assertAlmostEqual(mismatch(np.array([p, q])), mismatch_rate)
            self.assertAlmostEqual(mismatch(np.array([q, p])), mismatch_rate)

    def test_noise(self):
        gen = torch.Generator().manual_seed(67)
        prob = torch.randn(7, 2, 256, generator=gen).softmax(2)
        rng = gen.get_state().numpy()
        aim = np.stack([torch.multinomial(p.contiguous(), 1, generator=torch.Generator().set_state(
            torch.from_numpy(rng))).numpy().ravel() for p in prob.unbind(1)], axis=1)
        lanes = np.array([1, 5])
        args = np.ones(7), lanes, aim[lanes], prob.numpy()[lanes], np.tile(rng, (2, 1))
        check_noise(*args)
        args[2][0, 0] ^= 1
        with self.assertRaises((ValueError, RuntimeError, AssertionError, SystemExit)):
            check_noise(*args)


if __name__ == '__main__':
    unittest.main()
