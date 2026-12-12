"""Synthetic tests only; no game artifacts, models or shared libraries."""
import json
import unittest

import numpy as np

if __package__:
    from . import cross_score as s
else:
    import cross_score as s


def record(n, gain=1.):
    q = np.zeros((min(n, 64), 2, 3, 4))
    q[..., 1] = gain
    return n, q


class CrossScoreTest(unittest.TestCase):
    def test_fresh_draw_at_depth_six_and_first_tie(self):
        # h1 picks raw on A (tie), alt2 on B (tie); h3 picks alt2/alt1;
        # h6 picks alt1/alt2. A's alternative average is 4; B's is 7.
        q = np.array([[[[1, 1, 0, 1], [0, 0, 1, 0], [2, 8, 5, -1]],
                       [[0, 0, 1, 1], [0, 1, 0, 0], [3, 4, 10, 7]]]], dtype=float)
        expected = [[1.5, .5, .5, 1, .5], [6.5, 3.5, 1, 1, 1], [2, -1, 1, 1, 0]]
        np.testing.assert_allclose(s._game(q), expected)
        np.testing.assert_allclose(s._game(q[:, ::-1]), expected)
        flat = np.zeros_like(q)
        np.testing.assert_allclose(s._game(np.concatenate([q, flat])), np.array(expected)/2)

    def test_weights_tracks_zeros_and_pairing(self):
        group = [record(0), record(1, 2), record(128, 4), record(64, 6)]
        out = s.analyze(group * 124)
        json.dumps(out, allow_nan=False)
        a = out['all']
        self.assertEqual(a['empty_games'], 124)
        self.assertEqual(a['eligible'], 193 * 124)
        self.assertEqual(a['sampled'], 129 * 124)
        self.assertEqual(a['equal_game']['h1']['override_rate']['mean'], .75)
        self.assertEqual(a['equal_game']['h1']['vs_raw'], {'mean': 3, 'ci95': [3, 3]})
        self.assertEqual(out['generalist']['equal_game']['h1']['vs_raw']['mean'], 1)
        self.assertEqual(out['stress']['equal_game']['h1']['vs_raw']['mean'], 5)
        self.assertAlmostEqual(a['exposure']['h1']['vs_raw']['mean'], (2+128*4+64*6)/193)

    def test_paired_map_bootstrap_and_ratio(self):
        # Every map has a distinct gain but h3 and h6 are identical within map.
        gains = np.arange(1, 125)
        data = []
        for g in gains:
            n, q = record(g, g)
            q[:, :, 0] = 0
            data.extend([(n, q)] * 4)
        out = s.analyze(data)['all']
        rng = np.random.Generator(np.random.PCG64(81673999))
        sampled = gains[rng.integers(124, size=(10000, 124))]
        for label, y in [('equal_game', sampled.mean(1)),
                         ('exposure', (sampled**2).sum(1)/sampled.sum(1))]:
            np.testing.assert_allclose(out[label]['h1_minus_h6']['vs_raw']['ci95'],
                                       np.quantile(-y, [.025, .975]))
            self.assertEqual(out[label]['h3_minus_h6']['vs_raw']['ci95'], [0, 0])

    def test_empty_and_sparse_support(self):
        out = s.analyze([record(1)] + [record(0)] * 495)
        self.assertIsNone(out['stress']['exposure'])
        self.assertEqual(out['stress']['equal_game']['h3']['vs_raw']['mean'], 0)
        self.assertLess(out['all']['exposure']['valid_resamples'], 10000)
        self.assertEqual(out['all']['exposure']['h3']['vs_raw']['ci95'], [1, 1])
        json.dumps(out, allow_nan=False)

    def test_opposite_target_ranks(self):
        n, q = record(1)
        q[0, 1, :, 2] = 2
        # A selects 1, scores -4 on B. B selects 2, scores -8 on A.
        t = np.array([[[0., 3., -8., 1.], [0., -4., 1., 5.]]])
        out = s.analyze([(n,q)]*496, [t]*496)['all']['equal_game']
        for depth in ('h1','h3','h6'):
            self.assertEqual(out[depth]['vs_raw']['mean'], -6)
        for bad in ([], [t[:0]]*496, [t*np.nan]*496, [None]*496):
            with self.assertRaises(ValueError):
                s.analyze([(n,q)]*496, bad)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            s.analyze([record(1)] * 495)
        for bad in [(-1, record(0)[1]), record(1, np.nan), record(1, np.inf), (2, record(1)[1]),
                    (0, np.zeros((0, 2, 4, 3))), (1, record(1)[1].astype(np.float32))]:
            with self.assertRaises(ValueError):
                s.analyze([bad] + [record(0)] * 495)


if __name__ == '__main__':
    unittest.main()
