"""Synthetic E01 model, fit and validation checks. No game or label files."""
import unittest

import numpy as np
import torch
import measure
import scorer


class TestFit(unittest.TestCase):
    def test_target_order(self):
        a = np.zeros((1, 2, 3, 4, 24))
        a[0, 0, 2, 1, 0] = 4
        a[0, 1, 1, 1, 16] = 8
        a[0, :, 0, 1, 15] = 6
        a[0, :, 2, 1, 23] = 8
        a[..., 11] = 12
        expected = torch.zeros(1, 4, 37)
        expected[0, 1, [0, 19, 6, 36]] = torch.tensor([2., 4., 6., 8.])
        torch.testing.assert_close(scorer.targets(a), expected-expected.mean(1, keepdim=True))

    def test_seed_mask_permutation_and_no_training_on_validation(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(42)
        obs = np.zeros((19, 4836), 'f')
        lag = np.zeros((19, 3, 271), 'f')
        menu = rng.integers([256, 16, 5], size=(19,4,3))
        x = scorer.inputs(obs, lag, menu, -rng.random(menu.shape), rng.normal(size=(19,512)))
        labels = scorer.targets(rng.normal(size=(16,2,3,4,24)))
        def make(arm):
            torch.manual_seed(42)
            return scorer.Scorer(x, arm != 'Y')
        state, effects = make('State'), make('Effects')
        torch.testing.assert_close(state.state_dict(), effects.state_dict(), rtol=0, atol=0)
        baseline = state(x)
        x['entities'].fill_(30)
        x['slimes'].fill_(-30)
        x['action'] = x['action'][:, [3,1,0,2]]
        torch.testing.assert_close(state(x), baseline[:, [3,1,0,2]])
        net, q = scorer.fit(x, labels, 16, 'Effects', 321)
        self.assertEqual(q.shape, (3,4))
        x['y'][16:] *= -1
        other, _ = scorer.fit(x, labels, 16, 'Effects', 321)
        torch.testing.assert_close(net.state_dict(), other.state_dict(), rtol=0, atol=0)
        for arm in ('Y','State'):
            scorer.fit(x, labels, 16, arm, 321)

    def test_paired_games_and_matched_uniform(self):
        counts = np.tile([1, 3, 1, 0], 31)
        q = np.tile([[0.,6,0,0], [0,0,6,0], [0,0,6,0], [0,0,6,0], [0,6,0,0]], (31,1))
        scores = q.copy()
        scores[:, 2] = 0  # ties at the three-root game keep raw
        raw = np.zeros_like(q)
        r = measure.evaluate(q, raw, dict(Effects=scores, State=raw, Y=raw), counts)
        self.assertTrue(r['advance'])
        self.assertEqual(r['Effects']['vs_raw']['simultaneous'], [3,3])
        self.assertEqual(r['Effects']['vs_uniform']['mean'], 2)
        self.assertEqual(r['Effects']['override']['mean'], .5)
        self.assertEqual(r['uniform_vs_raw']['mean'], 1.5)
        self.assertEqual(r['empty_games'], 31)
        r = measure.evaluate(q, scores, dict(Effects=scores, State=q, Y=raw), counts)
        self.assertFalse(r['advance'])
        self.assertEqual(r['Effects']['vs_State']['mean'], -1.5)


if __name__ == '__main__':
    unittest.main()
