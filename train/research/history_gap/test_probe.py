"""Synthetic, no checkpoints or game binaries required."""
import sys
import unittest
from unittest.mock import patch
from . import probe
from .probe import np, torch, parity

sys.path.insert(0, str(probe.ROOT/'eval'))
import gpu_eval as gpu


def fixture():
    shape = dict(set_dim=32, set_inner=16, flat_dim=32, ffn_dim=32, pre_ffn_dim=32,
                 critic_dim=32, ent_attn=2, geo_ext=1)
    meta = dict(hidden=32, aim_ar=1, aim_fourier=4, v4_shape=shape)
    weights = gpu.policy_v4.init_weights(32, aim_ar=1, **shape)
    with patch.object(gpu, 'read_checkpoint', return_value=(weights, meta)):
        actor = gpu.FastV4Actor('unused.bin', device='cpu', use_bf16=False)
    rng = np.random.default_rng(7)
    obs = rng.normal(size=(3, actor.policy.obs_size)).astype(np.float32)
    mask = np.ones(277, np.uint8)
    mask[257:272] = 0
    return actor, [[(x, mask, np.zeros(165)) for x in obs[:i]] for i in (1, 3)]


class TestHistory(unittest.TestCase):
    def test_conditional_aim_and_masks(self):
        mask = np.ones(277, np.uint8)
        a = np.zeros(165)
        b = a.copy()
        b[9*7] = 16.
        self.assertGreater(probe.metrics(a, b, mask)['joint_tv'], .06)
        mask[256+7] = 0
        self.assertEqual(probe.metrics(a, b, mask)['joint_tv'], 0.)
        b[161] = 10.
        self.assertGreater(probe.metrics(a, b, mask)['hold_tv'], .7)
        mask[273] = 0
        self.assertEqual(probe.metrics(a, b, mask)['hold_tv'], 0.)

    def test_rounded_attention(self):
        actor, _ = fixture()
        ref = actor.policy
        old = ref.w['ent_kv'].clone()
        rollout, trainer = probe.rounded_models(ref)
        self.assertIsNone(ref.set_dtype)
        self.assertTrue(torch.equal(ref.w['ent_kv'], old))
        self.assertFalse(torch.equal(old, trainer._q(old)))
        # A single entity makes the attention output exactly its V projection.
        h = trainer._q(torch.linspace(.1, 1., 32).reshape(1, 1, 32))
        args = h, torch.ones(1, 1, dtype=torch.bool), torch.zeros(1, 32)
        v = h[:, 0] @ trainer._q(old[32:]).t()
        torch.testing.assert_close(rollout.entity_attention(*args), v)
        torch.testing.assert_close(trainer.entity_attention(*args), trainer._q(v))
        self.assertFalse(torch.equal(v, trainer._q(v)))

    def test_recurrence_padding_and_injected_error(self):
        actor, histories = fixture()
        _, rows = probe.study(actor, histories)
        self.assertEqual(len(rows), 4)
        self.assertTrue(torch.equal(rows[0][0], rows[1][0]))
        self.assertTrue(all(torch.count_nonzero(r[2]) == 0 for r in rows[:2]))
        self.assertGreater(torch.count_nonzero(rows[2][2]), 0)
        stats = parity.preflight(gpu, actor, rows, probe.Capture, batch=3)['metrics']
        self.assertEqual(stats['fast_decoded']['elements'], 4*277)
        self.assertEqual(stats['fast_decoded']['above_tolerance'], 0)
        # Change only the fast Fourier expansion, not the reference or raw output.
        actor.fourier_t = actor.fourier_t + .2
        stats = parity.preflight(gpu, actor, rows, probe.Capture, batch=3)['metrics']
        self.assertEqual(stats['fast_raw']['above_tolerance'], 0)
        self.assertEqual(stats['button_hold']['above_tolerance'], 0)
        self.assertEqual(stats['decoder_only']['rows_above'], 4)
        # Adding a constant to all logits is invisible after softmax.
        self.assertLess(stats['aim_tv']['max'], 1e-6)


if __name__ == '__main__':
    unittest.main()
