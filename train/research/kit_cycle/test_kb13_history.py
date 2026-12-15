"""Synthetic checks for fixed-history Roll probes and map-clustered estimates."""
from math import sqrt
import unittest

import numpy as np

import kb13_history as s
import kb13_history_score as score


def fixture(enemy, positions):
    obs = np.zeros((len(enemy), s.L.V4_OBS_TOTAL), np.float32)
    rows = obs[:, s.L.V4_SLOT_OFFSET:s.L.V4_ENTITY_OFFSET].reshape(len(obs), 24, 18)
    for i, p in enumerate(positions):
        rows[:, p, [0, 15]] = 1
        rows[:, p, 3] = i/2
        rows[:, p, 17] = enemy[:, i]
    return obs, rows


class History(unittest.TestCase):
    def test_positions_and_fields(self):
        ea = np.tile([5, 5, 4], (5, 1))
        eb = np.tile([3, 2, 10], (5, 1))
        a, ra = fixture(ea, [3, 8, 4])
        b, rb = fixture(eb, [0, 5, 2])
        ra[:, :, 11:13] = 0.42
        rb[:, :, 4:14] = 0.87
        ra[1, 8, 3] = 0
        ra[2, 9] = ra[2, 3]
        ra[3, 4, 17] = 2
        ra[4, 3, 1] = 1
        ia, va = s.slot_indices(a, ea)
        ib, vb = s.slot_indices(b, eb)
        np.testing.assert_array_equal(va, [1, 0, 0, 0, 0])
        self.assertTrue(vb.all())
        x = s.substitute(a, b, ia, ib, va & vb, s.FIELDS)
        expected = a.copy()
        for i, j in zip((3, 8, 4), (0, 5, 2)):
            for f in (4, 5, 6, 7, 8, 9, 10, 13, 17):
                expected[0, s.L.V4_SLOT_OFFSET+18*i+f] = rb[0, j, f]
        np.testing.assert_array_equal(x, expected)
        restored = s.substitute(x, a, ia, ia, va, s.FIELDS)
        np.testing.assert_array_equal(restored, a)

    def test_prior_only(self):
        x = np.zeros((2, 60, 9, 24), np.int32)
        kit = (14, 28, 16)
        x[:, :, :, 6:9] = kit
        x[:, :, :, 22] = 65535
        x[:, 31:, :, 11] = 1
        x[1, 31, 0] = -1
        x[1, 30, 1, 1] = 2
        x[0, 31, 2, 22] = 1
        x[0, 31, 3, 6] = 4
        valid = np.arange(9) != 4
        x[1, 31, 5, 11] = 0
        x[0, 30, 6, 19] = 1
        x[1, 31, 7, 1] = 8
        x[0, 31, 7, 17] = 1
        x[1, 32, 8, 1] = 4
        x[0, 30, 8, 1] = 1
        flags = s.stages(x, 31, kit, valid)
        self.assertEqual(flags.sum(0).tolist(), [8, 7, 6, 5, 4, 3, 3, 2])
        self.assertEqual(np.flatnonzero(flags[:, -1]).tolist(), [7, 8])
        self.assertFalse(s.stages(x, 30, kit, valid)[:, 5].any())

    def test_factorial(self):
        x = np.zeros((3, 10))
        x[0, 7] = 1
        x[1, [1, 3, 5, 7]] = 1
        x[2, [2, 3, 6, 7]] = .5
        x[2, [1, 3, 5, 7]] += .2
        x[2, [4, 5, 6, 7]] += .1
        x[2, 8:10] = .3, .7
        y = score.effects(x)
        for key, values in dict(share_abilities=[1/3, 1, .2], share_other=[1/3, 0, .5],
                                share_memory=[1/3, 0, .1], fixed=[.5, 1, .2],
                                fixed_random=[0, 1, .2], fixed_counter=[1, 1, .2]).items():
            np.testing.assert_allclose(y[key], values, atol=1e-14)
        self.assertAlmostEqual(y['id_only'][2], .2)

    def test_variable_counts(self):
        m = np.repeat(np.arange(124), 2)
        masks = np.zeros((248, 8), bool)
        masks[:3] = True
        values = np.zeros((248, 10, 2))
        values[:2, 1] = 1
        values[2, 6] = 1
        info = score.summarize(m, masks, values, np.ones((248, 2), bool))['ready']
        self.assertEqual(info['maps'], 2)
        self.assertEqual(info['roll_draws'], [3, 3])
        expected = 1.96*sqrt(124/123*2*(200/3)**2)/3
        np.testing.assert_allclose(info['roll']['fixed'], [50/3, expected])
        self.assertAlmostEqual(info['roll']['fixed_abs'][0], 50)
        self.assertAlmostEqual(info['roll']['fixed_per_start'][0], 50/248)
        masks[4, 5] = True
        with self.assertRaises(ValueError):
            score.summarize(m, masks, values, np.ones((248, 2), bool))

    def test_factor_axes_and_sample_order(self):
        # Each factor contributes its own bit to the logit of requesting Roll.
        torch = s.torch

        class Policy:
            aim_ar, aim_fourier = 1, 4
            off = s.L.decoder_buttons_offset(4, 1)

            def step_raw(self, obs, carry):
                raw = torch.full((248, self.off+16), -torch.inf)
                raw[:, self.off] = 0
                slot_bit = (obs[:, s.L.V4_SLOT_OFFSET+17] == 3).float()
                raw[:, self.off+4] = slot_bit + 2*obs[:, 0] + 4*carry[0, :, 0]
                return raw, carry

        class Actor:
            policy = Policy()

        kit = (14, 16, 28)
        def history(side):
            tape = np.zeros((60, 248, 24), np.int32)
            tape[:, :, 6:9] = kit
            tape[:, :, 22] = 65535
            tape[45, 12+side, 1] = 4
            enemy = np.tile([3, 2, 10] if side else [7, 8, 9], (248, 1))
            frames = {}
            for t in s.TIMES:
                obs, _ = fixture(enemy, (0, 1, 2))
                obs[:, 0] = side if t else 0
                carry = torch.full((1, 248, 1), float(obs[0, 0]))
                raw, _ = Actor.policy.step_raw(torch.from_numpy(obs), carry)
                frames[t] = obs, torch.ones(248, 277), carry, raw
            return tape, frames, np.repeat(np.arange(124), 2), enemy

        out = s.compare(Actor(), history(0), history(1), kit)
        expected = torch.sigmoid(torch.tensor([*range(8), 1, 6], dtype=torch.float32))
        np.testing.assert_allclose(out['probabilities'][2, 0, :, 0], expected.numpy(), atol=1e-7)
        self.assertEqual(np.argwhere(out['sampled']).tolist(), [[3, 12, 0], [3, 13, 1]])
        self.assertFalse(out['stages'][4, 12:14, 4].any())

    def test_button_mapping(self):
        class Policy:
            aim_fourier = 4
            aim_ar = 1
        off = s.L.decoder_buttons_offset(4, 1)
        raw = s.torch.zeros(3, off+16)
        legal = s.torch.ones(3, 277)
        raw[0, off+11] = raw[1, off] = 100
        keep = np.array([True, True, False])
        for slot in range(3):
            values = s.probabilities(Policy, raw, legal, slot, keep)
            np.testing.assert_allclose(values, [[int(slot != 1), 1], [0, 0]], atol=1e-12)
        legal[0, 260] = 0
        with self.assertRaises(ValueError):
            s.probabilities(Policy, raw, legal, 0, keep)


if __name__ == '__main__':
    unittest.main()
