"""Invented histories, interventions and map clusters for the closed KB14 queries."""
from types import SimpleNamespace
import unittest

import numpy as np

import kb14_buttons as b


def tapes(kit):
    base = np.zeros((33, 248, 24), np.int32)
    slot = kit.index(16)
    base[:, :, 22:] = 65535
    base[31, :, 6:9] = kit
    base[31, :5, 9+slot] = 1
    base[31, :4, 1] = [1 | (2 << slot) | sum((2 << s) for i, s in enumerate(b.other_slots(slot))
                                             if c & (1 << i)) for c in range(4)]
    base[31, :4, 12+slot] = 1
    base[32, :2, 1] = 2 << slot
    base[16:31, :4, 1] = 1
    early = base.copy()
    early[31, 4, 1] |= 2 << slot
    early[31, 4, 12+slot] = 1
    return base, early


class Buttons(unittest.TestCase):
    def test_cohorts(self):
        for kit in b.study.metrics.ORDERS:
            base, early = tapes(kit)
            a, e = b.populations(base, early, kit)
            np.testing.assert_array_equal(np.flatnonzero(a), range(4))
            np.testing.assert_array_equal(np.flatnonzero(e), [4])
            early[31, 4, 1] ^= 1
            with self.assertRaisesRegex(ValueError, 'archived edit'):
                b.populations(base, early, kit)

    def test_previous(self):
        for kit in b.study.metrics.ORDERS:
            base, early = tapes(kit)
            mask = b.populations(base, early, kit)[0]
            slot = kit.index(16)
            obs = np.zeros((248, b.PREV+12), np.float32)
            obs[:, b.PREV] = 1
            bits = base[31, :4, 1, None] >> np.arange(4) & 1
            obs[:4, b.PREV+3:b.PREV+7] = bits
            obs[:4, b.PREV+8:] = bits/[1, 16, 16, 16]
            b.verify_history(obs, base, mask)
            for j in range(4):
                x = b.modified(obs, mask, slot, j)
                np.testing.assert_array_equal(x[:4], np.repeat(obs[j:j+1], 4, 0))
                np.testing.assert_array_equal(x[4:], obs[4:])
            obs[0, b.PREV+8] = 0
            with self.assertRaises(AssertionError):
                b.verify_history(obs, base, mask)

    def test_query(self):
        kit = (14, 16, 28)
        base, early = tapes(kit)
        mask = b.populations(base, early, kit)[0]
        obs = np.zeros((248, b.PREV+12), np.float32)
        obs[:, b.PREV] = 1
        bits = base[31, :4, 1, None] >> np.arange(4) & 1
        obs[:4, b.PREV+3:b.PREV+7] = bits
        obs[:4, b.PREV+8:] = bits/[1, 16, 16, 16]
        torch = b.torch

        def step(x, carry):
            updated = carry + (x[:, b.PREV+4]+2*x[:, b.PREV+6])[None, :, None]
            raw = torch.zeros((248, 160))
            raw[:, 148] = updated[0, :, 0]
            return raw, updated

        policy = SimpleNamespace(aim_fourier=4, aim_ar=1, step_raw=step)
        carry = torch.zeros((1, 248, 1))
        raw, updated = step(torch.from_numpy(obs), carry)
        frame = (obs, torch.ones((248, 277)), carry, raw)
        probe = SimpleNamespace(frames={32: frame}, updated=updated, actor=SimpleNamespace(policy=policy))
        p = b.query(probe, base, mask, 1)
        self.assertTrue((np.diff(p[:4], axis=1) > 0).all() and not p[4:].any())
        updated[0, 2, 0] += 1
        with self.assertRaisesRegex(ValueError, 'observed query drift'):
            b.query(probe, base, mask, 1)

    def test_physical_columns_and_paired_widths(self):
        for kit in b.study.metrics.ORDERS:
            base, early = tapes(kit)
            mask = b.populations(base, early, kit)[0]
            x = np.zeros((248, 4))
            x[:4] = [.1, .2, .4, .8] if kit.index(28) < kit.index(14) else [.1, .4, .2, .8]
            result = b.summarize([b.batch(base, kit, np.arange(248)//2, mask, x)])
            self.assertEqual((result['maps'], result['n'], result['draws']), (2, 4, 2))
            for key, avg in [('beam', 10), ('platform', 30), ('both_minus_neither', 70), ('interaction', 30)]:
                np.testing.assert_allclose(result['pp'][key], [avg, 0], atol=1e-12)
            np.testing.assert_allclose(result['pp']['drawn'], [50, 98*np.sqrt(62/123)])
            self.assertAlmostEqual(result['pp']['observed'][0], 37.5)


if __name__ == '__main__':
    unittest.main()
