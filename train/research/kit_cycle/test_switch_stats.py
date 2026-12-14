"""CPU-only synthetic histories, including latches and mandatory releases."""
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import switch_stats as s


class SwitchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'stats.npz'
        self.lengths = [6] + [1] * 63 + [2] + [1] * 183
        self.latched = [1] + [0] * 247
        active = torch.arange(6)[:, None] < torch.tensor(self.lengths)
        obs = torch.zeros(6, 248, 4836)
        mask = torch.ones(6, 248, 277, dtype=torch.bool)
        # 0 -> 2 (latched) -> 2 (Bow release forced) -> 1 -> 4 -> 0.
        obs[1:3, 0, 170] = 1
        obs[1, 0, 173] = 1 / 16
        obs[3, 0, 169] = 1
        obs[4, 0, 171] = 1
        mask[1, 0, 256:272] = torch.arange(16) == 2
        mask[2, 0, 256:272] = torch.arange(16) & 2 == 0
        self.sampled = torch.zeros(6, 248, dtype=torch.long)
        self.sampled[:, 0] = torch.tensor([2, 2, 1, 4, 0, 0])
        self.buttons = [[1, 2, 1, 0]] + [[0] * 4] * 247
        self.data = obs, mask, active
        self.z = torch.zeros(6, 248, 165)
        self.z[~active] = float('nan')
        obs[~active] = float('nan')

    def capture(self):
        return s.capture(self.data, self.z, self.z, self.z, self.path, self.sampled)

    def test_partition_and_clocks(self):
        state = torch.get_rng_state()
        result = self.capture()
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        self.assertEqual(result, s.read(self.path, self.lengths, self.latched, self.buttons))
        self.assertEqual(list(result), ['roll', 'bow', 'rehearsal'])
        roll = result['roll']
        self.assertEqual({k: v for k, v in roll.items() if type(v) is int},
                         dict(decisions=69, first=64, latched=1, forced_change=1,
                              voluntary=3, from_idle=2, from_held=1))
        self.assertEqual(roll['student_counts'],dict(repeat=1, jump_only=0, start=1, release=1, change=0))
        for dist in roll['distributions'].values():
            self.assertEqual(dist, dict(repeat=3/16, jump_only=3/16, start=28/16,
                                        release=2/16, change=12/16))
        self.assertEqual(result['bow']['voluntary'], 1)
        empty = result['rehearsal']
        self.assertEqual(empty['mean_tv_to_teacher']['student'], dict(all=0., voluntary=None))
        self.assertEqual(sum(empty['distributions']['teacher'].values()), 0)
        with self.assertRaises(FileExistsError):
            self.capture()

    def test_mask_and_total_variation(self):
        blend, student = self.z.clone(), self.z.clone()
        blend[1:3, 0, 147] = 1e5  # Forbidden under both masks.
        student[2, 0, 144] = 1e5  # One of eight forced release options.
        student[4, 0, 148] = 1e5  # Repeat a held bit at a free decision.
        result = s.capture(self.data, self.z, blend, student.requires_grad_(), self.path, self.sampled)['roll']
        self.assertEqual(result['mean_tv_to_teacher']['blend'], dict(all=0., voluntary=0.))
        tv = result['mean_tv_to_teacher']['student']
        self.assertAlmostEqual(tv['all'], (7/8 + 15/16) / 69)
        self.assertAlmostEqual(tv['voluntary'], 15/16 / 3)
        self.assertEqual(result['distributions']['student']['repeat'], 1 + 2/16)
        self.assertEqual(result['distributions']['student']['release'], 0.)

    def test_small_switch_probability(self):
        self.z[1, 64, 144] = 60.
        dist = self.capture()['bow']['distributions']['teacher']
        self.assertAlmostEqual(dist['start'] / math.exp(-60.), 14.)
        self.assertAlmostEqual(dist['jump_only'] / math.exp(-60.), 1.)

    def test_corrupt_tensors(self):
        obs, mask, active = self.data
        for x, index, bad in [(obs, (1, 0, 173), .1), (obs, (3, 0, 169), .5),
                              (active, (2, 0), False), (mask, (2, 0, 266), True),
                              (self.z, (5, 0, 144), float('nan'))]:
            old = x[index].item()
            x[index] = bad
            with self.assertRaises(ValueError):
                self.capture()
            self.assertFalse(self.path.exists())
            x[index] = old

    def test_corrupt_archive(self):
        self.capture()
        with np.load(self.path, allow_pickle=False) as archive:
            original = dict(archive)
        def check(reason, **edits):
            np.savez(self.path, **dict(original, **edits))
            with self.assertRaisesRegex(ValueError, reason):
                s.read(self.path, self.lengths, self.latched, self.buttons)
        check('archive fields', extra=np.zeros(1))
        check('history', previous=original['previous'].astype(int))
        check('mask', legal=original['legal'][:, :-1])
        check('logits', logits=original['logits'][:, :2])
        for field, index, bad, reason in [
                ('previous', 6, 1, 'opening'), ('previous', 3, 2, 'illegal action'),
                ('hold_left', 1, 2, 'hold transition'), ('legal', (1, 3), True, 'button mask'),
                ('logits', (0, 0, 1), float('inf'), 'logits')]:
            data = original[field].copy()
            data[index] = bad
            check(reason, **{field: data})

    def test_wrong_game_clocks(self):
        self.capture()
        with self.assertRaisesRegex(ValueError, 'applied button totals'):
            s.read(self.path, self.lengths, self.latched, self.buttons[::-1])
        with self.assertRaisesRegex(ValueError, 'game lengths'):
            s.read(self.path, self.lengths[::-1], self.latched, self.buttons)
        with self.assertRaisesRegex(ValueError, 'latched counts'):
            s.read(self.path, self.lengths, self.latched[::-1], self.buttons)
        with self.assertRaisesRegex(ValueError, 'raw counts'):
            s.read(self.path, self.lengths, [True] + self.latched[1:], self.buttons)


if __name__ == '__main__':
    unittest.main()
