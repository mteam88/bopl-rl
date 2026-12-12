"""Check actual applied inputs, not only the policy's sampled logits."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

import layout


class ActionControls(unittest.TestCase):
    @unittest.skipUnless(os.getenv('BOPL_RL_GAME'), 'set BOPL_RL_GAME and make research')
    def test_direct_and_legacy_in_one_game(self):
        from environment import Environment, configure
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ):
            configure(d, Path(os.environ['BOPL_RL_GAME']))
            with Environment(delay=0, map_id=0) as env:
                self.assertEqual(env.loadouts, [[2, 4, 14]] * 2)  # Bow in slot two
                with self.assertRaises(ValueError):
                    env.set_actflags(0, 8)
                env.set_actflags(0, layout.action_flags(dict(single_slot_only=1, renewable_hold=1)))
                env.set_actflags(1, 0)
                previous = env.obs[:, layout.OBS_PREVIOUS_OFFSET:layout.OBS_PREVIOUS_OFFSET + 12]

                def check_direct():
                    mask = env.mask[0]
                    self.assertFalse(layout.is_latched(mask))
                    self.assertTrue(mask[:layout.ACT_AIM].all())
                    self.assertEqual(np.flatnonzero(mask[layout.ACT_AIM:]).tolist(), [0, 1, 2, 3, 4, 5, 8, 9, 16])
                    self.assertEqual(previous[0, 7], 0)

                check_direct()
                env.step([[1, 4, 0], [1, 4, 0]])
                check_direct()
                self.assertFalse(env.mask[1, layout.ACT_AIM + 4])  # forced release only on legacy
                self.assertFalse(layout.is_latched(env.mask[1]))
                with self.assertRaises(ValueError):
                    env.set_actflags(0, 0)
                env.step([[2, 5, 0], [2, 0, 0]])  # keep Bow and add jump
                check_direct()
                self.assertEqual(previous[0, 8:12].tolist(), [1/16, 0, 2/16, 0])
                env.step([[3, 2, 4], [3, 2, 4]])  # even a raw max duration must not force a latch
                check_direct()
                self.assertEqual(previous[0, 3:7].tolist(), [0, 1, 0, 0])
                self.assertTrue(layout.is_latched(env.mask[1]))
                env.step([[1, 0, 0], [1, 0, 0]])
                self.assertFalse(previous[0, 3:12].any())
                self.assertEqual(previous[1, 7], 14/16)
                env.reset(73)
                check_direct()
                self.assertFalse(layout.is_latched(env.mask[1]))
                self.assertFalse(previous[:, 3:12].any())
