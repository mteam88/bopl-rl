"""Synthetic attribution and isolated zero-step fixture, no KB13 archives."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import kb13_cues as c
from kb13_cues import k, q, torch


class Cues(unittest.TestCase):
    def test_slot_placement(self):
        def fixture(kit, order):
            x = np.zeros((2, c.L.V4_OBS_TOTAL), np.float32)
            slots = x[:, c.L.V4_SLOT_OFFSET:c.L.V4_ENTITY_OFFSET].reshape(2, 24, 18)
            slots[:, :6, 0] = 1
            slots[:, :3, 1] = 1
            slots[:, 3:6, 15] = 1
            slots[:, 3:6, 3] = np.array(order)/2
            slots[:, 3:6, 17] = kit[:, order]
            return x
        a = np.array([[8, 11, 3], [2, 2, 4]])
        b = np.array([[3, 2, 10]]*2)
        left, right = fixture(a, [2, 0, 1]), fixture(b, [1, 0, 2])
        x, y = c.exchange(left, right, a, b)
        np.testing.assert_array_equal(x, fixture(b, [2, 0, 1]))
        np.testing.assert_array_equal(y, fixture(a, [1, 0, 2]))
        with self.assertRaisesRegex(ValueError, 'IDs'):
            c.exchange(left, right, b, a)

    def test_interaction(self):
        # Neither component alone changes the distribution. Jointly they move all mass.
        a, b = np.eye(16)[[0]], np.eye(16)[[7]]
        row = c.measures((28, 16, 14), a, a, a, b)
        self.assertEqual(row['tv'][0], 1.)
        self.assertEqual(row['slots_tv'][0], .5)
        self.assertEqual(row['slots_tv_random'][0], 0.)
        self.assertEqual(row['slots_tv_counter'][0], 1.)
        for field in ('jump', 'multi', 'any_ability', 'roll', 'beam'):
            self.assertEqual(row[field][0], 1.)
            self.assertEqual(row['slots_'+field][0], .5)
            self.assertEqual(row['rest_'+field][0], .5)
        self.assertEqual(row['platform'][0], 0.)

    def test_map_pairs(self):
        data = {}
        for pilot in q.PILOTS:
            for rival in q.RIVALS:
                for order in range(6):
                    x = np.tile([0, 2], 62) if pilot == 'mixed' else np.ones(124)
                    data[pilot, rival, order] = dict.fromkeys(c.DIFFS, x)
        groups = c.summarize(data)
        for key, count in [('all', 2976), ('r2', 1488), ('dc', 1488)]:
            row = groups[key]
            self.assertEqual(row['pairs'], count)
            self.assertEqual(row['pilots']['mixed']['counts']['angle'], count//2)
            mean, width = row['mixed_minus_pp']['blend']['angle']
            self.assertEqual(mean, 0.)
            self.assertAlmostEqual(width, 1.96*50/123**.5)

    @torch.inference_mode()
    def test_excluded_reset(self):
        # Recreate the excluded reset only. Neither side ever steps.
        plan = q.spec()
        pilot = k.actors(plan['paths'])['blend']['actor']
        seed = q.BASE+600000
        kw = dict(q.h.settings('random', seed), pairs=124, n_slots=248, n_threads=1,
                  swap_kits=False, a_kits=[q.r.FILM[0]]*124)
        inputs, packets = [], []
        with TemporaryDirectory() as tmp:
            lib = k.library(Path(tmp))
            for enemy in ([2, 2, 20], q.r.COUNTER[0]):
                side = dict(kw, b_kits=[enemy]*124)
                inputs.append(c.reset(lib, side, 'r2'))
                x, mask, _, ids = inputs[-1]
                np.testing.assert_array_equal(ids, [enemy]*248)
                packet, _ = pilot.act(torch.from_numpy(x), torch.from_numpy(mask), pilot.init_state(248),
                                      gen=torch.Generator().manual_seed(seed*13+1))
                packets.append(packet.numpy().astype(np.int32))
            result = c.evaluate(pilot, *inputs, tuple(q.r.FILM[0]), seed, packets)
            self.assertEqual(result['tv'].shape, (124,))
            packets[0][0, 0] ^= 1
            with self.assertRaisesRegex(ValueError, 'packet'):
                c.evaluate(pilot, *inputs, tuple(q.r.FILM[0]), seed, packets)


if __name__ == '__main__':
    unittest.main()
