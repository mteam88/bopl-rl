import unittest
from itertools import permutations

import numpy as np

from kb16_follow import classify, paired, summary


KIT = (16, 28, 14)


def game(ticks=601, kit=KIT):
    tape = np.zeros(((ticks+3)//4, 24), np.int32)
    tape[:, 6:9] = kit
    tape[:, 22] = 65535
    return dict(tape=tape, ticks=ticks)


class Follow(unittest.TestCase):
    def test_boundaries(self):
        for lag in (0, 1, 3, 4, 15, 16, 30, 31, 118, 119):
            g = game()
            g['tape'][31+lag, 13] = 3
            got, j = classify(g, KIT, 31, False)
            for label, horizon in [('3', 3), ('15', 15), ('30', 30), ('600', 118)]:
                self.assertEqual(got['comp'+label], 0 < lag <= horizon)
            self.assertEqual(j, 31+lag if 0 < lag <= 118 else None)
            self.assertEqual(got['first_beam'], j is not None)
            self.assertEqual(got['first_live'], j is None)
            self.assertFalse(got['first_multi'])

    def test_termination(self):
        for ticks in (128, 129, 140, 141, 600, 601):
            got, j = classify(game(ticks), KIT, 31, True)
            self.assertIsNone(j)
            self.assertEqual(got['terminal3'], ticks <= 140)
            self.assertEqual(got['first_terminal'], ticks <= 600)
            self.assertEqual(got['first_live'], ticks > 600)
            self.assertTrue(got['first_comp_none'])

    def test_slot_mapping_and_readiness(self):
        for kit in permutations(KIT):
            g = game(kit=kit)
            x = g['tape']
            b, p, r = map(kit.index, (28, 14, 16))
            x[32, 12+r] = 1
            x[33, 12+b] = 1
            x[34, 9+p] = 1
            x[34, 1] = 2 << p
            x[34, 22] = 1 << (2 << p)
            got, j = classify(g, kit, 31, True)
            self.assertEqual(j, 33)
            for field in ('first_roll', 'first_comp_beam', 'beam_unready_act',
                          'beam_active', 'platform_press_no_act', 'jump_on'):
                self.assertTrue(got[field])
            self.assertFalse(got['platform_full'])
            self.assertFalse(got['beam_never_ready'])
            x[34, 1] = 0
            self.assertTrue(classify(g, kit, 31, True)[0]['platform_ready_no_press'])

    def test_multi_and_unknown(self):
        g = game()
        x = g['tape']
        x[32, 12:15] = 1
        got, _ = classify(g, KIT, 31, False)
        self.assertTrue(got['first_multi'] and got['first_comp_both'])
        x[32, 6] = -1
        x[32, 10] = 1
        x[32, 1] = 4
        x[35, 14] = 1
        got, j = classify(g, KIT, 31, False)
        self.assertTrue(got['pilot3'] and got['first_unknown'] and got['first_comp_platform'])
        self.assertTrue(got['beam_never_ready'])
        self.assertFalse(got['roll600'] or got['comp3'])
        self.assertEqual(j, 35)

    def test_shared_and_assigned(self):
        for ticks, label in [(132, 'shared'), (131, 'straddle'), (128, 'later')]:
            base, early = game(ticks), game()
            early['tape'][32, 14] = 1
            obs = paired(dict(root=31, base=base, early=early, kit=KIT))
            self.assertEqual(obs['only_'+label], (False, True))
            data = {k: np.zeros((124, 2, 2), int) for k in obs}
            for k, row in obs.items():
                data[k][:62, 0] = row
                data[k][62:, 0] = row[::-1]
            got = summary(data)
            self.assertEqual((got['assigned'], got['gains'], got['losses']), (248, 62, 62))
            self.assertEqual(got['counts']['comp600'][:3], [62, 62, 0])
            self.assertAlmostEqual(got['counts']['comp600'][3], 98/np.sqrt(123))


if __name__ == '__main__':
    unittest.main()
