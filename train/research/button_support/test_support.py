import unittest
from train.research.button_support.support import BITS, inspect_slots, np, support


class SupportTest(unittest.TestCase):
    def test_ready_and_legal(self):
        mask = np.ones(16, bool)
        slots = np.zeros((3,18))
        self.assertEqual(inspect_slots(slots, 15, mask), ())
        slots[:, :2] = 1
        slots[:, 3] = (0,.5,1)
        slots[:, 17] = (3,4,6)
        slots[:, 6:8] = [(1,1), (1,0), (1,1)]  # exact equality not ready
        mask[3] = False
        self.assertEqual(inspect_slots(slots, 9, mask), (8,))
        self.assertEqual(inspect_slots(slots, 8, mask), (2,8))
        with self.assertRaises(AssertionError):
            inspect_slots(slots, 3, mask)

    def test_uniform_and_priority(self):
        d = support(np.zeros((1,16)), np.ones(16,bool), 1, BITS)
        self.assertAlmostEqual(d['raw_event'][0], 7/16)
        self.assertAlmostEqual(d['cond_chord'][0], 4/7)
        self.assertAlmostEqual(d['cond_ready_singles'][0], 3/7)
        for slot, weight in enumerate((4,2,1),1):
            self.assertAlmostEqual(d[f'first_{slot}'][0], weight/7)
            self.assertAlmostEqual(d[f'slot_{slot}'][0], 1/7)

    def test_partial_ready_and_conditional_tail(self):
        logits = np.zeros((1,16))
        logits[:,::2] = 100  # other jump
        logits[:,1] = 80     # same jump, no request
        d = support(logits, np.ones(16,bool), 1, (4,8))
        self.assertLess(d['raw_event'][0], 1e-30)
        self.assertNotIn('slot_1', d)
        self.assertAlmostEqual(d['cond_no_ready'][0], 1/7)
        self.assertAlmostEqual(d['cond_multi_ready'][0], 2/7)
        self.assertAlmostEqual(d['cond_later_first'][0], 2/7)  # 8 alone or 8 + unready 2
        mask = np.ones(16,bool)
        mask[15] = False
        self.assertAlmostEqual(support(logits, mask, 1, (4,8))['cond_multi_ready'][0], 1/6)
