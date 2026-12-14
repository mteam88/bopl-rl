import unittest
import numpy as np
from drill_exit import observe


class Exit(unittest.TestCase):
    def setUp(self):
        self.kit = [4,37,26]
        self.tape = np.zeros((4,24),int)
        self.tape[:,6:9] = self.kit
        self.tape[:,9:12] = 1
        self.tape[:,22] = 65535
        self.tape[0,14] = 1
        self.tape[1,1] = 10
        self.tape[2,22] = 0x3333

    def test_exit_blocked(self):
        out = observe(self.tape,[0,1,0,0],self.kit)
        for key in ('drill_first','early_request','early_while_active','inactive','blocked',
                    'blocked_previous_request'):
            self.assertEqual(out[key],1)
        self.assertEqual(out['blocked_requested'],0)

    def test_flags_and_end(self):
        self.assertEqual(observe(self.tape,[0,1,-1,0],self.kit)['unknown'],1)
        self.assertEqual(observe(self.tape,[0,1,1,1],self.kit)['no_more_samples'],1)
        self.tape[2,9] = 0
        self.tape[1,12] = 1
        out = observe(self.tape,[0,1,0,0],self.kit)
        self.assertEqual((out['timer_low'],out['bow_from_active_window']),(1,1))
        self.tape[0,12] = 1
        self.assertEqual(observe(self.tape,[0,1,1,0],self.kit),{'starts':1})

    def test_free_then_cast(self):
        self.tape[3,1] = 2
        self.tape[3,12] = 1
        out = observe(self.tape,[0,1,1,0],self.kit)
        self.assertEqual((out['available'],out['available_requested'],out['available_activated']),(1,1,1))


if __name__=='__main__':
    unittest.main()
