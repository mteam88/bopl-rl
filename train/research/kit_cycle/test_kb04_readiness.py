import unittest

import numpy as np

from kb04_readiness import classify


class Readiness(unittest.TestCase):
    def setUp(self):
        self.kit = (26,37,4)
        self.tape = np.zeros((76,24),int)
        self.tape[:,6:9] = self.kit
        self.tape[:,22] = 65535
        self.tape[1,9:12] = 1
        self.tape[1,1] = 10
        self.tape[1,14] = 1

    def test_later_and_previous(self):
        self.tape[0,1] = 10
        self.tape[1,22] = 1<<10
        row,hist = classify(self.tape,self.kit)
        self.assertEqual(row,dict(bow=1,bow_later=1,bow_also_pressed_previously=1,bow_locked=1,
                                  bow_pair_previously_pressed=1))
        self.assertEqual(hist,dict(bow='4',drill='4'))

    def test_both_timers(self):
        self.tape[1,11] = 0
        self.assertEqual(classify(self.tape,self.kit)[0],dict(bow=1,bow_own_timer_low=1,bow_not_ready=1))
        self.tape[1,9] = 0
        self.assertEqual(classify(self.tape,self.kit)[0],dict(bow=1,bow_other_timer_low=1,
                         bow_other_pressed_timer_low=1,bow_not_ready=1))

    def test_unknown_tie_and_cutoff(self):
        self.tape[1,6] = -1
        self.assertEqual(classify(self.tape,self.kit),({'unknown':1},{'bow':'unseen','drill':'unseen'}))
        self.tape[1,12] = 1
        self.assertEqual(classify(self.tape,self.kit)[0],{'simultaneous':1})
        self.tape[75] = self.tape[1]
        self.tape[1,12:15] = 0
        self.assertEqual(classify(self.tape,self.kit)[0],{'none':1})


if __name__=='__main__':
    unittest.main()
