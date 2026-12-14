import unittest
import numpy as np

import probe_starts as p


class TestStarts(unittest.TestCase):
    def test_boundaries(self):
        previous = np.array([0,2,0,1,2,0,1,0])
        legal = np.ones((8,16),bool)
        legal[[1,4],2] = False
        idle,after,time = p.masks(np.array([5,3]),previous,legal,np.array([0]*7+[1]))
        self.assertEqual(time.tolist(),[0,1,2,3,4,0,1,2])
        self.assertEqual(np.flatnonzero(idle).tolist(),[2,3,6])
        self.assertEqual(np.flatnonzero(after).tolist(),[2])

    def test_chords_ignore_jump_and_follow_order(self):
        sample = np.arange(16)
        probs = np.full((16,3,16),1/16)
        kits = np.array([[4,37,26]]*8+[[26,37,4]]*8)
        out = p.by_request(probs,sample,kits)
        for key,n in [('4',2),('37',2),('26',2),('double',6),('triple',2)]:
            np.testing.assert_allclose(out[key][:,:3],n/16)
        self.assertEqual(np.flatnonzero(out['4'][:,-1]).tolist(),[2,3,8,9])
        self.assertEqual(np.flatnonzero(out['triple'][:,-1]).tolist(),[14,15])
        np.testing.assert_array_equal(sum(out.values())[:,-1],sample>=2)


if __name__=='__main__':
    unittest.main()
