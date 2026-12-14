import unittest

import numpy as np

from kb07_geometry import analyze, rates


class Standardization(unittest.TestCase):
    def test_overlap(self):
        grid = np.array([[[100,10],[10,1]],[[10,3],[100,30]],[[7,1],[0,0]]])
        result = rates(grid)
        self.assertEqual(result['common_starts'],[110,110])
        self.assertEqual(result['common_hits'],[13,31])
        self.assertAlmostEqual(result['standardized_gap'],0)
        self.assertLess(result['raw_gap'],0)
        self.assertEqual(result['standardized'],[20,20])

    def test_deciles(self):
        data = analyze((m,h,1-h,d,s,2.) for d in range(1,11)
                       for m in range(2) for s in (-1,1) for h in (0,1))
        self.assertEqual(data['per_100']['common_cells'],20)
        self.assertEqual(data['leave_one_map_out_range'],[100,100])
        self.assertEqual(data['groups']['earlier_drill']['closing'],20)
        self.assertEqual(data['groups']['other_history']['quartiles']['distance'],[3,5.5,8])


if __name__=='__main__':
    unittest.main()
