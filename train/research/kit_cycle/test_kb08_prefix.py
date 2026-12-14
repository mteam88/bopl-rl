import unittest

import numpy as np

from kb08_prefix import analyze, divergence
from test_check_kb08 import panel


class Prefix(unittest.TestCase):
    def test_panel(self):
        for data in analyze(reversed(list(panel()))).values():
            self.assertEqual(data['dash_requests_first_last'],[992,992])
            self.assertEqual(data['dash_request_delta_pp'],[0,0])
            self.assertEqual(data['overall']['dash'],[100,0])
            row = data['partitions']['earliest_ready']
            self.assertEqual(row['pairs'],992)
            self.assertAlmostEqual(row['early_pp'][0],50)
            self.assertAlmostEqual(row['early_pp'][1],1.96*50/123**.5)

    def test_prefix(self):
        x,y = [dict(kit=k,tape=np.zeros((3,24),np.int32),ticks=12)
               for k in ([2,9,20],[9,20,2])]
        for g in (x,y):
            g['tape'][:,6:9] = g['kit']
        x['tape'][2,12] = y['tape'][2,14] = 1
        x['tape'][2,1],y['tape'][2,1] = 2,8
        self.assertEqual(divergence(x,y),('matching_activation',False))
        y['tape'][2,1] = 2
        self.assertEqual(divergence(x,y),('pilot_abilities',True))
        y['tape'][2,3] = 42
        self.assertEqual(divergence(x,y),('both_abilities',True))
        y['tape'][1,3] = 1
        self.assertEqual(divergence(x,y),('rival',False))
        y['tape'][1,9] = 1
        self.assertEqual(divergence(x,y),('timer',False))
        x['tape'][0,6] = -1
        self.assertEqual(divergence(x,y),('unknown',False))


if __name__=='__main__':
    unittest.main()
