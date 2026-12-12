import unittest
import numpy as np
import report


class LagCheck(unittest.TestCase):
    def test_lags(self):
        t = np.array([(0,), (1,), (3,), (6,), (10,)], dtype=[('n','i4')])
        obs = np.arange(len(t)*4836,dtype=np.float32).reshape(len(t),-1)
        index = np.array([1,2,3,4])
        lag = np.zeros((4,3,271),np.float32)
        for j,r in enumerate(index):
            for k,d in enumerate((1,3,6)):
                n = t['n'][r]-d
                lag[j,k,0] = n>=0
                if n in t['n']:
                    lag[j,k,1:] = obs[list(t['n']).index(n),report.f.COLS]
        self.assertEqual(report.check_lags(t,obs,index,lag),4)
        for offset in [(2,2,5),(0,1,0),(0,1,1),(3,2,0)]:
            bad = lag.copy()
            bad[offset] += 1
            with self.assertRaises(AssertionError):
                report.check_lags(t,obs,index,bad)
        self.assertEqual(report.check_lags(t[:0],obs[:0],index[:0],lag[:0]),0)
