"""Synthetic input and arithmetic checks. No simulator or checkpoints."""
import itertools
import unittest

import numpy as np

import cues as c


class Inputs(unittest.TestCase):
    def test_previous_button_runs_only(self):
        x = np.ones(c.L.V4_OBS_TOTAL)
        for bit in range(4):
            y = c.clear(x,1<<bit)
            self.assertEqual(np.where(x!=y)[0].tolist(),[166+3+bit,166+8+bit])
        self.assertEqual(c.BEAM.tolist(),[171,176])
        self.assertTrue(x.all())

    def test_nearby_rows(self):
        x = np.zeros(c.L.V4_OBS_TOTAL)
        rows = x[c.L.V4_ENTITY_OFFSET:c.L.V4_SLIME_OFFSET].reshape(48,48)
        rows[:4,[0,2,8,18,21,33]] = [1,1,1,1,10/32,7/64]
        rows[1,33] += .001
        rows[2,47] = 12
        rows[3,8] = 0
        y = c.without_box(x)
        expected = x.copy()
        expected[c.L.V4_ENTITY_OFFSET:c.L.V4_ENTITY_OFFSET+48] = 0
        np.testing.assert_array_equal(y,expected)
        self.assertEqual(rows[0,0],1)

    def test_masked_head(self):
        class Fake:
            def step(self,x,state):
                z = np.zeros(166)
                z[144+15] = np.log(3)
                z[144+2] = 100
                return (z,)
        mask = np.isin(np.arange(16),[0,15])
        self.assertAlmostEqual(c.off(Fake(),None,None,mask),.25)

    def test_exact_subset_averages(self):
        rng = np.random.default_rng(100)
        for _ in range(10):
            table = rng.random(16)
            expected = np.zeros(4)
            for order in itertools.permutations(range(4)):
                s = 0
                for i in order:
                    t = s|(1<<i)
                    expected[i] += (table[t]-table[s])/24
                    s = t
            np.testing.assert_allclose(c.attribute(table),expected,atol=1e-12,rtol=0)

    def test_map_dependence(self):
        single = c.interval([1,0,-1],[0,3,9])
        doubled = c.interval([1,1,0,0,-1,-1],[0,0,3,3,9,9])
        np.testing.assert_allclose(single,doubled)
        np.testing.assert_allclose(single,[0,196/np.sqrt(3)])


if __name__=='__main__':
    unittest.main()
