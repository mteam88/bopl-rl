"""Synthetic only; no trial reads."""
import unittest
import numpy as np
import read as d
from dc_panel.test_panel import row, end, advantages


class Test(unittest.TestCase):
    def test_parts(self):
        for ticks, i in [(600,1), (601,2), (6959,2), (6960,3)]:
            for value in (0, .5, 1):
                v = d.parts(value, ticks)
                self.assertEqual(v[i], value-.5)
                self.assertEqual(sum(v[1:4]), value-.5)
                self.assertEqual(v[1], (v[4]-v[5])/2)
        self.assertEqual(d.overlap([2,2,2], [[2,6,7],[9,5,2]]), 1)

    def test_variance(self):
        x = np.tile([-.25, .25], (124, 4))
        y = d.precision(x)
        self.assertAlmostEqual(y['within_var'], 1/12)
        self.assertLess(y['persistent_var'], 0)
        self.assertEqual(y['clipped_var'], 0)
        self.assertAlmostEqual(y['by_draws_per_stratum']['4']['sd'], (1/96)**.5)
        x[:,:] = np.arange(124).reshape(-1, 1) / 124
        y = d.precision(x)
        self.assertEqual(y['within_var'], 0.)
        self.assertEqual(y['observed_sd'], y['by_draws_per_stratum']['16']['sd'])

    def test_complete(self):
        s = d.s
        rows = [row(dict(panel=p, block=j, pilot=a, rival=b), i)
                for p, blocks in s.BLOCKS.items() for j in blocks
                for a, b in s.matchups(p) for i in range(248)]
        advantages(rows)
        for r in rows:
            if r['panel']=='broad' and r['pilot'] in s.G and r['block']%4==0:
                end(r, 1, 600 if r['seat'] else 6960)
        kits = {(m,j): [4,5,j%4] for m in s.MAPS for j in range(8)}
        ref = s.score(rows)
        out = d.describe(rows[::-1], kits, [[0,10,11]], ref)
        self.assertEqual(out['broad']['random/1']['worlds'], 124)
        self.assertEqual(out['broad']['all/0']['worlds'], 744)
        self.assertEqual(out['broad']['all/0']['g_minus_b']['score'], 0)
        self.assertEqual(out['broad']['all']['g_minus_b']['early'], 1/16)
        self.assertEqual(out['broad']['all']['g_minus_b']['late'], 1/16)
        self.assertEqual(out['broad']['all']['r_minus_g']['early'], -1/16)
        self.assertEqual(out['target']['all']['r_minus_g']['score'], .25)
        self.assertEqual(out['defense']['interaction']['score'], 1/16)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            d.describe(rows[:-1], kits, [], ref)


if __name__ == '__main__':
    unittest.main()
