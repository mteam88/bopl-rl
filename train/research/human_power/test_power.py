import unittest
from dataclasses import replace
from itertools import product
from math import comb

from power import Plan, Stress, TRACKS, cutoff, decision, lower_bound, person, power, recruitment, series, tail


class Tests(unittest.TestCase):
    def test_cutoffs(self):
        self.assertEqual(tail(12,10), 79/4096)
        self.assertEqual([cutoff(n) for n in (12,13,18)], [10,10,13])
        self.assertRaises(ValueError, cutoff, 4)
        self.assertRaises(ValueError, Plan, rounds=3)
        self.assertRaises(ValueError, Stress, mirror=.95, spread=.1)

    def test_bound(self):
        for n in (8,12,13,18,30):
            for wins in range(n+1):
                lo = lower_bound(n,wins)
                self.assertEqual(lo > .5, wins >= cutoff(n))
                self.assertLessEqual(lo, max(0.,(wins-1)/n))
                if lo:
                    self.assertLessEqual(tail(n,wins,lo), .05+1e-12)

    def test_round_law(self):
        for corr in (0., .3, 1.):
            p = series(12,.70,.05,corr,.01)
            self.assertAlmostEqual(sum(p), 1.)
            self.assertAlmostEqual(sum(i*v for i,v in enumerate(p))/24, .70*.99)
        self.assertEqual(series(2,.5,0.,1.,0.), (.5,0.,0.,0.,.5))
        self.assertEqual(series(2,.5,0.,0.,0.), (.25,0.,.5,0.,.25))
        self.assertEqual(series(6,.5,1.,.6,0.)[6], 1.)  # all draws => tied series

    def test_joint_power(self):
        plan = Plan(12,3,6)
        # With iid rounds and no spread the two tracks are independent.
        s = Stress(.5,.5,0.,0.,0.,0.,0.,0.)
        p = power(plan,s)
        self.assertAlmostEqual(p['both_series'], tail(12,10,tail(6,4))**2)
        self.assertEqual(power(plan,replace(s,draw=1.))['both_series'],0.)
        self.assertEqual(power(plan,replace(s,tech=1.))['both_series'],0.)
        joint, _ = person(plan, replace(s,spread=.15), False)
        self.assertGreater(joint[1,1], (joint[1,1]+joint[1,0])*(joint[1,1]+joint[0,1]))

    def test_bounds_by_enumeration(self):
        # Independent check against enumeration of all 2^16 paired results:
        # each two-round track is two identical W's or two identical L's.
        plan, s = Plan(8,3,2), Stress(.75,.75,0.,0.,0.,1.,0.,0.)
        p = power(plan,s)
        q = 0.
        for bits in product((0,1), repeat=16):
            if all(sum(side) >= 7 and sum(side[:3]) >= 2 for side in (bits[:8],bits[8:])):
                q += .75**sum(bits)*.25**(16-sum(bits))
        self.assertAlmostEqual(q, p['both_with_finalists'])
        self.assertLessEqual(p['power_lower'],q+1e-12)
        self.assertLessEqual(q,p['power_upper']+1e-12)

    def test_recruitment_and_missing(self):
        p = Plan(12,3,12)
        s = Stress(1.,1.,0.,0.,0.,0.,0.,.05)
        self.assertAlmostEqual(recruitment(p,3,9,.5,.5), .5**12)
        self.assertEqual(recruitment(p,2,12,1.,1.), 0.)
        for m in (0,1,2):
            x = power(replace(p,max_withdrawals=m),s)
            expected = sum(comb(9,i)*.05**i*.95**(12-i) for i in range(m+1))
            for field in ('coverage','both_series','power_lower','power_upper'):
                self.assertAlmostEqual(x[field],expected)

    def test_decision(self):
        p = Plan(12,3,12)
        roster = {i:i<3 for i in range(12)}
        games = {i:dict.fromkeys(TRACKS,'W'*12) for i in roster}
        for i in (10,11):
            games[i]['free'] = 'W'*6+'L'*5+'T'
        self.assertTrue(decision(p,roster,games)['passed'])
        games[9]['free'] = 'D'*12
        self.assertFalse(decision(p,roster,games)['passed'])
        games[9]['free'] = 'D'*11+'W'
        self.assertTrue(decision(p,roster,games)['passed'])
        games[11]['free'] = 'M'+'W'*11
        self.assertFalse(decision(p,roster,games)['coverage'])
        d = decision(replace(p,max_withdrawals=1),roster,games)
        self.assertTrue(d['passed'])
        self.assertEqual(d['half_points'][11],dict.fromkeys(TRACKS,0))
        games[0]['free'] = 'M'*12
        self.assertFalse(decision(replace(p,max_withdrawals=2),roster,games)['coverage'])
        games[0]['free'] = 'x'*12
        self.assertRaises(ValueError,decision,p,roster,games)
        games.pop(0)
        self.assertRaises(ValueError,decision,p,roster,games)

    def test_guardrails(self):
        p = Plan(12,3,12)
        roster = {i:i<3 for i in range(12)}
        games = {i:dict.fromkeys(TRACKS,'W'*12 if i>=2 else 'L'*12) for i in roster}
        self.assertFalse(decision(p,roster,games)['passed'])  # 10/12 but only one finalist
        games = {i:dict.fromkeys(TRACKS,'W'*7+'L'*5 if i<10 else 'L'*12) for i in roster}
        d = decision(p,roster,games)
        self.assertAlmostEqual(d['tracks']['mirror']['score'],70/144)
        self.assertFalse(d['passed'])  # significant series, losing aggregate


if __name__ == '__main__':
    unittest.main()
