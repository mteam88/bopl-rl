"""Pure synthetic X01 tests; no files, simulator, keys or trial data."""
import json
import unittest

import numpy as np

from analysis import analyze, _screen


def make(outcomes):
    def row(i, arm, score):
        changes = int(arm != 'R')
        return dict(level=(i//4 * 11)%124, side=i%2, ticks=100, score=score, flags=1,
                    decisions=25, eligible=2, triggers=2*changes, overrides=changes,
                    activated=[1,0,0], requested=[2,1,0], kills=1, deaths=0, overflow=0)
    return [[row(i,a,d) for a,d in zip('RPS', outcomes(i))] for i in range(496)]


class Screen(unittest.TestCase):
    def test_complete_clusters(self):
        rows = make(lambda _: (0,1,1))
        with self.assertRaises(ValueError): analyze(rows[:-1])
        with self.assertRaises(ValueError): analyze([rows[0][:-1]] + rows[1:])
        rows[0][1]['side'] = 1
        with self.assertRaises(ValueError): analyze(rows)
        rows[0][1]['side'] = 0
        rows[1][2]['level'] = 10
        with self.assertRaises(ValueError): analyze(rows)

    def test_paired_map_draws(self):
        # Both seats and tracks perfectly correlated per map. Compute the
        # intervals independently by literal indexing, without multiplicities.
        rows = make(lambda i: (int(i//4%2 == 0), .5, int(i//4%3 == 0)))
        out = analyze(rows)
        json.dumps(out, allow_nan=False)
        draws = np.random.default_rng(81384999).integers(124, size=(30000,124))
        for pair, i, j in [('S-R',2,0),('P-R',1,0),('S-P',2,1)]:
            values = np.array([t[i]['score']-t[j]['score'] for t in rows[::4]])
            means = values[draws].mean(1)
            ci = np.quantile(means, [1/120,119/120]).tolist()
            s = out['all']['effects'][pair]['score']
            self.assertEqual(s['delta'], values.mean())
            self.assertEqual(s['ci98_33'], ci)
            self.assertNotEqual(ci, np.quantile(means, [.025,.975]).tolist())
        r, p = (out['all']['arms'][a] for a in 'RP')
        self.assertEqual(r['wld'], [248,248,0])
        self.assertEqual(p['wld'], [0,0,496])
        self.assertEqual(r['eligible'], 992)
        self.assertEqual(r['triggers'], 0)
        self.assertEqual(p['requested'], [992,496,0])
        self.assertEqual(p['override_per_eligible'], .5)
        self.assertEqual(p['override_per_decision'], 1/25)

    def test_tracks_and_inclusive_cutoff(self):
        rows = make(lambda i: (.5,1,.5 if i//2%2 else 1))
        for r,p,s in rows:
            r['ticks'] = s['ticks'] = 6959
            p['ticks'] = 6960
        out = analyze(rows)
        self.assertEqual(out['all']['effects']['S-R']['score']['ci98_33'], [.25,.25])
        self.assertEqual(out['generalist']['effects']['S-R']['score']['ci95'], [.5,.5])
        self.assertEqual(out['stress']['effects']['S-R']['score']['delta'], 0)
        self.assertEqual(out['all']['effects']['P-R']['cutoff_draw']['delta'], 0)
        self.assertEqual(out['all']['effects']['P-R']['late']['delta'], 1)
        self.assertFalse(out['screen']['criteria']['S']['positive_stress'])
        self.assertFalse(out['screen']['criteria']['P']['positive_cutoff_draw'])
        self.assertEqual(out['screen']['advance'], dict(P=False, S=False))
        self.assertFalse(out['screen']['prior_competitive'])

    def test_timeout_and_margin(self):
        rows = make(lambda _: (0,1,1))
        for j in (1,2):
            for t in rows[:j+3]:
                t[j].update(ticks=10800, score=.5, flags=3)
        out = analyze(rows)
        self.assertEqual(out['all']['effects']['S-R']['timeout']['delta'], 5/496)
        self.assertEqual(out['screen']['advance'], dict(P=True,S=False))
        self.assertTrue(out['screen']['prior_competitive'])
        # Exact boundaries not all attainable on the 496-game score grid.
        e = out['all']['effects']
        e['S-P']['score']['ci98_33'][1] = .03
        e['S-R']['timeout']['delta'] = .01
        e['P-R']['score']['delta'] = .045
        self.assertEqual(_screen(out)['advance'], dict(P=True,S=True))
        self.assertFalse(_screen(out)['prior_competitive'])
        e['S-R']['score']['ci98_33'][0] = 0
        e['P-R']['score']['delta'] = .04499
        self.assertEqual(_screen(out)['advance'], dict(P=False,S=False))

    def test_no_trigger_is_not_excluded(self):
        rows = make(lambda _: (1,1,1))
        for t in rows:
            for r in t:
                r.update(eligible=0, overrides=0, triggers=0)
        out = analyze(rows)
        self.assertEqual(out['all']['arms']['S']['games'], 496)
        self.assertIsNone(out['all']['arms']['S']['override_per_eligible'])
        self.assertEqual(out['all']['effects']['S-R']['score']['ci98_33'], [0,0])
        self.assertFalse(out['screen']['prior_competitive'])
        json.dumps(out, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
