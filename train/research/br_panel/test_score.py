from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from br_panel import score as sc
from br_panel.score import f


def rows():
    for s in f.SEEDS:
        for i in range(12):
            for m in range(124):
                for b in f.rivals(i):
                    for side in (0,1):
                        for a in ('base', f'g{s}'):
                            v = .5 if a == 'base' or i not in f.design.LINEAGE else 1 if b in f.FOREIGN else 0
                            yield dict(seed=s, block=i, map=m, pilot=a, rival=b, seat=side,
                                       fixture=f'{s*10000+i*124+m:064x}', score=v, ticks=6959+side,
                                       sudden_death=bool(side), timeout=False)


class TestScore(unittest.TestCase):
    def test_paired(self):
        r = sc.score(rows())
        self.assertEqual(r['games'],95232)
        self.assertEqual(r['decision']['mean'],1/6)
        self.assertEqual(r['decision']['late_as_draw'],1/12)
        self.assertTrue(r['decision']['review_mix'])
        self.assertEqual(r['lineage_minus_matched']['units'], [-1.]*6)
        self.assertEqual(r['differences']['seat1']['late_as_draw'], 0.)
        self.assertEqual(r['by_seed']['27579']['counts']['k2']['base']['draws'],2976)

    def test_opening(self):
        records = (dict(r, ticks=600 if r['pilot'] == 'base' else 601, sudden_death=False) for r in rows())
        units = sc.score(records)['by_seed']
        for s in f.SEEDS:
            counts = units[str(s)]['primary_through_600']
            self.assertEqual(counts['base'], dict(starts=5952, wins=0, losses=0, draws=5952))
            self.assertEqual(counts[f'g{s}'], dict(starts=5952, wins=0, losses=0, draws=0))

    def test_corrupt(self):
        r = next(rows())
        for patch in ({'map':False}, {'ticks':6960}, {'timeout':1}, {'seed':12881}, {'score':True},
                      {'seat':1,'fixture':'f'*64}, {'pilot':'g30518'}, {}, {'block':2,'rival':'s2'}):
            with self.subTest(patch=patch), self.assertRaisesRegex(ValueError,'assignment|result|duplicate|pairing'):
                sc.score([r,dict(r,**patch)])
        with self.assertRaisesRegex(ValueError,'incomplete'):
            sc.score([r])

    def test_gate(self):
        rivals = {b:dict(score=F(1,50), late_rate=F(1,20), timeout_rate=F(1,100)) for b in f.RIVALS}
        def result(ds, late=1):
            return sc.decision([dict(score=F(x,100),late_as_draw=F(late,100)) for x in ds], rivals)
        self.assertTrue(result([2]*6)['review_mix'])
        x = result([1]*6)
        self.assertTrue(x['replicated'] and x['below_margin'] and not x['review_mix'])
        self.assertFalse(result([4]*4+[0,0])['checks']['signs'])
        self.assertAlmostEqual(result([1,2,3,4,5,6])['lower95'], .035-sc.T5*(.00035/6)**.5)
        self.assertFalse(result([4]*6,0)['replicated'])
        rivals['k2']['score'] = 0
        rivals['s2']['timeout_rate'] += F(1,100000)
        rivals['r2']['late_rate'] += F(1,100000)
        r = result([3]*6)
        self.assertEqual({k for k,v in r['checks'].items() if not v}, {'k2_positive','s2_timeout','r2_late'})
        self.assertFalse(r['review_mix'])


if __name__ == '__main__':
    unittest.main()
