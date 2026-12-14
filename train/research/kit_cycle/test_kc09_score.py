"""Synthetic paired starts, no checkpoints or games required."""
from copy import deepcopy
import json
import unittest

import kc09_score as s


def panel():
    for i,(family,n) in enumerate(s.BLOCKS.items()):
        for block in range(n):
            rival = s.RIVALS[block%2]
            for kit in s.ORDERS.get(family,[(9,20,2)]):
                for actor in s.PILOTS:
                    rows = []
                    for m in range(s.MAPS):
                        if family=='brawl':
                            kit = s.BRAWL[(m+block//2)%4]
                        seed = 100000*i+1000*block+m
                        other = s.COUNTER[family] if family in s.ORDERS and m%4==block else (2,3,4)
                        # Only half the maps favor student. Late Bow wins and early Roll
                        # losses exactly cancel. Brawl never contributes to the macro.
                        outcome,tick = 'draw',601
                        if actor=='student' and m<62:
                            outcome = 'b' if family=='roll' else 'a'
                            tick = dict(roll=600,bow=6960,other=6959,brawl=601)[family]
                        for side in (0,1):
                            rows.append(dict(map=m,pair=m,seed=seed,b=rival,side=side,a_kit=kit,
                                             kits=other+kit if side else kit+other,ticks=tick,outcome=outcome))
                    yield family,actor,rival,rows[::-1] if actor=='student' else rows


class TestScore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = s.score(panel())

    def test_macro(self):
        g = self.report['groups']
        self.assertEqual(g['overall']['student']['games'],15872)
        self.assertEqual(g['overall']['student']['wins'],4960)
        self.assertAlmostEqual(g['overall']['student']['score'],7/12)
        self.assertEqual(g['overall']['student']['late_as_draw'],.5)
        self.assertEqual(json.loads(json.dumps(self.report,allow_nan=False)),self.report)
        for rival in ('both','dc','k2'):
            for ref in s.PILOTS:
                delta,width = self.report['macro'][rival]['student'][ref]
                effect = 0 if ref=='student' else 25/3
                self.assertAlmostEqual(delta,effect)
                self.assertAlmostEqual(width,1.96*effect/123**.5)
                self.assertEqual(self.report['late_macro'][rival]['student'][ref],[0.,0.])
            self.assertAlmostEqual(self.report['macro'][rival]['joint']['student'][0],-25/3)
        self.assertEqual(self.report['passed'],dict(student=False,joint=False))

    def test_subgroups(self):
        g = self.report['groups']
        self.assertEqual(g['roll']['student']['early_losses'],2976)
        self.assertEqual(g['bow']['student']['late_wins'],2976)
        self.assertEqual(g['other']['student']['late_wins'],0)
        self.assertEqual(g['roll/order4']['student']['games'],992)
        self.assertEqual(g['bow/k2/order5']['joint']['games'],496)
        self.assertEqual(g['bow/counter']['student']['games'],1488)
        self.assertEqual(g['roll/random']['student']['games'],4464)
        self.assertEqual(g['brawl/seat0']['student']['games'],992)
        for i in range(4):
            self.assertEqual(g[f'brawl/kit{i}']['student']['games'],496)
            self.assertEqual(g[f'brawl/kit{i}']['student']['wins'],248)

    def test_gates(self):
        for actor in ('student','joint'):
            # Exactly +3 pp and -2 pp are allowed. Lower bounds and rival
            # effects are strict. Joint need not beat student.
            g = {label:{actor:{'minus_pp':{ref:[3.,2.] for ref in s.PILOTS}}}
                 for label in ('overall','overall/dc','overall/k2',*s.BLOCKS)}
            g['overall'][actor]['minus_pp']['student'] = [-1.,0.]
            for family in ('other','brawl'):
                for ref in ('founder','ordinary'):
                    g[family][actor]['minus_pp'][ref] = [-2.,0.]
            for family in ('roll','bow'):
                g[family][actor]['minus_pp']['founder'] = [0.,0.]
            self.assertEqual(s.failures(g,actor),[])
            for label,ref,value in [('overall','blend',[2.999,0.]),('overall','ordinary',[3.,3.]),
                                    ('overall/dc','kc05',[0.,0.]),('overall/k2','blend',[-1.,0.]),
                                    ('overall','tilted',[0.,0.]),('roll','founder',[-.01,0.]),
                                    ('bow','founder',[-.01,0.]),('other','ordinary',[-2.01,0.]),
                                    ('brawl','founder',[-2.01,0.]),('overall','joint',[0.,0.])]:
                bad = deepcopy(g)
                bad[label][actor]['minus_pp'][ref] = value
                expected = 0 if ref=='joint' and actor=='joint' else 1
                self.assertEqual(len(s.failures(bad,actor)),expected)

    def test_bad_pairs(self):
        batches = panel()
        first,second = next(batches),next(batches)
        with self.assertRaisesRegex(ValueError,'duplicate'):
            s.score([first,first])
        second[-1][0]['b'] = 'wrong'
        with self.assertRaisesRegex(ValueError,'unpaired'):
            s.score([first,second])
        with self.assertRaisesRegex(ValueError,'coverage'):
            s.score([first])


if __name__=='__main__':
    unittest.main()
