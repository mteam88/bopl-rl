"""Synthetic KC10 scores, gate boundaries and exact rotation pairing."""
from copy import deepcopy
import json
import unittest

import kc10_score as s


def panel():
    for i,(family,n) in enumerate(s.BLOCKS.items()):
        for block in range(n):
            rival = s.RIVALS[block%2]
            for order in s.ORDERS.get(family,[(2,2,20)]):
                for actor in s.PILOTS:
                    rows = []
                    for m in range(124):
                        seed = 100000*min(i,3)+1000*block+m
                        kit = order
                        if family in ('brawl','rotated'):
                            kit = s.BRAWL[(m+block//2)%4]
                            if family=='rotated':
                                kit = kit[1:]+kit[:1]
                        enemy = s.COUNTER[family] if family in s.ORDERS and m%4==block else (2,3,4)
                        # Mixed wins half the maps on each macro family, and
                        # wins all Brawl but loses all rotated games.
                        result,tick = 'draw',601
                        if actor=='mixed' and (i>=3 or m<62):
                            result = 'b' if family=='rotated' else 'a'
                            tick = [600,6960,6959,601,400][i]
                        for side in (0,1):
                            rows.append(dict(map=m,pair=m,seed=seed,b=rival,side=side,a_kit=kit,
                                             kits=enemy+kit if side else kit+enemy,ticks=tick,outcome=result))
                    yield family,actor,rival,rows[::-1] if actor=='mixed' else rows


class TestScore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = s.score(panel())

    def test_macro(self):
        g = self.report['groups']
        self.assertEqual(len(g),76)
        self.assertEqual(g['overall']['mixed']['games'],15872)
        self.assertEqual(g['overall']['mixed']['wins'],7936)
        self.assertEqual(g['overall']['mixed']['score'],.75)
        self.assertAlmostEqual(g['overall']['mixed']['late_as_draw'],2/3)
        self.assertEqual(json.loads(json.dumps(self.report,allow_nan=False)),self.report)
        for rival in ('both','dc','k2'):
            self.assertEqual(set(self.report['macro'][rival]),{'mixed'})
            for ref in s.PILOTS:
                effect = 0 if ref=='mixed' else 25
                for name,d in [('macro',effect),('late_macro',effect*2/3)]:
                    delta,width = self.report[name][rival]['mixed'][ref]
                    self.assertAlmostEqual(delta,d)
                    self.assertAlmostEqual(width,1.96*d/123**.5)
        self.assertTrue(self.report['primary'])
        self.assertEqual(self.report['passed'],dict(mixed=True))
        self.assertEqual(self.report['failures'],dict(mixed=[]))

    def test_groups(self):
        g = self.report['groups']
        self.assertEqual(g['roll']['mixed']['early_wins'],2976)
        self.assertEqual(g['bow']['mixed']['late_wins'],2976)
        self.assertEqual(g['other']['mixed']['late_wins'],0)
        self.assertEqual(g['roll/order4']['mixed']['games'],992)
        self.assertEqual(g['bow/k2/order5']['joint']['games'],496)
        self.assertEqual(g['bow/counter']['mixed']['games'],1488)
        self.assertEqual(g['roll/random']['mixed']['games'],4464)
        for family,d in [('brawl',50),('rotated',-50)]:
            self.assertEqual(g[family]['mixed']['minus_pp']['joint'],[d,0])
            self.assertEqual(g[family+'/seat1']['mixed']['games'],992)
            for i in range(4):
                row = g[f'{family}/kit{i}']['mixed']
                self.assertEqual(row['games'],496)
                self.assertEqual(row['early_losses'],496 if d<0 else 0)

    def test_gates(self):
        g = {label:{'mixed':{'minus_pp':{ref:[3.,2.] for ref in s.PILOTS}}}
             for label in ('overall','overall/dc','overall/k2','brawl/dc','brawl/k2',*s.BLOCKS)}
        for family in ('other','brawl'):
            for ref in ('founder','ordinary'):
                g[family]['mixed']['minus_pp'][ref] = [-2.,0.]
        for family in ('roll','bow'):
            g[family]['mixed']['minus_pp']['founder'] = [0.,0.]
        for ref in ('jointblend','oldblend'):
            g['overall']['mixed']['minus_pp'][ref] = [-10.,0.]
        self.assertEqual(s.failures(g),[])
        for label,ref,value in [('overall','blend',[2.999,0.]),('overall','ordinary',[3.,3.]),
                                ('overall/dc','kc05',[0.,0.]),('overall/k2','blend',[-1.,0.]),
                                ('overall','student',[0.,0.]),('roll','founder',[-.01,0.]),
                                ('bow','founder',[-.01,0.]),('other','ordinary',[-2.01,0.]),
                                ('brawl','founder',[-2.01,0.]),('overall','joint',[0.,0.]),
                                ('brawl','joint',[2.99,0.]),('brawl','joint',[3.,3.]),
                                ('brawl/dc','joint',[0.,0.]),('brawl/k2','joint',[-1.,0.])]:
            bad = deepcopy(g)
            bad[label]['mixed']['minus_pp'][ref] = value
            self.assertEqual(len(s.failures(bad)),1)
            self.assertEqual(bool(s.gain_failures(bad,'brawl','joint')),label.startswith('brawl') and ref=='joint')

    def test_rotation_pairing(self):
        brawl,rotated = [b for b in panel() if b[0] in ('brawl','rotated') and b[1]=='mixed' and
                         b[-1][-1]['seed']==300000]
        with self.assertRaisesRegex(ValueError,'duplicate'):
            s.score([rotated,rotated])
        with self.assertRaisesRegex(ValueError,'coverage'):
            s.score([rotated,brawl])
        for key,value in [('seed',12345678),('b','other'),('pair',123),('map',4)]:
            wrong = deepcopy(rotated)
            wrong[-1][-1][key] = value
            with self.assertRaisesRegex(ValueError,'unpaired'):
                s.score([brawl,wrong])
        for kit,enemy in [(s.ROTATED[1],(2,3,4)),(s.ROTATED[0],(2,3,5))]:
            wrong = deepcopy(rotated)
            wrong[-1][-1].update(a_kit=kit,kits=kit+enemy)
            with self.assertRaisesRegex(ValueError,'unpaired'):
                s.score([brawl,wrong])


if __name__=='__main__':
    unittest.main()
