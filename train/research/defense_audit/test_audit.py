"""Synthetic only. No model, trial, fixture or outcome files."""
from collections import Counter
import copy
import math
from pathlib import Path
import unittest

from . import audit as a


class Gate(unittest.TestCase):
    def test_map_rng(self):
        # Known PCG64 seed 42 vectors: raw uint64 and default_rng(42).permutation(10).
        words = a.pcg_words(42)
        self.assertEqual(next(words)+(next(words)<<32),14276969152011380360)
        self.assertEqual(a.permutation(42,10),[5,6,0,7,3,2,4,9,1,8])

    def setUp(self):
        self.rows = []
        for seat in (0,1):
            x,y = [9,20,2],[5,5,8]
            death = dict(self=0,other=0,opponent=0,environment=0,code=None)
            self.rows.append(dict(a='/challenger',b='/parent',pair=0,map=27,seed=42,seed_base=42,side=seat,
                                  a_kit=x,kits=y+x if seat else x+y,outcome='draw' if seat else 'a',
                                  ticks=10800 if seat else 6959,draw_kind='timeout' if seat else None,
                                  deaths=[dict(death,environment=seat,code=0 if seat else None),dict(death,other=1-seat)]))

    def decode(self,rows,**changes):
        raw = b''.join(map(a.canonical,rows))
        receipt = dict(games=2,pairs=1,wins=1,draws=1,losses=0,delay_a=0,delay_b=0,sha256=a.digest(raw))
        receipt.update(changes)
        paths = dict(base=Path('/parent'),r12881=Path('/challenger'))
        return list(a.batch(raw,receipt,0,42,[(27,[5,5,8])],'r12881',paths))

    def test_role_scoring(self):
        x,y = self.decode(self.rows)
        self.assertEqual(x[0]['fixture'],y[0]['fixture'])
        self.assertEqual(y[2]['environment'],1)  # role A even in seat 1
        summary = a.rates(x[1]+y[1])
        self.assertEqual((summary['score'],summary['late_as_draw'],summary['late'],summary['timeouts']),
                         (.75,.75,1,1))
        self.rows[0]['ticks']=6960
        x,y = self.decode(self.rows)
        self.assertEqual(a.rates(x[1]+y[1])['late_as_draw'],.5)

    def test_code_is_not_a_count(self):
        self.assertEqual(set(self.decode(self.rows)[1][2]),a.CAUSES)
        for bad in (True, -1, 2**32, 1.0):
            self.rows[1]['deaths'][0]['code'] = bad
            with self.assertRaises(ValueError):
                self.decode(self.rows)

    def test_drift(self):
        for edit in (dict(sha256='bad'),dict(delay_a=9),dict(delay_b=9),dict(losses=1)):
            with self.assertRaises(ValueError):
                self.decode(self.rows,**edit)
        for edit in (dict(side=0),dict(side=True),dict(map=28),dict(seed=43),dict(pair=1),dict(a='/parent'),
                     dict(kits=[5,8,5,9,20,2]),dict(a_kit=[20,9,2]),dict(draw_kind='neither-won'),
                     dict(ticks=10799),dict(ticks=10800.),dict(deaths=[])):
            rows = copy.deepcopy(self.rows)
            rows[1].update(edit)
            with self.assertRaises(ValueError,msg=repr(edit)):
                self.decode(rows)
        with self.assertRaises(ValueError):
            self.decode(self.rows[::-1])
        with self.assertRaises(ValueError):
            self.decode(self.rows[:1])

    def test_pooled_within_map(self):
        cells = {}
        totals = {arm:Counter() for arm in a.ARMS}
        for m in range(124):
            for arm,score in zip(a.ARMS,(40+(m%2)*4,36,32)):
                row = Counter(games=32,score=score,late_as_draw=score,late_rate=0,timeout_rate=0)
                cells[arm,m] = row
                totals[arm].update(row)
        comp = a.contrasts(cells)
        s = comp['score']
        self.assertEqual(s['delta'],14/128)
        self.assertAlmostEqual(s['sd'],math.sqrt(124/123)*2/128)
        self.assertAlmostEqual(s['lower95'],14/128-1.6573363970486297*2/(128*math.sqrt(123)))
        self.assertTrue(all(a.gates(comp,totals).values()))
        for metric,key,value,gate in [('score','delta',.029,'lift_3pp'),('score','lower95',0,'positive_lower'),
                                      ('late_as_draw','delta',0,'late_as_draw_positive')]:
            changed = copy.deepcopy(comp)
            changed[metric][key]=value
            self.assertFalse(a.gates(changed,totals)[gate])
        totals[a.ARMS[1]]['score']=totals['base']['score']
        self.assertFalse(a.gates(comp,totals)['both_positive'])
        with self.assertRaises(ValueError):
            a.compare(comp,changed)
        with self.assertRaises(ValueError):
            a.compare({'advance':True},{'advance':1})


if __name__=='__main__':
    unittest.main()
