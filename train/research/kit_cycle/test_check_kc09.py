"""Synthetic KC09 tests. No simulator, weights or reservations."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import check_kc09 as v

SCHEDULE = 'b152732c68be8c8fc39a16070ccbdecfdeba1a2a5520a704f9eafe0011ce1fbe'


def synthetic():
    for _,family,actor,rival,rows in v.fixtures():
        # The student beats ordinary on Roll alone, on half the maps.
        # Joint improves on Roll later and by less, keeping all other cells tied.
        limit = {'student':62,'joint':31}.get(actor,0)
        yield family,actor,rival,[dict(x,b=rival,ticks=6960 if actor=='joint' else 600,
            outcome='a' if family=='roll' and x['map']<limit else 'draw') for x in rows]


class Check(unittest.TestCase):
    def test_tasks(self):
        tasks = [v.task(*fx) for fx in v.fixtures()]
        self.assertEqual(v.sha256(v.c.canonical(tasks)).hexdigest(),SCHEDULE)
        self.assertEqual(len(tasks),504)
        self.assertEqual(len({x[0] for x in tasks}),504)
        self.assertEqual(len({x[4]['seed_base'] for x in tasks}),32)

    def test_differential(self):
        import kc09_score
        expected = v.reconstruct(synthetic())
        actual = kc09_score.score(list(synthetic()))
        del actual['failures']
        v.compare(actual,expected)
        self.assertEqual(expected['passed'],dict(student=True,joint=True))
        self.assertEqual(expected['late_macro']['both']['joint']['ordinary'],[0.,0.])
        delta,half = expected['macro']['both']['student']['ordinary']
        self.assertAlmostEqual(delta,25/3)
        self.assertAlmostEqual(half,1.96*25/3/123**.5)
        self.assertEqual(expected['groups']['roll/counter']['student']['wins'],744)
        self.assertEqual(expected['groups']['brawl']['joint']['games'],1984)
        self.assertEqual(expected['groups']['brawl/kit3']['joint']['games'],496)
        actual['passed']['joint'] = False
        with self.assertRaises(AssertionError):
            v.compare(actual,expected)

    def test_gates(self):
        groups = v.reconstruct(synthetic())['groups']
        for label,ref,limit,allowed in [('overall','blend',3.,True),('overall','joint',0.,False),
                                         ('overall/k2','kc05',0.,False),('bow','founder',0.,True),
                                         ('other','ordinary',-2.,True),('brawl','founder',-2.,True)]:
            test = deepcopy(groups)
            x = test[label]['student']['minus_pp'][ref]
            x[:] = [limit,0.]
            self.assertEqual(v.eligible(test,'student'),allowed)
            x[0] -= 1e-9
            self.assertFalse(v.eligible(test,'student'))
        groups['overall']['joint']['minus_pp']['ordinary'] = [3.,3.]
        self.assertFalse(v.eligible(groups,'joint'))

    def test_raw(self):
        fx = next(v.fixtures())
        name,_,actor,rival,scheduled = fx
        plan = dict(paths={actor:'left',rival:'right'})
        raw = [dict(x,a='left',b='right',outcome='draw',ticks=10800,draw_kind='timeout',
                    behavior=dict(decisions=2700,free_a=2700,latched_a=0,free_b=2700,latched_b=0))
               for x in scheduled]
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(v,ROOT=Path(tmp),COUNT=1,
                fixtures=lambda:iter([fx])):
            def run():
                path = Path(tmp)/(name+'.jsonl')
                path.write_bytes(b'\n'.join(map(v.c.canonical,raw)))
                game = dict(games=248,pairs=124,delay_a=0,delay_b=0,wins=0,draws=248,losses=0,
                            sha256=v.c.sha(path))
                return list(v.batches(plan,dict(games={name:game})))
            self.assertEqual(run()[0][3],raw)
            for field,value in [('side',False),('ticks',1),('seed',0),('b','other')]:
                with patch.dict(raw[0],{field:value}),self.assertRaises(AssertionError):
                    run()
            with patch.dict(raw[0]['behavior'],latched_b=-1,free_b=2701),self.assertRaises(AssertionError):
                run()


if __name__=='__main__':
    unittest.main()
