"""CPU fixtures, decision boundaries and a full differential with invented games."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import check_kc10 as v


SCHEDULE = '41debef01e7de4fcc9d066168904c5e28c5ef69ed11bf5bb052d6c0afbef0f56'


def synthetic():
    for _,family,actor,rival,rows in v.fixtures():
        # A gain on half the Roll maps and all original Brawl games.
        # Late rotations go the other way and must not drive nomination.
        def result(x):
            if actor=='mixed':
                if family=='brawl' or (family=='roll' and x['map']<62):
                    return 'a'
                if family=='rotated':
                    return 'b'
            return 'draw'
        yield family,actor,rival,[dict(x,b=rival,ticks=6960 if family=='rotated' else 600,
            outcome=result(x)) for x in rows]


class Check(unittest.TestCase):
    def test_tasks(self):
        tasks = [v.task(*fx) for fx in v.fixtures()]
        self.assertEqual(v.sha256(v.c.canonical(tasks)).hexdigest(),SCHEDULE)
        self.assertEqual(len(tasks),720)
        self.assertEqual(len({x[0] for x in tasks}),720)
        self.assertEqual(len({x[4]['seed_base'] for x in tasks}),32)
        self.assertEqual(len(v.exclusions()),290)
        # Verify same worlds with only the three pilot slots rotated.
        for original,rotated in zip(tasks[-144:-72],tasks[-72:],strict=True):
            a,b = original[4],rotated[4]
            self.assertEqual(dict(a,a_kits=[kit[1:]+kit[:1] for kit in a['a_kits']]),b)
            self.assertNotEqual(original[-1],rotated[-1])

    def test_differential(self):
        import kc10_score
        expected = v.reconstruct(synthetic())
        actual = kc10_score.score(reversed(list(synthetic())))
        del actual['failures']
        v.compare(actual,expected)
        self.assertEqual(expected['passed'],dict(mixed=True))
        self.assertTrue(expected['primary'])
        delta,half = expected['macro']['both']['mixed']['ordinary']
        self.assertAlmostEqual(delta,25/3)
        self.assertAlmostEqual(half,1.96*25/3/123**.5)
        self.assertEqual(expected['groups']['roll/counter']['mixed']['wins'],744)
        self.assertEqual(expected['groups']['brawl']['mixed']['wins'],1984)
        self.assertEqual(expected['groups']['rotated/kit3']['mixed']['late_losses'],496)
        self.assertEqual(expected['groups']['rotated']['mixed']['late_as_draw'],.5)
        actual['passed']['mixed'] = False
        with self.assertRaises(AssertionError):
            v.compare(actual,expected)

    def test_gates(self):
        groups = v.reconstruct(synthetic())['groups']
        for label,ref,limit,allowed in [('overall','blend',3.,True),('overall','joint',0.,False),
                                         ('overall/k2','kc05',0.,False),('bow','founder',0.,True),
                                         ('other','ordinary',-2.,True),('brawl','founder',-2.,True),
                                         ('brawl','joint',3.,True),('brawl/dc','joint',0.,False),
                                         ('overall','student',0.,False)]:
            test = deepcopy(groups)
            x = test[label]['mixed']['minus_pp'][ref]
            x[:] = [limit,0.]
            self.assertEqual(v.eligible(test),allowed)
            x[0] -= 1e-9
            self.assertFalse(v.eligible(test))
        groups['brawl']['mixed']['minus_pp']['joint'] = [3.,3.]
        self.assertFalse(v.eligible(groups))

    def test_control(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(v.c,'ROOT',Path(tmp)):
            paths = {k:str(Path(tmp)/k) for k in ('oldblend','founder','mixed')}
            Path(paths['oldblend']+'.json').write_text('{"config":{}}')
            v.np.array([1,2,3],dtype='<f4').tofile(paths['founder'])
            v.np.array([4,6,8],dtype='<f4').tofile(paths['mixed'])
            path = Path(tmp)/'kc10-controls/blend.bin'
            path.parent.mkdir()
            v.np.array([2.5,4,5.5],dtype='<f4').tofile(path)
            meta = dict(config=dict(algorithm='KC10 founder and mixed',study=v.SEAL),weights_sha256=v.c.sha(path))
            side = Path(str(path)+'.json')
            side.write_bytes(v.c.canonical(meta))
            self.assertEqual(v.control(paths,'blend','mixed')[0],str(path))
            side.write_bytes(b'{}')
            with self.assertRaises(AssertionError):
                v.control(paths,'blend','mixed')
            path.write_bytes(b'bad')
            with self.assertRaises(AssertionError):
                v.control(paths,'blend','mixed')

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
