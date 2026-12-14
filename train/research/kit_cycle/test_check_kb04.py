"""Synthetic-only tests. No native library, simulator or study reads."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import check_kb04 as v
import kb04_metrics as scoring


def batch():
    tape = np.full((150,248,24),-1,np.int32)
    tape[:3] = 0
    tape[:3,:,6:9] = [4,37,26]
    tape[:3,:,22:] = 65535
    tape[0,0,1:3] = [2,1]  # Press Bow, latch, release.
    tape[1,0,1] = 2
    tape[1,0,22] = 4
    tape[2,0,22] = 0x3333
    tape[2,0,15] = 1
    return tape,np.full(248,9,np.int32),np.arange(248,dtype=np.int32)%3


def synthetic():
    rng = np.random.default_rng(812)
    for _,pilot,rival,o,kw,_ in v.fixtures():
        base = kw['seed_base']
        for j,m in enumerate(v.maps(base)):
            kit = kw['a_kits'][j]
            for side in range(2):
                outcome = v.OUTCOMES[int(rng.integers(4))]
                ticks = 600 if outcome=='ongoing' else int(rng.integers(1,601))
                tape = np.zeros(((ticks+3)//4,24),np.int32)
                row = tape[int(rng.integers(len(tape)))]
                row[6:9] = kit if rng.random()<.8 else [-1]*3
                row[1] = rng.integers(16)
                row[9:15] = rng.integers(2,size=6)
                row[15] = rng.integers(4)
                row[16] = rng.integers(row[15]+1)
                yield dict(pilot=pilot,rival=rival,order=o,map=m,side=side,kit=kit,
                           enemy=kw['b_kits'][j],seed=base+j,outcome=outcome,ticks=ticks,tape=tape)


class Check(unittest.TestCase):
    def test_design(self):
        tasks = list(v.fixtures())
        self.assertEqual(len(set(x[0] for x in tasks)),36)
        self.assertEqual(sha256(v.c.canonical(tasks)).hexdigest(),
                         '697cc2318669bd22d1e10e36e3d706cf07c616a9a10a21f551ec7a8a644a8873')
        worlds = {}
        counters = set()
        for _,pilot,rival,order,opts,_ in tasks:
            base = opts['seed_base']
            self.assertEqual(opts['b_kits'].count([4,2,30]),31)
            for j,m in enumerate(v.maps(base)):
                row = opts['b_kits'][j]
                key = rival,m,tuple(row)
                self.assertEqual(worlds.setdefault(base+j,key),key)
                if row==[4,2,30]:
                    counters.add(m)
                else:
                    self.assertNotIn(tuple(sorted(row)),v.c.exclusions())
        self.assertEqual((len(worlds),len(counters)),(248,62))

    def test_masks(self):
        tape,ticks,result = batch()
        v.validate_tape(tape,ticks,result)
        for t,i,k,x in [(0,0,0,256),(0,0,1,16),(0,0,2,5),(1,0,1,0),(1,0,2,1),
                        (1,0,22,65535),(2,0,22,65535),(2,0,6,-1),(0,0,23,0x3333),
                        (2,0,23,9),(0,0,10,2),(1,0,17,-1),(3,0,0,0),(2,0,7,39)]:
            with self.subTest(t=t,i=i,k=k,x=x), self.assertRaises(AssertionError):
                bad = tape.copy()
                bad[t,i,k] = x
                v.validate_tape(bad,ticks,result)
        for field,x in [(1,0),(1,601),(1,8),(1,13),(2,-1),(2,4),(2,3)]:
            with self.subTest(field=field,x=x), self.assertRaises(AssertionError):
                data = batch()
                data[field][0] = x
                v.validate_tape(*data)
        with self.assertRaises(AssertionError):
            v.validate_tape(tape.astype(np.int64),ticks,result)

    def test_storage(self):
        fx = next(v.fixtures())
        with TemporaryDirectory() as tmp, patch.object(v,'ROOT',Path(tmp)), \
                patch.object(v,'fixtures',lambda:iter([fx])):
            tape,ticks,result = batch()
            path = Path(tmp)/(fx[0]+'.npz')
            np.savez_compressed(path,tape=tape,ticks=ticks,result=result)
            seals = {fx[0]:v.c.sha(path)}
            games = list(v.records(seals))
            self.assertEqual(len(games),248)
            self.assertEqual([x['outcome'] for x in games[:3]],['b','a','draw'])
            self.assertEqual([x['side'] for x in games[:3]],[0,1,0])
            self.assertEqual(games[0]['seed'],games[1]['seed'])
            self.assertEqual(games[0]['tape'].shape,(3,24))
            self.assertEqual(v.events(games[0])['first_600_none'],1)
            with self.assertRaises(AssertionError):
                list(v.records({fx[0]:'bad'}))
            (Path(tmp)/'extra.npz').touch()
            with self.assertRaises(AssertionError):
                list(v.records(seals))

    def test_report(self):
        games = list(synthetic())
        want = v.reconstruct(reversed(games))
        actual = scoring.score(games)
        v.compare(actual,want)
        actual['groups']['r2/order5']['deltas_pp']['student-joint']['first_120_unknown'][1] += .01
        with self.assertRaises(AssertionError):
            v.compare(actual,want)
        with self.assertRaises(AssertionError):
            v.reconstruct([games[0]]*2)
        for x in games:
            x['outcome'] = 'a' if x['pilot']=='student' and x['map']%2 else 'draw'
        groups = v.reconstruct(games)['groups']
        for group in groups.values():
            mean,half = group['deltas_pp']['student-ordinary']['early_pp']
            self.assertAlmostEqual(mean,25.)
            self.assertAlmostEqual(half,1.96*25/123**.5)

    def test_parity(self):
        models = {key:[key,'meta'] for key in v.PILOTS+v.RIVALS}
        rows = [dict(a=models[k],b=models['ordinary'],gate='strided-fp32-exact-v1',
                     steps_per_seat=64,rows=31744,seed=628500000+i*1000,device='cpu',max_abs=0.)
                for i,k in enumerate(models)]
        v.parity(dict(models=models),dict(parity=rows))
        rows[-1]['seed'] -= 1
        with self.assertRaises(AssertionError):
            v.parity(dict(models=models),dict(parity=rows))


if __name__=='__main__':
    unittest.main()
