"""Synthetic fixtures for the independent KB08 checker."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import check_kb08 as v


def panel():
    # On odd maps only, moving Dash first changes a loss to a win.
    for _,pilot,rival,o,kw,_ in v.fixtures():
        for j,m in enumerate(v.old.maps(kw['seed_base'])):
            kit = kw['a_kits'][j]
            for side in (0,1):
                tape = np.zeros((1,24),np.int32)
                tape[0,6:9] = kit
                tape[0,1] = 15
                tape[0,9:12] = 1
                tape[0,12] = 1
                outcome = 'draw' if m%2==0 else ('a' if kit[0]==2 else 'b')
                yield dict(pilot=pilot,rival=rival,order=o,map=m,side=side,kit=kit,
                           seed=kw['seed_base']+j,enemy=kw['b_kits'][j],outcome=outcome,ticks=4,tape=tape)


class Check(unittest.TestCase):
    def test_fixtures(self):
        tasks = list(v.fixtures())
        self.assertEqual(v.sha256(v.c.canonical(tasks)).hexdigest(),
                         'cb30db2a2480e77c99a1af21501afb5ef1a2fb119d435ba004dbe8a3ca5e2f1e')
        self.assertEqual(len(tasks),24)
        self.assertEqual(len({x[5] for x in tasks}),12)
        worlds = {}
        for _,_,rival,order,kw,_ in tasks:
            for j,level in enumerate(v.old.maps(kw['seed_base'])):
                scenario = rival,level,kw['b_kits'][j]
                self.assertEqual(worlds.setdefault(kw['seed_base']+j,scenario),scenario)
                self.assertEqual(tuple(kw['a_kits'][j]),v.ORDERS[order])
        self.assertEqual(len(worlds),248)

    def test_window(self):
        game = next(panel())
        row = game['tape'][0]
        x = v.events(game)
        self.assertEqual([x[k] for k in ('rock','multi_pressed','contested','earliest','dash_contested','dash_won')],
                         [1,1,1,1,1,0])
        row[12] = 0
        self.assertEqual(v.events(game)['none'],1)
        row[14] = 1
        x = v.events(game)
        self.assertEqual([x[k] for k in ('dash','contested','earliest','dash_contested','dash_won')],[1,1,0,1,1])
        row[11] = 0
        self.assertEqual(v.events(game)['dash_contested'],0)
        row[14] = 2
        self.assertEqual(v.events(game)['multiple'],1)
        row[7] = -1
        x = v.events(game)
        self.assertEqual((x['unknown'],x['multiple'],x['contested']),(1,0,0))

    def test_scores(self):
        games = list(panel())
        report = v.reconstruct(reversed(games))
        self.assertEqual(report['games'],5952)
        for pilot in v.PILOTS:
            self.assertEqual(report['groups']['all'][pilot]['starts'],2976)
            self.assertEqual(report['groups']['dash2'][pilot]['early_pp'][0],-25)
            self.assertEqual(report['contrasts'][pilot]['dash_won'],[100,0])
            effect,width = report['contrasts'][pilot]['early_pp']
            self.assertEqual(effect,50)
            self.assertAlmostEqual(width,1.96*50/123**.5)
        with self.assertRaises(AssertionError):
            v.reconstruct([games[0]]*2)

    def test_differential(self):
        import kb08_metrics as scoring

        rng = np.random.default_rng(7549)
        games = list(panel())
        for row in games:
            row['outcome'] = rng.choice(tuple(v.OUTCOMES))
            x = row['tape'][0]
            x[1] = rng.integers(16)
            if rng.random()<.16:
                x[6] = -1
            x[9:15] = rng.integers(2,size=6)
        expected = v.reconstruct(reversed(games))
        actual = scoring.score(games)
        v.old.compare(actual,expected)
        actual['contrasts']['mixed']['dash_won'][1] += .01
        with self.assertRaises(AssertionError):
            v.old.compare(actual,expected)

    def test_parity(self):
        models = {key:[key,'side'] for key in v.PILOTS+v.RIVALS}
        rows = [dict(a=models[key],b=models['ordinary'],gate='strided-fp32-exact-v1',steps_per_seat=4,
                     rows=1984,seed=v.BASE+500000+i*1000,device='cpu',max_abs=0.) for i,key in enumerate(models)]
        v.parity(dict(models=models),dict(parity=rows))
        rows[-1]['seed'] += 1
        with self.assertRaises(AssertionError):
            v.parity(dict(models=models),dict(parity=rows))
        self.assertEqual(v.old.BASE,628000000)

    def test_storage(self):
        task = next(v.fixtures())
        tape = np.full((150,248,24),-1,np.int32)
        tape[0] = 0
        tape[0,:,6:9] = task[4]['a_kits'][0]
        tape[0,:,22:] = 65535
        ticks,result = np.full(248,4,np.int32),np.arange(248,dtype=np.int32)%3
        with TemporaryDirectory() as tmp,patch.object(v,'ROOT',Path(tmp)),patch.object(v,'fixtures',lambda:iter([task])):
            path = v.ROOT/(task[0]+'.npz')
            np.savez_compressed(path,tape=tape,ticks=ticks,result=result)
            hashes = {task[0]:v.c.sha(path)}
            games = list(v.records(hashes))
            self.assertEqual(len(games),248)
            self.assertEqual([x['outcome'] for x in games[:3]],['b','a','draw'])
            self.assertEqual(games[0]['map'],v.old.maps(v.BASE)[0])
            with self.assertRaises(AssertionError):
                list(v.records({task[0]:'wrong'}))
            tape[0,0,22] = 1
            np.savez_compressed(path,tape=tape,ticks=ticks,result=result)
            with self.assertRaises(AssertionError):
                list(v.records({task[0]:v.c.sha(path)}))


if __name__=='__main__':
    unittest.main()
