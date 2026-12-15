"""Synthetic task, ordering, event and paired-map checks for KB13."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import check_kb13 as v


def panel():
    # On odd maps mixed switches from loss to win against the exact counter.
    for _,pilot,rival,o,kw,_ in v.fixtures():
        for j,m in enumerate(v.old.maps(kw['seed_base'])):
            kit,enemy = kw['a_kits'][j],kw['b_kits'][j]
            for side in (0,1):
                tape = np.zeros((3,24),np.int32)
                tape[:,6:9] = kit
                tape[:,9:12] = 1
                tape[:,1] = [1,15,14]
                tape[2,12] = 1
                outcome = 'draw'
                if m%2 and pilot == 'mixed':
                    outcome = 'a' if tuple(enemy) == v.COUNTER else 'b'
                yield dict(pilot=pilot,rival=rival,order=o,map=m,side=side,kit=kit,
                           seed=kw['seed_base']+j,enemy=enemy,outcome=outcome,ticks=12,tape=tape)


class Check(unittest.TestCase):
    def test_fixtures(self):
        tasks = list(v.fixtures())
        self.assertEqual(v.sha256(v.c.canonical(tasks)).hexdigest(),v.SCHEDULE)
        self.assertEqual(len(tasks),72)
        self.assertEqual(len({x[5] for x in tasks}),24)
        worlds = {}
        for name,_,rival,order,kw,_ in tasks:
            self.assertEqual((kw['delay_a'], kw['delay_b'], kw['n_slots']), (0,0,248))
            for j,level in enumerate(v.old.maps(kw['seed_base'])):
                seed = kw['seed_base']+j
                scenario = rival,level
                self.assertEqual(worlds.setdefault(seed,scenario),scenario)
                self.assertEqual(tuple(kw['a_kits'][j]),v.ORDERS[order])
                self.assertEqual(tuple(kw['b_kits'][j]) == v.COUNTER, '_counter_' in name)
        self.assertEqual(len(worlds),248)

    def test_window(self):
        game = next(panel())
        tape = game['tape']
        expected = ['request','request_multi','request_blank','roll','earliest','multi_pressed',
                    'contested','roll_contested','roll_won','roll_before_rival','draws']
        self.assertEqual(v.events(game),Counter(expected))
        for t in (0,1,2):
            tape[t,17] = 1
            self.assertEqual(v.events(game)['roll_before_rival'],0)
            tape[t,17] = 0
        tape[1,1] = 1
        self.assertEqual(v.events(game)['request_blank'],0)
        tape[2,9] = 0
        self.assertEqual(v.events(game)['roll_contested'],0)
        tape[2,12] = 2
        self.assertEqual(v.events(game)['multiple'],1)
        tape[2,7] = -1
        self.assertEqual(v.events(game)['unknown'],1)
        tape[2,12] = 0
        tape[2,1] = 1
        self.assertEqual(v.events(game),Counter(['none','draws']))

    def test_scores(self):
        games = list(panel())
        report = v.reconstruct(reversed(games))
        self.assertEqual(report['games'],17856)
        self.assertEqual(len(report['groups']),22)
        self.assertEqual(len(report['interactions_pp']),11)
        for label,n in [('all',2976),('order3',496),('dc',1488),('seat1',1488)]:
            for condition,mean in [('random',-25),('counter',25)]:
                row = report['groups'][condition+'/'+label]
                self.assertEqual(row['starts'],n)
                self.assertEqual(row['deltas_pp']['mixed-blend']['early_pp'][0],mean)
                self.assertEqual(row['pilots']['ordinary']['request_blank'],n)
            effect,width = report['interactions_pp'][label]['mixed-blend']['early_pp']
            self.assertEqual(effect,50)
            self.assertAlmostEqual(width,1.96*50/123**.5)
        with self.assertRaises(AssertionError):
            v.reconstruct(games[:-1])
        with self.assertRaises(AssertionError):
            v.reconstruct([games[0]]*2)
        for bad in [dict(seed=0),dict(enemy=[3,2,10]),dict(enemy=[2,3,10]),dict(enemy=[1,1,1])]:
            with patch.dict(games[0],bad),self.assertRaises(AssertionError):
                v.reconstruct(games)

    def test_differential(self):
        import kb13_metrics as scoring
        rng = np.random.default_rng(7549)
        games = list(panel())
        for row in games:
            row['outcome'] = rng.choice(('a','b','draw'))
            x = row['tape']
            x[:,1] = rng.integers(16,size=3)
            if rng.random()<.16:
                x[:,6] = -1
            x[:,9:12] = rng.integers(2,size=(3,3))
            x[:,12:15] = rng.random((3,3))<.18
            x[:,17:20] = rng.random((3,3))<.13
        expected = v.reconstruct(reversed(games))
        actual = scoring.score(games)
        v.old.compare(actual,expected)
        actual['interactions_pp']['dc']['mixed-blend']['roll_won'][1] += .01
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


if __name__ == '__main__':
    unittest.main()
