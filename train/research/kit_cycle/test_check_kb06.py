"""KB06 fixture, support, action integrity and score checks on invented data."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import check_kb06 as v


def sample(kit):
    tape = np.zeros((151,24),np.int32)
    tape[:,6:9] = kit
    tape[:,9:12] = 1
    tape[:,22:] = 65535
    tape[74,12+kit.index(26)] = 1
    tape[149,1] = 15^(2<<kit.index(4))
    active = np.ones(150,np.int8)
    active[149] = 0
    return tape,active


def short_batch(kit):
    tape = np.full((2700,248,24),-1,np.int32)
    tape[:3] = 0
    tape[:3,:,6:9] = kit
    tape[:3,:,22:] = 65535
    tape[0,0,1:3] = [2,1]
    tape[1,0,1] = 2
    tape[1,0,22] = 4
    tape[2,0,22] = 0x3333
    active = np.full((150,248),-1,np.int8)
    active[:3] = 0
    return dict(tape=tape,ticks=np.full(248,9,np.int32),result=np.arange(248,dtype=np.int32)%3,
                active=active)


class Check(unittest.TestCase):
    def test_design(self):
        tasks = list(v.fixtures())
        self.assertEqual(v.sha256(v.c.canonical(tasks)).hexdigest(),
                         '423489ba1d0ea03a40d890e1e4147479e4ecca4c92d732a06f761e309f19d242')
        self.assertEqual(len(tasks),12)
        banned = v.exclusions()
        worlds,counters = {},set()
        for name,pilot,rival,order,kw,_ in tasks:
            self.assertEqual((name,pilot),(f'{rival}_{order}_student','student'))
            self.assertEqual(kw['a_kits'],[list(v.c.ORDERS['bow'][order])]*124)
            self.assertEqual(kw['b_kits'].count([4,2,30]),31)
            for j,level in enumerate(v.old.maps(kw['seed_base'])):
                b = kw['b_kits'][j]
                cell = rival,level,b
                self.assertEqual(worlds.setdefault(kw['seed_base']+j,cell),cell)
                if b==[4,2,30]:
                    counters.add(level)
                else:
                    self.assertNotIn(tuple(sorted(b)),banned)
        self.assertEqual((len(worlds),len(counters)),(248,62))

    def test_trigger(self):
        for kit in v.c.ORDERS['bow']:
            a,active = sample(kit)
            slot = kit.index(4)
            self.assertEqual(v.trigger(a,active,kit),149)
            self.assertEqual(v.trigger(a[:149],active,kit),-1)
            for t,k,val in [(74,6,-1),(73,12+slot,1),(74,12+slot,1),(74,12+kit.index(26),2),
                            (75,6,-1),(149,7,-1),(149,9+slot,0),(149,1,15),(149,2,4),
                            (149,22,32767)]:
                b = a.copy()
                b[t,k] = val
                self.assertEqual(v.trigger(b,active,kit),-1)
            for value in (-1,0):
                flags = active.copy()
                flags[75] = value
                a[75,22] = 1
                self.assertEqual(v.trigger(a,flags,kit),-1)
            a[75,22] = 65535
            self.assertEqual(v.trigger(a,flags,kit),75)
            a[75] = a[74]
            a[74,12:15] = 0
            self.assertEqual(v.trigger(a,active,kit),-1)

    def test_prefix(self):
        kit = [26,37,4]
        tape,flags = sample(kit)
        base = dict(tape=tape,active=flags,ticks=601,outcome='a')
        add = deepcopy(base)
        add['tape'][149,1] = 15
        add['tape'][149,12:22] = 1
        add['tape'][150] = 0
        add['outcome'] = 'b'
        v.validate_branch(base,add,149,kit)
        for t,k in [(148,17),*((149,i) for i in (*range(12),22,23))]:
            bad = deepcopy(add)
            bad['tape'][t,k] ^= 1
            with self.assertRaises(AssertionError):
                v.validate_branch(base,bad,149,kit)
        altered = flags.copy()
        altered[149] = 1
        with self.assertRaises(AssertionError):
            v.validate_branch(base,dict(add,active=altered),149,kit)
        for change in [dict(active=altered),dict(outcome='draw'),dict(ticks=600),dict(tape=add['tape'])]:
            with self.assertRaises(AssertionError):
                v.validate_branch(base,dict(base,**change),-1,kit)

    def test_archive(self):
        fx = next(v.fixtures())
        kit = fx[4]['a_kits'][0]
        batch = short_batch(kit)
        with TemporaryDirectory() as tmp,patch.object(v,'ROOT',Path(tmp)), \
                patch.object(v,'fixtures',lambda:iter([fx])):
            hashes = {}
            for arm in v.ARMS:
                stem = fx[0]+'_'+arm
                path = v.ROOT/(stem+'.npz')
                np.savez_compressed(path,**batch)
                hashes[stem] = v.c.sha(path)
            rows = list(v.records(hashes))
            self.assertEqual(len(rows),248)
            self.assertEqual({x['root'] for x in rows},{-1})
            self.assertEqual([x['base']['outcome'] for x in rows[:3]],['b','a','draw'])
            with self.assertRaises(AssertionError):
                list(v.records(dict(hashes,extra='bad')))
            with self.assertRaises(AssertionError):
                v.read(path,'bad',kit)
        for key,idx,value in [('result',0,3),('ticks',0,0),('ticks',0,10801),('ticks',0,10800),
                              ('tape',(1,0,22),65535),('tape',(2,0,22),65535),('tape',(3,0,5),0),
                              ('active',(0,0),2),('active',(3,0),0)]:
            array = batch[key]
            previous = array[idx]
            array[idx] = value
            with self.assertRaises(AssertionError):
                v.validate_tape(**batch,kit=kit)
            array[idx] = previous

    def test_differential(self):
        from test_kb06_metrics import panel
        from kb06_metrics import score
        got = v.reconstruct(reversed(list(panel())))
        v.old.compare(score(panel()),got)
        self.assertEqual(got['groups']['all']['delta_pp'][0],12.5)
        self.assertAlmostEqual(got['groups']['all']['delta_pp'][1],1.96*12.5/123**.5)
        with self.assertRaises(AssertionError):
            v.reconstruct([next(panel())]*2)
        with self.assertRaises(AssertionError):
            v.reconstruct([next(panel())])


if __name__=='__main__':
    unittest.main()
