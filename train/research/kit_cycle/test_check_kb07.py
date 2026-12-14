"""Synthetic coverage for the independent KB07 release-angle reader."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import check_kb07 as v
from test_check_kb06 import short_batch


def sample(kit):
    tape = np.zeros((151,24),np.int32)
    tape[:,6:9] = kit
    bow = kit.index(4)
    tape[148,12+bow] = 1
    tape[148,1] = 1 | (2<<bow)
    tape[149,0] = 23
    return dict(tape=tape,active=np.zeros(150,np.int8),target=np.full(150,255,np.int32))


class Check(unittest.TestCase):
    def test_assignment(self):
        tasks = list(v.fixtures())
        self.assertEqual(v.sha256(v.c.canonical(tasks)).hexdigest(),
                         '43a5405b737c7d6eb0633fcd7fe8fa639bd723cbc2d4db8328637310a2fcb43e')
        self.assertEqual(v.prior.BASE,633000000)
        self.assertEqual({t[4]['seed_base'] for t in tasks},{634000000,634001000})
        self.assertEqual(len(tasks),12)

    def test_first_activation(self):
        for kit in v.c.ORDERS['bow']:
            x = sample(kit)
            bow = kit.index(4)
            self.assertEqual(v.trigger(**x,kit=kit),149)
            self.assertEqual(v.trigger(x['tape'][:149],x['active'],x['target'],kit),-1)
            for key,idx,value in [('active',148,-1),('active',149,-1),('target',149,0),('target',149,23),
                                  ('tape',(148,6),-1),('tape',(149,7),-1),('tape',(148,2),1),
                                  ('tape',(148,1),1),('tape',(149,1),2<<bow),
                                  ('tape',(148,12+kit.index(26)),1),('tape',(0,12+bow),1),
                                  ('tape',(148,12+bow),2)]:
                y = deepcopy(x)
                y[key][idx] = value
                self.assertEqual(v.trigger(**y,kit=kit),-1)
            # A different ability used earlier does not consume the opportunity.
            x['tape'][0,12+kit.index(26)] = 1
            x['tape'][149,12:22] = 3
            self.assertEqual(v.trigger(**x,kit=kit),149)
            x['tape'][148,12:15] = 0
            self.assertEqual(v.trigger(**x,kit=kit),-1)

    def test_prefix(self):
        base = dict(sample([26,37,4]),ticks=602,outcome='b')
        add = deepcopy(base)
        add['tape'][149,0] = 255
        add['tape'][149,12:22] = 1
        add['tape'][150] = 0
        add['outcome'] = 'a'
        v.validate_branch(base,add,149)
        for t,j in [(148,16),*((149,k) for k in (*range(12),22,23))]:
            bad = deepcopy(add)
            bad['tape'][t,j] ^= 1
            with self.assertRaises(AssertionError):
                v.validate_branch(base,bad,149)
        for key in ('target','active'):
            for t in (148,149):
                bad = deepcopy(add)
                bad[key][t] ^= 1
                with self.assertRaises(AssertionError):
                    v.validate_branch(base,bad,149)
                with self.assertRaises(AssertionError):
                    v.validate_branch(add,bad,-1)
        v.validate_branch(base,deepcopy(base),-1)
        for change in [dict(outcome='draw'),dict(ticks=601),dict(tape=add['tape'])]:
            with self.assertRaises(AssertionError):
                v.validate_branch(base,dict(base,**change),-1)

    def test_archive(self):
        task = next(v.fixtures())
        kit = task[4]['a_kits'][0]
        batch = short_batch(kit)
        batch['target'] = np.full((150,248),-1,np.int32)
        batch['target'][:3] = 0
        batch['target'][1,1] = 127
        batch['tape'][0,1,1] = 2
        batch['tape'][0,1,12] = 1
        batch['tape'][1,1,22] = 0x3333
        with TemporaryDirectory() as tmp,patch.object(v,'ROOT',Path(tmp)), \
                patch.object(v,'fixtures',lambda:iter([task])):
            hashes = {}
            for arm in v.ARMS:
                stem = task[0]+'_'+arm
                path = v.ROOT/(stem+'.npz')
                if arm=='add':
                    batch['tape'][1,1,0] = 127
                np.savez_compressed(path,**batch)
                hashes[stem] = v.c.sha(path)
            rows = list(v.records(hashes))
            self.assertEqual(len(rows),248)
            self.assertEqual([(i,r['root']) for i,r in enumerate(rows) if r['root']>=0],[(1,1)])
            with self.assertRaises(AssertionError):
                list(v.records(dict(hashes,extra='bad')))
            with self.assertRaises(AssertionError):
                v.read(path,'bad',kit)
        for t,value in [(1,-1),(2,256),(3,0)]:
            target = batch['target'].copy()
            target[t,0] = value
            with self.assertRaises(AssertionError):
                v.validate_target(target,batch['ticks'])
        with self.assertRaises(AssertionError):
            v.validate_target(batch['target'].astype(np.int16),batch['ticks'])


if __name__=='__main__':
    unittest.main()
