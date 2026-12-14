"""Independent KB10 fixture, eligibility, prefix and terminal tape tests."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import check_kb10 as v


def sample(kit):
    tape = np.zeros((76,24),np.int32)
    tape[:,6:9] = kit
    tape[:,9:12] = 1
    tape[:,22:] = 65535
    tape[74,1] = 15
    tape[74,12] = 1
    return dict(tape=tape,ticks=304,outcome='draw')


def batch():
    tape = np.full((2700,248,24),-1,np.int32)
    tape[:3] = 0
    tape[:3,:,6:9] = v.opening.ORDERS[0]
    tape[:3,:,22:] = 65535
    tape[0,0,1:3] = [2,1]
    tape[1,0,1] = 2
    tape[1,0,22] = 4
    tape[0,1,1] = 15
    return dict(tape=tape,ticks=np.full(248,9,np.int32),result=np.arange(248,dtype=np.int32)%3)


class Check(unittest.TestCase):
    def test_design(self):
        tasks = list(v.fixtures())
        self.assertEqual(v.sha256(v.c.canonical(tasks)).hexdigest(),
                         '452ea6884cced9d3b900b215cce133c9ddbf5e7bd2c11872f7dded8a6e7bd569')
        self.assertEqual(len(tasks),12)
        self.assertEqual(v.opening.BASE,635000000)
        self.assertEqual(v.opening.PILOTS,('ordinary','mixed'))
        worlds = {}
        for name,pilot,rival,order,kw,_ in tasks:
            self.assertEqual((name,pilot),(f'{rival}_{order}_mixed','mixed'))
            self.assertEqual(kw['a_kits'],[list(v.opening.ORDERS[order])]*124)
            for j,m in enumerate(v.old.maps(kw['seed_base'])):
                cell = rival,m,kw['b_kits'][j]
                self.assertEqual(worlds.setdefault(kw['seed_base']+j,cell),cell)
        self.assertEqual(len(worlds),248)

    def test_trigger_priority(self):
        for kit in v.opening.ORDERS:
            base = sample(kit)
            early = deepcopy(base)
            early['tape'][74,1] = 3
            self.assertEqual(v.validate_pair(base,early,kit),74)
            # Ignore a pressed earlier ability lacking the timer flag.
            if kit[0]!=2:
                base['tape'][74,9] = early['tape'][74,9] = 0
                early['tape'][74,1] = 5
                self.assertEqual(v.validate_pair(base,early,kit),74)
            early['tape'][74,1] = 9
            with self.assertRaises(AssertionError):
                v.validate_pair(base,early,kit)
            for field in (1,2):
                game = sample(kit)
                game['tape'][0,1] = 14
                changed = deepcopy(game)
                changed['tape'][0,1] = field
                if field==2:
                    self.assertEqual(v.validate_pair(game,changed,kit),0)
                else:
                    with self.assertRaises(AssertionError):
                        v.validate_pair(game,changed,kit)

    def test_no_edit(self):
        kit = [20,2,9]
        for t,k,x in [(73,13,1),(74,1,5),(74,1,11),(74,2,1),(74,6,-1),
                      (74,10,0),(74,22,65535-8),(74,22,65535-32)]:
            base = sample(kit)
            base['tape'][t,k] = x
            self.assertEqual(v.validate_pair(base,base,kit),-1)
        base = sample(kit)
        base['tape'][[74,75]] = base['tape'][[75,74]]
        self.assertEqual(v.validate_pair(base,base,kit),-1)
        for change in [dict(outcome='a'),dict(ticks=303),dict(tape=sample(kit)['tape'])]:
            with self.assertRaises(AssertionError):
                v.validate_pair(base,dict(base,**change),kit)

    def test_prefix(self):
        kit = [20,2,9]
        base = sample(kit)
        early = deepcopy(base)
        early['tape'][74,1] = 3
        early['tape'][74,12:22] = 1
        early['tape'][75,:6] = 1
        early['outcome'] = 'b'
        self.assertEqual(v.validate_pair(base,early,kit),74)
        for t,k in [(73,18),*((74,i) for i in (*range(12),22,23))]:
            bad = deepcopy(early)
            bad['tape'][t,k] ^= 1
            with self.assertRaises(AssertionError):
                v.validate_pair(base,bad,kit)

    def test_archive(self):
        fx = next(v.fixtures())
        data = batch()
        data['tape'][0,1,9:12] = 1
        with TemporaryDirectory() as tmp,patch.object(v,'ROOT',Path(tmp)), \
                patch.object(v,'fixtures',lambda:iter([fx])):
            hashes = {}
            for arm in v.ARMS:
                if arm=='early':
                    data['tape'][0,1,1] = 3
                stem = fx[0]+'_'+arm
                path = v.ROOT/(stem+'.npz')
                np.savez_compressed(path,**data)
                hashes[stem] = v.c.sha(path)
            rows = list(v.records(hashes))
            self.assertEqual(len(rows),248)
            self.assertEqual([x['root'] for x in rows],[-1,0]+[-1]*246)
            self.assertEqual([x['base']['outcome'] for x in rows[:3]],['b','a','draw'])
            with self.assertRaises(AssertionError):
                list(v.records(dict(hashes,extra='bad')))
            with self.assertRaises(AssertionError):
                v.read(path,'bad')

    def test_terminal_and_masks(self):
        data = batch()
        for key,idx,value in [('result',0,3),('ticks',0,0),('ticks',0,10801),('ticks',0,10800),
                              ('tape',(1,0,22),65535),('tape',(1,0,23),4),('tape',(3,0,5),0)]:
            array = data[key]
            previous = array[idx]
            array[idx] = value
            with self.assertRaises(AssertionError):
                v.validate_tape(**data)
            array[idx] = previous
        data['ticks'][2] = 10800
        data['tape'][3:,2] = data['tape'][2,2]
        v.validate_tape(**data)
        data['result'][2] = 1
        with self.assertRaises(AssertionError):
            v.validate_tape(**data)


if __name__=='__main__':
    unittest.main()
