"""Synthetic fixtures only. No simulator or real training files."""
from itertools import permutations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import rehearsal_counts as r


def tables():
    broad = [2,2,2]
    film = []
    for name in ('roll','bow'):
        orders = list(permutations(r.KITS[name][0]))
        film.extend(list(orders[i%6]) for i in range(96))
    brawl = [list(x) for kit in r.KITS['brawl'] for x in list(permutations(kit))+[kit]*2]
    arms = dict(joint=film+film[:32]+film[-32:],mixed=film+brawl+[broad]*32,ordinary=[broad]*256)
    return {key:[x+[3,2,10] for x in arm] for key,arm in arms.items()}


def save(path,record):
    path.write_text(json.dumps(record,sort_keys=True,separators=(',',':'))+'\n')
    return r.deals.sha(path)


def fixture(folder):
    jobs = [dict(name=name,seed=r.SEED,updates=r.UPDATES) for name in r.QUOTA]
    spec = dict(protocol='KS05',trials=jobs,tables=tables(),proposal=dict(parent={}))
    receipts = {}
    for job in jobs:
        name = job['name']
        root = folder/name
        checkpoints = root/'train/checkpoints'
        checkpoints.mkdir(parents=True)
        rec = receipts[name] = dict(job,learner_steps=24576*r.UPDATES)
        for key,n in [('initial',0),('endpoint',2*rec['learner_steps'])]:
            path = checkpoints/f'policy-{n:09d}.bin'
            path.write_text('parent' if n==0 else name)
            rec[key] = dict(sha256=r.deals.sha(path),metadata_sha256=save(path.with_suffix('.bin.json'),{}))
        rec['path'] = str(path)
        spec['proposal']['parent'] = rec['initial']
        table = np.array(spec['tables'][name])
        np.savetxt(root/'lineups.txt',table,fmt='%d',delimiter=',')
        save(root/'train/config.json',dict(training_maps=list(range(111))))
        history = np.zeros((r.UPDATES+1,192,32),dtype='<i4')
        tally = np.zeros((2,256,2),int)
        index = [1,1,3,4,7]
        for w in range(192):
            stream = list(r.deals.stream(w,r.SEED,8))
            for i,j in enumerate(index):
                level,row,seat = stream[j]
                frame = history[i,w]
                frame[4],frame[6],frame[7],frame[28] = seat,j+1,i*128,level
                frame[22:28] = np.roll(table[row],seat*3)
            for j in range(1,7):
                _,row,seat = stream[j]
                tally[int(j not in index),row,seat] += 1
        history.tofile(root/'deals.bin')
        save(root/'witness.json',dict(exposure=dict(boundary_witnessed=tally[0].tolist(),
                                                     reconstruction_only=tally[1].tolist())))
        rec['matches'] = int(tally.sum())
        rec['outputs'] = {f:r.deals.sha(root/f) for f in ('deals.bin','train/config.json','lineups.txt','witness.json')}
    pin = r.sha256((json.dumps(spec,sort_keys=True,separators=(',',':'))+'\n').encode()).hexdigest()
    allocation = save(folder/'plan.json',dict(spec=spec,pin=pin))
    records = {k:save(folder/k/'receipt.json',dict(v,pin=pin)) for k,v in receipts.items()}
    seal = save(folder/'complete.json',dict(allocation=allocation,records=records))
    return pin,seal


class Exposure(unittest.TestCase):
    def test_intervals(self):
        rng = np.random.default_rng(555)
        for _ in range(100):
            idx = 1+np.r_[0,rng.integers(0,5,20).cumsum()]
            labels = rng.choice(list(r.KITS),size=idx[-1]+1)
            intervals = [set(labels[i:j+1]) for i,j in zip(idx[:-1],idx[1:],strict=True)]
            want = [[128*intervals.count({k}),128*sum(k in s for s in intervals)] for k in r.KITS]
            np.testing.assert_array_equal(r.bounds(labels,idx),want)
        # The reset at the last boundary can be unused.
        np.testing.assert_array_equal(r.bounds(np.array(['roll','bow']),np.array([0,1])),
                                      [[0,128],[0,128],[0,0],[0,0]])

    def test_tables(self):
        r.assignments(tables())
        for i,row in [(0,[2,2,2]),(193,[9,20,2]),(224,[2,9,37])]:
            changed = tables()
            changed['mixed'][i][:3] = row
            with self.assertRaises(AssertionError):
                r.assignments(changed)
        changed = tables()
        changed['ordinary'][0][-1] = 2
        with self.assertRaises(AssertionError):
            r.assignments(changed)

    def test_sealed(self):
        with TemporaryDirectory() as temp,patch.object(r,'ROOT',Path(temp)),patch.object(r,'UPDATES',4):
            pin,seal = fixture(r.ROOT)
            for p,s in [('bad',seal),(pin,'bad')]:
                with self.assertRaises(AssertionError):
                    r.main(p,s)
            result = r.main(pin,seal)['arms']
            for arm in result.values():
                self.assertEqual((arm['games'],arm['witnessed'],arm['inferred']),(1152,576,576))
            other = result['ordinary']['families']['other']
            self.assertEqual(other['decision_bounds'],dict(min=98304,max=98304))
            self.assertEqual(result['joint']['families']['brawl']['games'],0)
            self.assertEqual(result['mixed']['families']['other']['rows'],32)
            self.assertGreater(result['mixed']['families']['brawl']['witnessed'],0)
            for item in ('train/checkpoints/policy-000196608.bin.json','receipt.json','deals.bin'):
                path = r.ROOT/'joint'/item
                before = path.read_bytes()
                path.write_bytes(before+b' ')
                with self.assertRaises(AssertionError):
                    r.main(pin,seal)
                path.write_bytes(before)


if __name__=='__main__':
    unittest.main()
