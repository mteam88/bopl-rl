from collections import Counter
from itertools import product, combinations, islice
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

import deals as d

MAPS = json.loads(Path('native/data/map-sets.json').read_bytes())['training-111']
SEED = 123456  # CPU fixtures only, not a proposed training seed


class Test(unittest.TestCase):
    def test_tables(self):
        pair, labels = d.tables(SEED)
        self.assertEqual(Counter(labels), Counter({None:128, **{(s,k):16 for s,k in product(range(2),range(4))}}))
        family = d.pins()['kits']['close-brawl']
        for w,g,label in zip(pair['W'],pair['GF'],labels,strict=True):
            self.assertTrue(set(w+g) <= set(d.IDS))
            expect = w.copy()
            if label:
                s,k = label
                expect[3*s:3*s+3] = family[k]
            self.assertEqual(g, expect)

    def test_rows(self):
        import sys
        import numpy as np
        from unittest.mock import patch, MagicMock
        sys.path.insert(0, str(Path('train').resolve()))
        from native_vector import NativeVector
        with patch('native_vector.C.CDLL', return_value=MagicMock()), patch('native_vector.counters.bind'):
            v = NativeVector(d,128,4,4)
        layout = np.zeros((128,22), dtype=np.int32)
        layout[:,[0,1,2,3,5]] = v.expected_layout()
        installed = v.permutation(layout)
        self.assertEqual(installed.tolist(),[s for i in range(128) for s in d.slots(i) if s >= 0])

    def test_native(self):
        with TemporaryDirectory() as tmp:
            exe = Path(tmp)/'oracle'
            subprocess.run(['cc','-O2','-Itrain','-Isim/abi',Path(__file__).with_name('draw.c'),'-lm','-o',exe],
                           check=True,timeout=30)
            n = 128
            for seed in (SEED,SEED+256):
                for rows in d.tables(seed)[0].values():
                    args = [seed,n,*MAPS,*sum(rows,[])]
                    raw = subprocess.check_output([exe],input=' '.join(map(str,args)).encode(),timeout=15)
                    expected = ((w,m,s,*rows[r]) for i in range(128)
                                for w,m,r,s in islice(d.draw(seed,i,MAPS),n))
                    for a,b in zip(struct.iter_unpack('=9I',raw),expected,strict=True):
                        self.assertEqual(a,b)

    def test_bounds_exhaustive(self):
        for hist in range(2):
            roles = set(d.exposure(x,hist,s) for x,s in product([None,(0,3)],range(2)))
            for k in range(5):
                for deals in product(roles,repeat=k+1):
                    possibilities = []
                    for resets in combinations(range(1,5),k):
                        counts = Counter(sum(t >= r for r in resets) for t in range(4))
                        possibilities.append([sum(counts[j]*v for j,v in enumerate(col)) for col in zip(*deals)])
                    self.assertEqual(list(d.bounds(deals,4)),[(min(v),max(v)) for v in zip(*possibilities)])

    def test_trace(self):
        def replay(arm, mutate=None):
            audit = d.Audit(SEED,arm,MAPS,3)
            self.assertRaises(ValueError,audit.finish,[])
            maps = Counter()
            for n,ordinal in enumerate((2,2,5,6)):
                lay, slots, pins = [], [], []
                for i in range(128):
                    draws = list(islice(d.draw(SEED,i,MAPS),ordinal))
                    _,m,r,s = draws[-1]
                    bank = (i//2)%4 if i%2 else -1
                    lay.append([5 if i%2 else 2,2,4*(i%2),bank+1,s,bank,ordinal,n*128,*d.slots(i)])
                    slots.append(list(audit.rows[r]))
                    pins.append([m,0,0,0])
                    if n:
                        maps.update(str(x[1]) for x in draws[prev-1:ordinal-1])
                prev = ordinal
                if n == 2 and mutate:
                    group,col = mutate
                    (lay,slots,pins)[group][3][col] += 1
                counts = dict(learner_steps=n*24576,game_steps=n*32768,opponent_game_decisions=n*8192,
                              matches=maps.total(),map_matches=dict(maps))
                audit.observe(lay,slots,pins,counts)
            self.assertRaises(ValueError,audit.finish,[64,64,64,63])
            return audit.finish([64]*4)
        result = replay('GF')
        self.assertEqual(result,replay('W'))
        self.assertEqual(result['matches'],512)
        self.assertEqual(sum(m*n for b,s,r,m,n in result['completed']),256)
        for group,size in [('historical',8192),('self',16384)]:
            lo,hi = map(sum,zip(*result['learner_bounds'][group].values()))
            self.assertTrue(lo <= 3*size <= hi)
        for group,cols in enumerate((22,6,4)):
            for col in range(cols):
                self.assertRaises(ValueError,replay,'GF',(group,col))


if __name__ == '__main__':
    unittest.main()
