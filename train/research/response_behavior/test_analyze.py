import itertools
import unittest
from analyze import TYPES, singles, defeated, compare, d, timing, SECONDS
from collections import Counter


class Test(unittest.TestCase):
    def test_bounds(self):
        for n in range(1,6):
            seen = {}
            for seq in itertools.combinations_with_replacement(range(8), n):
                buttons = tuple(sum((i >> j)&1 for i in seq) for j in range(3))
                counts = Counter(i.bit_count() for i in seq)
                seen.setdefault((buttons,counts[2]+counts[3]), []).append(counts[1])
            for args, values in seen.items():
                self.assertEqual(singles(*args,n), (min(values),max(values)))
        with self.assertRaises(ValueError):
            singles([3,0,0],1,3)

    def test_role(self):
        a = dict.fromkeys(d.CAUSES,0)
        b = dict(a,opponent=1)
        row = dict(outcome='a', deaths=[a,b], side=1)
        self.assertEqual(defeated(row), 'opponent')
        row['outcome'] = 'b'
        self.assertEqual(defeated(row), 'none')
        a.update(environment=1, other=1)
        self.assertEqual(defeated(row), 'multiple')

    def test_timing(self):
        for sec in SECONDS:
            for w,l in [(0,0),(1,0),(0,1)]:
                self.assertEqual(timing(w,l,60*sec)[f'net{sec}'], (w-l)/2)
                self.assertEqual(timing(w,l,60*sec+1)[f'net{sec}'], 0)
                self.assertEqual(timing(w,l,60*sec+1)[f'tail{sec}'], (w-l)/2)

    def test_map_pairing(self):
        maps = {m:{arm:Counter({"contrib_"+k:0 for k in TYPES},games=1,score=score,contrib_environment=score-.5,
                                  **timing(int(score==1),int(score==0),m*10+1))
                   for arm,score in zip(d.ARMS,(1,.5,m%2))} for m in range(d.MAPS)}
        result = compare(maps,1)['metrics']['score']
        self.assertEqual(result['delta'],.25)
        self.assertAlmostEqual(result['half95'],1.96*.5/(d.MAPS-1)**.5)
        maps[4]['base']['games'] += 1
        with self.assertRaises(ValueError):
            compare(maps,1)


if __name__ == '__main__':
    unittest.main()
