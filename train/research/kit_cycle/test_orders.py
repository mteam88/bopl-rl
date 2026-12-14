from collections import Counter
from itertools import permutations
import unittest
import orders as o


class TestAssignment(unittest.TestCase):
    def test_coverage(self):
        with o.bind():
            jobs = o.t.jobs(False)
            self.assertEqual([j['updates'] for j in jobs],[1500,1500,3000,3000])
            self.assertEqual(o.t.jobs(True),[])
            tables = [o.rows(j) for j in jobs]
            self.assertTrue(all(len(tab)==256 for tab in tables))
            for job in jobs:
                argv = job['argv']
                self.assertEqual(argv[argv.index('--init-weights')+1],str(o.PARENT))
                self.assertEqual(int(argv[argv.index('--steps')+1]),job['updates']*24576)
                self.assertEqual(o.t.config(job)['init_weights'],o.IDENTITY)
        for a,b,j,x in zip(*tables,strict=True):
            self.assertEqual(a[3:],b[3:])
            self.assertEqual(a[3:],j[3:])
            self.assertEqual(a[3:],x[3:])
            self.assertIn(j,[a,b])
        for tab,kit in zip(tables[:2],[(16,28,14),(4,37,26)]):
            total = Counter(tuple(x[:3]) for x in tab)
            self.assertEqual(set(total),set(permutations(kit)))
            self.assertEqual(set(total.values()),{42,44})
            for enemy in [[3,2,10],[4,2,30]]:
                cnt = Counter(tuple(x[:3]) for x in tab if x[3:]==enemy)
                self.assertEqual(set(cnt),set(total))
                self.assertEqual(set(cnt.values()),{4,6})
            self.assertEqual(Counter(tuple(x) for x in tab),
                             Counter(tuple(x) for x in tables[2]*2 if sorted(x[:3])==sorted(kit)))


if __name__=='__main__':
    unittest.main()
