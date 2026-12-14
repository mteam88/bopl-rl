import unittest
import numpy as np

import screen as s
import train_cycle as t


class CycleTests(unittest.TestCase):
    def test_paired_training(self):
        film,brawl,ordinary = t.jobs(False)
        self.assertEqual(film['updates']+brawl['updates'],ordinary['updates'])
        tables = [t.rows(j) for j in (film,brawl,ordinary)]
        for a,b,c in zip(*tables,strict=True):
            self.assertEqual(a[3:],c[3:])
            self.assertEqual(b[3:],c[3:])
            self.assertIn(a[:3],s.r.FILM)
            self.assertIn(b[:3],s.r.BRAWL)
        # Sampling with replacement. Check the frozen draw, including its repeat.
        self.assertEqual(len(set(tuple(row[:3]) for row in tables[-1])),255)

    def test_order(self):
        for opts in [s.r.batch(616000000,144),s.r.batch(616002000,256)]:
            rows = s.h.schedule(opts)
            for route,sl in s.r.SLICES.items():
                for row in rows[sl]:
                    k = row['a_kit']
                    expected = 'film' if k in s.r.FILM else 'brawl' if k in s.r.BRAWL else 'parent'
                    self.assertEqual(route,expected)
        self.assertEqual(len(list(s.scenarios())),26)
        for name,t,a,c,kw in s.scenarios():
            for k in kw['a_kits']:
                if t=='rotate':
                    self.assertNotIn(k,s.r.BRAWL+s.r.FILM)
                    self.assertIn(sorted(k),list(map(sorted,s.r.BRAWL+s.r.FILM)))
                if t=='other':
                    self.assertNotIn(sorted(k),list(map(sorted,s.r.BRAWL+s.r.FILM)))

    def test_joint_prefix(self):
        a = np.zeros((4,2,8),dtype=np.int16)
        a[1,0,3] = 1
        b = a.copy()
        b[2,0,5] = 1
        check = lambda:list(s.b.validate(a,b,[4,4],[3,4]))
        self.assertEqual(check(),[1,-1])
        b[1,0,5] = 1
        with self.assertRaises(ValueError):
            check()
        b[1,0,5] = 0
        b[2,1,4] = 1
        with self.assertRaises(ValueError):
            check()

    def test_paired_sign(self):
        rows = {t:{} for t in s.TRACKS}
        for _,t,a,c,kw in s.scenarios():
            rows[t][a] = [dict(x,b=c,outcome='a' if a=='new' else 'draw',ticks=4,
                               draw_kind=None if a=='new' else 'both-dead') for x in s.h.schedule(kw)]
        result = s.summarize(rows)
        self.assertEqual(result['pooled']['new']['deltas']['prior'],[50.,0.])
        self.assertEqual(result['pooled']['prior']['deltas']['new'],[-50.,0.])
        rows['rotate']['new'][0]['seed'] += 1
        with self.assertRaises(ValueError):
            s.summarize(rows)


if __name__=='__main__':
    unittest.main()
