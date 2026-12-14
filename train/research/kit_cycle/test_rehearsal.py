from collections import Counter
from itertools import permutations
import sys
import unittest
from unittest.mock import patch

import rehearsal as r
from rehearsal import o


class Assignment(unittest.TestCase):
    def test_tables(self):
        rows = r.tables()
        self.assertEqual(rows,{k:r.rows(dict(name=k)) for k in ('joint','mixed','ordinary')})
        old = {tuple(sorted(x[3:])) for x in o.rows(dict(name='joint'))}
        film = [list(permutations(x)) for x,_ in o.k.FILM]
        brawl = [list(permutations(x)) for x in r.rsp.pins()['kits']['close-brawl']]
        enemies = Counter()
        def sort(kit):
            return next((i for i,group in enumerate(film+brawl) if kit in group),6)
        orders = Counter()
        groups = Counter()
        control = Counter()
        counters = [x for _,x in o.k.FILM]
        for j,m,a in zip(rows['joint'],rows['mixed'],rows['ordinary'],strict=True):
            self.assertEqual(j[3:],m[3:])
            self.assertEqual(j[3:],a[3:])
            jf,mf,af = map(lambda x:sort(tuple(x[:3])),(j,m,a))
            self.assertLess(jf,2)
            self.assertEqual(af,6)
            if mf<2:
                self.assertEqual(m,j)
            if mf==6:
                self.assertEqual(m,a)
            role = 'target' if mf<2 else 'random' if mf==6 else 'brawl'
            groups[jf,role] += 1
            orders[mf,tuple(m[:3])] += 1
            control[jf,tuple(j[:3])] += 1
            if m[3:] in counters:
                groups[jf,role,counters.index(m[3:])] += 1
                groups[mf,counters.index(m[3:])] += 1
            else:
                e = tuple(sorted(m[3:]))
                self.assertNotIn(e,old)
                enemies[e] += 1
        self.assertEqual((len(enemies),sum(enemies.values())),(192,192))
        for i in range(2):
            self.assertEqual(sorted(control[i,x] for x in film[i]),[21]*4+[22]*2)
            for role,n in [('target',96),('brawl',16),('random',16)]:
                self.assertEqual(groups[i,role],n)
                self.assertEqual([groups[i,role,j] for j in range(2)],[n//8]*2)
            self.assertTrue(all(orders[i,x]==16 for x in film[i]))
        for i,kit in enumerate(brawl,2):
            self.assertEqual([groups[i,j] for j in range(2)],[1,1])
            self.assertEqual(sorted(orders[i,x] for x in kit),[1]*4+[2]*2)

    def test_worker(self):
        with r.bind(),patch.object(o,'spec',r.spec),o.bind(),patch.object(o.t,'spec',r.spec):
            self.assertEqual(o.t.ENGINE,r.FILE)
            self.assertEqual(o.t.folder(False),o.A/'ks05')
            jobs = o.t.jobs(False)
            self.assertEqual([j['name'] for j in jobs],['joint','mixed','ordinary'])
            self.assertEqual(len({x>>8 for x in (112679,118931,121529,127813,r.SEED)}),5)
            for job in jobs:
                self.assertEqual((job['seed'],job['updates']),(134927,10000))
                argv = job['argv']
                for k,v in [('init-weights',o.PARENT),('steps',245760000),('schedule-steps',245760000)]:
                    self.assertEqual(argv[argv.index('--'+k)+1],str(v))
                self.assertEqual(o.t.config(job)['loadouts']['lineups'],r.rows(job))
            with patch.object(sys,'argv',[str(r.FILE),'run','roll','bad','0']):
                with self.assertRaises(ValueError):
                    o.worker()
        self.assertEqual(o.OUT,o.A/'ks03')


if __name__=='__main__':
    unittest.main()
