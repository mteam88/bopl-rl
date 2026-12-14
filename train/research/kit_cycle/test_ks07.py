"""Pre-reservation checks of KS07 assignment, command, dispatch and design."""
from collections import Counter
from itertools import permutations
import unittest
from unittest.mock import patch

import ks07 as s


class Training(unittest.TestCase):
    def test_tables(self):
        original = s.scale.tables()
        rows = s.tables()
        self.assertEqual(s.scale.tables(),original)
        for name in ('mixed','ordinary'):
            self.assertEqual(rows[name],original[name])
        changes = [i for i,(x,y) in enumerate(zip(rows['mixed'],rows['targeted'],strict=True)) if x!=y]
        self.assertEqual(changes,[5,9,16,17,19,28,30,32,36,38,39,40,41,46,55,65,66,67,71,77,79,104,127,190])
        self.assertEqual(len({tuple(tuple(x[3:]) for x in tab) for tab in rows.values()}),1)
        counts = Counter(tuple(x[:3]) for x in rows['targeted'])
        for (kit,_),expected in zip(s.o.k.FILM,([12]*6,[16]*3+[24]*3),strict=True):
            self.assertEqual([counts[x] for x in permutations(kit)],expected)

    def test_dispatch(self):
        before = s.t.config
        with s.bind(),s.o.bind(),patch.object(s.t,'spec',s.spec):
            self.assertIs(s.t.ENGINE,s.FILE)
            self.assertEqual(s.t.folder(False),s.A/'ks07')
            self.assertEqual(s.o.Source().STEPS,688128000)
            jobs = s.t.jobs(False)
            self.assertEqual([job['name'] for job in jobs],['mixed','ordinary','targeted'])
            for job in jobs:
                argv = job['argv']
                for flag,n in [('seed',149021),('min-games',688128001),('opponent-timeout',688128001),
                               ('snapshot-interval',688128001),('steps',688128000),('init-weights',s.o.PARENT),
                               ('checkpoint-every',688128000),('schedule-steps',688128000)]:
                    self.assertEqual(argv[argv.index('--'+flag)+1],str(n))
                cfg = s.t.config(job)
                self.assertEqual(cfg['loadouts']['lineups'],s.tables()[job['name']])
                self.assertEqual(cfg['steps'],1376256000)
                self.assertEqual(cfg['native']['train']['total_timesteps'],2064384000)
                self.assertLess(3*cfg['learner_steps'],2**31)
        self.assertIs(s.t.config,before)
        self.assertEqual(s.rsp.STEPS,245760000)
        self.assertEqual(s.o.OUT,s.A/'ks03')

    def test_seed_streams(self):
        seeds = (112679,118931,121529,127813,134927,141619,s.SEED)
        for fn in (lambda seed,i:((seed^i)*747796405+2891336453)%2**32,
                   lambda seed,i:seed^((i*2654435761)&0xffffffff)^0x9e3779b9):
            ids = {fn(seed,i) for seed in seeds for i in range(192)}
            self.assertEqual(len(ids),192*len(seeds))
            self.assertNotIn(0,ids)


if __name__=='__main__':
    unittest.main()
