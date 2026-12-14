import unittest
from unittest.mock import patch

import scale as s
import scale_counts as audit


class Scale(unittest.TestCase):
    def test_assignments(self):
        before = s.prior.tables()
        rows = s.tables()
        audit.assignments(rows,before)
        for key,slot in [('ordinary',0),('mixed',1),('roll',0),('bow',3)]:
            tab = s.tables()
            tab[key][0][slot] = 99
            with self.assertRaises(AssertionError):
                audit.assignments(tab,before)
        self.assertEqual(s.prior.tables(),before)

    def test_dispatch(self):
        with s.bind(),s.o.bind(),patch.object(s.t,'spec',s.spec):
            self.assertEqual(s.t.ENGINE,s.FILE)
            self.assertEqual(s.t.folder(False),s.A/'ks06')
            jobs = s.t.jobs(False)
            self.assertEqual([j['name'] for j in jobs],list(audit.BUDGET))
            self.assertEqual(s.o.engine.rsp.STEPS,491520000)
            self.assertEqual(s.o.Source().STEPS,491520000)
            for job in jobs:
                argv = job['argv']
                n = audit.BUDGET[job['name']]*24576
                for field,value in [('steps',n),('checkpoint-every',n),('init-weights',s.o.PARENT),
                                    ('schedule-steps',491520000),('seed',141619),('snapshot-interval',491520001),
                                    ('opponent-timeout',491520001),('min-games',491520001)]:
                    self.assertEqual(argv[argv.index('--'+field)+1],str(value))
                cfg = s.t.config(job)
                self.assertEqual(cfg['loadouts']['lineups'],s.tables()[job['name']])
                self.assertEqual(cfg['fixes']['schedule_steps'],491520000)
                self.assertEqual(cfg['native']['train']['total_timesteps'],3*n)
                self.assertLess(3*n,2**31)
        self.assertEqual(s.rsp.STEPS,245760000)
        self.assertEqual(s.o.OUT,s.A/'ks03')

    def test_seed_streams(self):
        for fn in (lambda seed,i:seed^i,lambda seed,i:seed^((i*2654435761)&0xffffffff)^0x9e3779b9):
            seeds = (112679,118931,121529,127813,134927,s.SEED)
            ids = {fn(seed,i) for seed in seeds for i in range(192)}
            self.assertEqual(len(ids),len(seeds)*192)
            self.assertNotIn(0,ids)


if __name__=='__main__':
    unittest.main()
