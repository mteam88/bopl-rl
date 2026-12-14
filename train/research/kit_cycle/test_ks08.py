"""KS08 full command, table and reset seed checks before reservation."""
from collections import Counter
import unittest
from unittest.mock import patch

import ks08 as s


class Training(unittest.TestCase):
    def test_assignment(self):
        old, new = s.prior.tables(), s.tables()
        self.assertEqual(list(new), list(s.ARMS))
        for name in ('ordinary', 'mixed'):
            self.assertEqual(new[name], old[name])
        base, varied = new['mixed'], new['coverage']
        self.assertEqual(Counter(tuple(row[:3]) for row in base), Counter(tuple(row[:3]) for row in varied))
        self.assertEqual([row[3:] for row in base], [row[3:] for row in varied])
        diff = [(x, y) for x, y in zip(base, varied, strict=True) if x != y]
        self.assertEqual(len(diff), 33)
        for x, y in diff:
            self.assertIn(tuple(x[:3]), s.ROLL)
            self.assertIn(tuple(y[:3]), s.ROLL)
            self.assertNotIn(tuple(x[3:]), s.COUNTERS)
        for rows, expected in [(base, [22, 23, 21, 27, 22, 22]), (varied, [27, 29, 28, 31, 29, 28])]:
            for order, n in zip(s.ROLL, expected, strict=True):
                enemies = [x[3:] for x in rows if tuple(x[:3]) == order and tuple(x[3:]) not in s.COUNTERS]
                self.assertEqual((len(enemies), len(set(sum(enemies, [])))), (12, n))
        self.assertEqual(s.redistribute(varied), varied)
        varied[0][0] = 0
        self.assertNotEqual(s.tables()['coverage'], varied)

    def test_dispatch(self):
        with s.bind(), s.o.bind(), patch.object(s.t, 'spec', s.spec):
            self.assertEqual(s.t.ENGINE, s.FILE)
            self.assertEqual(s.t.folder(False), s.A/'ks08')
            jobs = s.t.jobs(False)
            self.assertEqual([job['name'] for job in jobs], ['mixed', 'ordinary', 'coverage'])
            for job in jobs:
                argv = job['argv']
                for flag, n in [('seed',156731), ('min-games',688128001), ('opponent-timeout',688128001),
                                ('snapshot-interval',688128001), ('steps',688128000), ('init-weights',s.o.PARENT),
                                ('checkpoint-every',688128000), ('schedule-steps',688128000)]:
                    self.assertEqual(argv[argv.index('--'+flag)+1], str(n))
                cfg = s.t.config(job)
                self.assertEqual(cfg['loadouts']['lineups'], s.tables()[job['name']])
                self.assertEqual(cfg['steps'], 1376256000)
                self.assertEqual(cfg['native']['train']['total_timesteps'], 2064384000)
        self.assertEqual(s.rsp.STEPS, 245760000)
        self.assertEqual(s.o.OUT, s.A/'ks03')

    def test_streams(self):
        seeds = (112679,118931,121529,127813,134927,141619,149021,s.SEED)
        for fn in (lambda seed,i:((seed^i)*747796405+2891336453)%2**32,
                   lambda seed,i:seed^((i*2654435761)&0xffffffff)^0x9e3779b9):
            ids = {fn(seed,i) for seed in seeds for i in range(192)}
            self.assertEqual(len(ids), 192*len(seeds))
            self.assertNotIn(0, ids)


if __name__ == '__main__':
    unittest.main()
