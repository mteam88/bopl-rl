"""KS09 commands, resolved controls and per-arm live and final diagnostics."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import ks09 as s


class Rates(unittest.TestCase):
    def test_dispatch(self):
        parent = s.o.read(s.prior.OUT/'plan.json')['spec']
        with s.bind(), s.o.bind(), patch.object(s.t, 'spec', s.spec):
            self.assertEqual(s.t.ENGINE, s.FILE)
            self.assertEqual(s.t.folder(False), s.A/'ks09')
            jobs = s.t.jobs(False)
            self.assertEqual([j['name'] for j in jobs], ['mixed', 'ordinary', 'standard'])
            self.assertEqual(s.t.jobs(True), [])
            for job in jobs:
                name = job['name']
                arm = 'mixed' if name == 'standard' else name
                old = next(j for j in parent['trials'] if j['name'] == arm)
                expected = deepcopy(old)
                expected.update(seed=165047, name=name)
                argv = expected['argv']
                for i, value in enumerate(argv):
                    argv[i] = value.replace('/ks08/'+arm+'/', '/ks09/'+name+'/')
                lr = 2e-5 if name == 'standard' else 3e-5
                for flag, value in [('seed',165047), ('learning-rate',lr), ('adam-lr',lr/2)]:
                    argv[argv.index('--'+flag)+1] = str(value)
                self.assertEqual(job, expected)
                cfg = s.t.config(job)
                self.assertEqual(cfg['native']['train']['learning_rate'], lr)
                self.assertEqual(cfg['adam_lr'], lr/2)
                self.assertEqual(cfg['loadouts']['lineups'], parent['tables'][arm])
                self.assertEqual(cfg['native']['train']['total_timesteps'], 2064384000)
        self.assertIs(s.t.jobs, s.BASE_JOBS)
        self.assertIs(s.o.audit.receipt, s.RECEIPT)

    def test_monitor(self):
        sample = s.prior.OUT/'mixed/train/metrics.jsonl'
        with sample.open() as stream:
            row = json.loads(next(stream))
        def metric(*args):
            s.o.audit.metric(row, 0)
            return 'ok'
        with patch.object(s, 'PROGRESS', return_value=metric), patch.object(s, 'RECEIPT', metric), s.bind():
            for name, expected in [('standard',2e-5), ('ordinary',3e-5), ('mixed',3e-5)]:
                job = dict(name=name)
                watch = s.o.dc.audit.progress({}, job, None)
                for check in (lambda: watch(1), lambda: s.o.dc.audit.receipt({}, job, None)):
                    row['learning_rate'] = expected
                    self.assertEqual(check(), 'ok')
                    for changes in [dict(learning_rate=5e-5-expected), dict(kl=float('inf')),
                                    dict(overlap=False), dict(learner_steps=0), dict(pool_opponents=[])]:
                        with patch.dict(row, changes), self.assertRaises(ValueError):
                            check()
        self.assertIs(s.o.audit.progress, s.PROGRESS)

    def test_streams(self):
        seeds = [112679,118931,121529,127813,134927,141619,149021,156731,165047]
        for fn in (lambda seed,i: ((seed^i)*747796405+2891336453)%2**32,
                   lambda seed,i: seed^((i*2654435761)&0xffffffff)^0x9e3779b9):
            ids = {fn(seed,i) for seed in seeds for i in range(192)}
            self.assertEqual(len(ids), 192*len(seeds))
            self.assertNotIn(0, ids)


if __name__ == '__main__':
    unittest.main()
