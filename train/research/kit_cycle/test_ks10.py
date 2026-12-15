"""Closed KS09 inputs, actual KS10 dispatch and synthetic closure. No reservation."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import ks10 as s
import ks10_counts as c
from test_ks09_counts import telemetry


class Defenders(unittest.TestCase):
    def test_dispatch(self):
        base, template = c.baseline()
        standard = next(j for j in base['trials'] if j['name'] == 'standard')
        with s.bind(), s.o.bind(), patch.object(s.t, 'spec', s.spec):
            self.assertEqual(s.t.ENGINE, s.FILE)
            self.assertEqual(s.t.folder(False), s.A/'ks10')
            self.assertEqual(s.t.jobs(True), [])
            jobs = s.t.jobs(False)
            self.assertEqual([j['name'] for j in jobs], ['mixed', 'ordinary', 'standard'])
            for job in jobs:
                name = job['name']
                expected = deepcopy(standard)
                expected.update(name=name, seed=173113)
                argv = expected['argv']
                for i, arg in enumerate(argv):
                    argv[i] = arg.replace('/ks09/standard/', f'/ks10/{name}/')
                for flag, value in [('seed', '173113'), ('learning-rate', '2e-5'), ('adam-lr', '1e-5')]:
                    argv[argv.index('--'+flag)+1] = value
                self.assertEqual(job, expected)
                cfg = c.expected_config(template, c.ROOT/name, s.tables()[name])
                self.assertEqual(s.t.config(job), cfg)
                self.assertEqual(cfg['native']['train']['total_timesteps'], 2064384000)

    def test_assignment(self):
        base = c.baseline()[0]['tables']
        tabs = s.tables()
        c.assignments(tabs, base)
        changed = [i for i, row in enumerate(tabs['mixed']) if row != base['mixed'][i]]
        self.assertEqual(len(changed), 24)
        for name in tabs:
            for col in (0, 3):
                bad = deepcopy(tabs)
                bad[name][changed[0]][col] += 1
                with self.assertRaises(AssertionError):
                    c.assignments(bad, base)

    def test_counts(self):
        base = c.baseline()[0]['tables']
        witness = s.design.proposal()['historical']['standard']
        path = c.prior.ROOT/'standard/witness.json'
        exposure = c.read(path)['exposure']
        for family in ('roll', 'bow'):
            orders = c.order_counts(base['standard'], exposure, family)
            self.assertEqual(len(orders), 6)
            for key, label in [('own', 'own'), ('cross', 'displaced'), ('random', 'random')]:
                expected = witness[family+'/'+key]
                for src, dst in [('rows','rows'), ('games','games'), ('boundary_witnessed','witnessed'),
                                 ('reconstruction_only','inferred')]:
                    self.assertEqual(sum(r['groups'][label][dst] for r in orders), expected[src])
            for name, counts in [('mixed', [2,0,14]), ('standard', [2,2,12]), ('ordinary', [0,0,0])]:
                rows = c.order_counts(s.tables()[name], exposure, family)
                for row in rows:
                    self.assertEqual([row['groups'][k]['rows'] for k in ('own','displaced','random')], counts)

    def test_streams(self):
        seeds = [112679,118931,121529,127813,134927,141619,149021,156731,165047,173113]
        for fn in (lambda seed,i: ((seed^i)*747796405+2891336453)%2**32,
                   lambda seed,i: seed^((i*2654435761)&0xffffffff)^0x9e3779b9):
            ids = {fn(seed,i) for seed in seeds for i in range(192)}
            self.assertEqual(len(ids), 192*len(seeds))
            self.assertNotIn(0, ids)

    def test_closure(self):
        prior, template = c.baseline()
        tabs = s.tables()
        jobs = [dict(name=name, seed=c.SEED, updates=28000) for name in tabs]
        configs = {k:c.expected_config(template, c.ROOT/k, v) for k,v in tabs.items()}
        spec = dict(protocol='KS10', proof=dict(prior['proof'], ks03=c.POOL, ks09=c.PRIOR, kc16=c.RECEIPT), score=c.SCORE,
                    environment=prior['environment'], proposal=prior['proposal'], tables=tabs, trials=jobs,
                    configs={k:c.digest(v) for k,v in configs.items()})
        pin = c.digest(spec)
        plan = dict(pin=pin, spec=spec, upstream=spec['proof'])
        done = dict(allocation=c.digest(plan), records={})
        files = {c.ROOT/'plan.json':plan, c.ROOT/'complete.json':done}
        for name, cfg in configs.items():
            path = c.ROOT/name
            rec = dict(pin=pin, seed=c.SEED, updates=28000, learner_steps=c.STEPS,
                       physical_steps=2*c.STEPS, padded_steps=3*c.STEPS, bank_games=[7,9], matches=16)
            for label, n in [('initial', 0), ('endpoint', 2*c.STEPS)]:
                model = path/'train/checkpoints'/f'policy-{n:09d}.bin'
                side = model.with_suffix('.bin.json')
                weight = name if n else spec['proposal']['parent']['sha256']
                files[model] = weight
                files[side] = dict(step=n, learner_steps=n//2, weights_sha256=weight, config=cfg)
                rec[label] = dict(sha256=weight, metadata_sha256=c.digest(files[side]))
                if n == 0:
                    first = str(model)
                    cfg = dict(cfg, evaluation_baseline=first, evaluation_baseline_identity=rec[label])
            rec['path'] = str(model)
            files[path/'train/config.json'] = cfg
            files[path/'witness.json'] = dict(loads=[first, first], updates=28000, exposure={})
            banks = [dict(cur_opp_path=first, pending_opp_path=None, opp_started_step=0,
                          group='all', hist_n=n) for n in rec['bank_games']]
            files[path/'train/pool/state.json'] = dict(counts=dict(matches=16, learner_steps=c.STEPS),
                                                      pool=dict(pool=[dict(path=first)], banks=banks, picks=[]))
            files[path/'train/metrics.jsonl'] = telemetry('standard')
            rec['outputs'] = {k:c.digest(files.setdefault(path/k, {})) for k in c.OUTPUTS}
            files[path/'receipt.json'] = rec
            done['records'][name] = c.digest(rec)
        seal = c.digest(done)

        original_sha, original_read = c.sha, c.read

        def read(path):
            return files[path] if c.ROOT in path.parents else original_read(path)

        def sha(path):
            if c.ROOT not in path.parents:
                return original_sha(path)
            obj = files[path]
            return obj if isinstance(obj, str) else c.digest(obj)

        def summarize(*args):
            return dict(families={k:dict(rows=0, games=0, witnessed=0, inferred=0) for k in ('roll','bow')})

        with (patch.multiple(c, sha=sha, read=read, order_counts=lambda *_: []),
              patch.object(c.prior, 'read_metrics', files.__getitem__),
              patch.multiple(c.old, sha=sha, read=read, optimizer=lambda *_: {}),
              patch.object(c.prev, 'summarize', summarize)):
            arms = c.audit(pin, seal)['arms']
            self.assertEqual(list(arms), list(c.BUDGET))
            for name, arm in arms.items():
                self.assertEqual(arm['metrics']['records'], 281)
                self.assertEqual(arm['metrics']['configured_adam_lr'], 1e-5)
            with patch.object(c.prior, 'read_metrics', return_value=telemetry('mixed')), self.assertRaises(AssertionError):
                c.audit(pin, seal)
            for args in [(pin, 'bad'), ('bad', seal)]:
                with self.assertRaises(AssertionError):
                    c.audit(*args)
            for file in ['plan.json', 'mixed/receipt.json', 'standard/deals.bin',
                         'ordinary/train/checkpoints/policy-1376256000.bin',
                         'standard/train/checkpoints/policy-000000000.bin.json',
                         'mixed/train/checkpoints/policy-1376256000.bin.json', 'mixed/train/metrics.jsonl',
                         'standard/train/pool/state.json']:
                with patch.dict(files, {c.ROOT/file:'bad'}), self.assertRaises(AssertionError):
                    c.audit(pin, seal)


if __name__ == '__main__':
    unittest.main()
