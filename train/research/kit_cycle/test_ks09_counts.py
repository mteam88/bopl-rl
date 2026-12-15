"""Rate checks and an in-memory KS09 closure. No training or game simulation."""
from copy import deepcopy
from unittest import TestCase, main
from unittest.mock import patch

import ks09_counts as c


def tables(base):
    return dict(mixed=deepcopy(base['mixed']), ordinary=deepcopy(base['ordinary']),
                standard=deepcopy(base['mixed']))


def telemetry(name):
    rate = 1.9999999494757503e-05 if name == 'standard' else 2.9999999242136255e-05
    return [dict(update=i, step=i*49152, learner_steps=i*24576, native_agent_steps=i*73728,
                 kl=.001, clip_fraction=.01, matches=16, learning_rate=rate)
            for i in [1, *range(100, 28001, 100)]]


class Counts(TestCase):
    def test_assignments_and_config(self):
        prior, template = c.baseline()
        base = prior['tables']
        actual = tables(base)
        c.assignments(actual, base)
        for name, rate in [('mixed', 3e-5), ('ordinary', 3e-5), ('standard', 2e-5)]:
            cfg = c.expected_config(template, c.ROOT/name, actual[name])
            self.assertEqual(cfg['native']['train']['learning_rate'], rate)
            self.assertEqual(cfg['native']['train']['adam_lr_scale'], .5)
            self.assertEqual(cfg['adam_lr'], rate/2)
            self.assertEqual(cfg['seed'], 165047)
            self.assertEqual(cfg['loadouts']['lineups'], actual[name])
            bad = deepcopy(actual)
            bad[name][0][3] += 1
            with self.assertRaises(AssertionError):
                c.assignments(bad, base)
        self.assertEqual(template['adam_lr'], 1e-5)

    def test_rates(self):
        for name in ('mixed', 'ordinary', 'standard'):
            rows = telemetry(name)
            result = c.metrics(rows, name, 16)
            self.assertAlmostEqual(result['mean_kl'], .001)
            self.assertAlmostEqual(result['mean_clip_fraction'], .01)
            for key, value in [('learning_rate', 2e-5 if name != 'standard' else 3e-5),
                               ('kl', float('nan')), ('clip_fraction', 1.2),
                               ('learner_steps', 1), ('update', 100), ('native_agent_steps', 0)]:
                with patch.dict(rows[147], {key:value}), self.assertRaises(AssertionError):
                    c.metrics(rows, name, 16)
            with self.assertRaises(AssertionError):
                c.metrics(rows[1:], name, 16)
            with self.assertRaises(AssertionError):
                c.metrics(rows, name, 15)

    def test_prior_telemetry(self):
        path = c.prior.ROOT/'mixed'
        rec = c.read(path/'receipt.json')
        metric = path/'train/metrics.jsonl'
        self.assertEqual(c.sha(metric), rec['outputs']['train/metrics.jsonl'])
        rows = c.read_metrics(metric)
        self.assertEqual(c.metrics(rows, 'standard', rec['matches'])['records'], 281)
        with self.assertRaises(AssertionError):
            c.metrics(rows, 'mixed', rec['matches'])
        state, witness = c.read(path/'train/pool/state.json'), c.read(path/'witness.json')
        first = str(path/'train/checkpoints/policy-000000000.bin')
        c.verify_banks(state, witness, rec, first)
        state['pool']['banks'][1]['pending_opp_path'] = 'other'
        with self.assertRaises(AssertionError):
            c.verify_banks(state, witness, rec, first)

    def test_closure(self):
        prior, template = c.baseline()
        tabs = tables(prior['tables'])
        jobs = [dict(name=name, seed=c.SEED, updates=28000) for name in tabs]
        configs = {k:c.expected_config(template, c.ROOT/k, v) for k,v in tabs.items()}
        spec = dict(protocol='KS09', proof=dict(prior['proof'], ks08=c.PRIOR, kc15=c.RECEIPT), score=c.SCORE,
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
            files[path/'train/metrics.jsonl'] = telemetry(name)
            rec['outputs'] = {k:c.digest(files.setdefault(path/k, {})) for k in c.OUTPUTS}
            files[path/'receipt.json'] = rec
            done['records'][name] = c.digest(rec)
        seal = c.digest(done)

        def sha(path):
            obj = files[path]
            return obj if isinstance(obj, str) else c.digest(obj)

        def summarize(*args):
            return dict(families=dict(roll=dict(rows=0, games=0, witnessed=0, inferred=0)))

        with patch.object(c, 'baseline', return_value=(prior, template)), \
                patch.multiple(c, sha=sha, read=files.__getitem__, read_metrics=files.__getitem__,
                               roll_counts=lambda *_: []), \
                patch.multiple(c.old, sha=sha, read=files.__getitem__, optimizer=lambda *_: {}), \
                patch.object(c.prev, 'summarize', summarize):
            arms = c.audit(pin, seal)['arms']
            self.assertEqual(list(arms), list(c.BUDGET))
            for name, arm in arms.items():
                self.assertEqual(arm['metrics']['records'], 281)
                self.assertEqual(arm['metrics']['configured_adam_lr'], 1e-5 if name=='standard' else 1.5e-5)
            with patch.object(c, 'read_metrics', return_value=telemetry('standard')), self.assertRaises(AssertionError):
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
    main()
