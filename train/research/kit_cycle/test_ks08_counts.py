"""KS08 independent fixed-table, bank and synthetic closure checks."""
from copy import deepcopy
from unittest import TestCase, main
from unittest.mock import patch

import ks08_counts as c


def tables(prior):
    indices = iter('501125233234241102015125304550125423310253544525432033404101000114534423')
    coverage = deepcopy(prior['mixed'])
    for row in coverage:
        if tuple(row[:3]) in c.ROLL and tuple(row[3:]) not in c.COUNTERS:
            row[:3] = c.ROLL[int(next(indices))]
    assert next(indices, None) is None
    return {k:deepcopy(prior[k]) for k in ('mixed', 'ordinary')} | dict(coverage=coverage)


class Counts(TestCase):
    def test_assignments(self):
        prior = c.baseline()[0]['tables']
        actual = tables(prior)
        c.assignments(actual, prior)
        for name, col in [('coverage', 3), ('mixed', 0), ('ordinary', 1)]:
            bad = deepcopy(actual)
            bad[name][0][col] += 1
            with self.assertRaises(AssertionError):
                c.assignments(bad, prior)
        rows = actual['coverage']
        a, b = [r for r in rows if tuple(r[:3]) in c.ROLL and tuple(r[3:]) not in c.COUNTERS][:2]
        a[:3], b[:3] = b[:3], a[:3]
        with self.assertRaises(AssertionError):
            c.assignments(actual, prior)

    def test_coverage(self):
        tabs = tables(c.baseline()[0]['tables'])
        exposure = dict(boundary_witnessed=[[1, 2]]*256, reconstruction_only=[[3, 4]]*256)
        for name, expected in [('mixed', [22, 23, 21, 27, 22, 22]), ('coverage', [27, 29, 28, 31, 29, 28])]:
            result = c.roll_counts(tabs[name], exposure)
            self.assertEqual([r['random']['defender_ids'] for r in result], expected)
            for row in result:
                self.assertEqual(row['random']['games'], 120)
                self.assertEqual(row['counter']['witnessed'], 12)
                self.assertEqual(row['counter']['inferred'], 28)

    def test_banks(self):
        for name in ('mixed', 'ordinary', 'targeted'):
            path = c.old.ROOT/name
            state, witness, rec = (c.read(path/x) for x in ('train/pool/state.json', 'witness.json', 'receipt.json'))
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
        spec = dict(protocol='KS08', proof=dict(ks07=c.PRIOR, kc13=c.RECEIPT), score=c.SCORE,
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
                patch.multiple(c, sha=sha, read=files.__getitem__, roll_counts=lambda *_: []), \
                patch.multiple(c.old, sha=sha, read=files.__getitem__, optimizer=lambda *_: {}), \
                patch.object(c.prev, 'summarize', summarize):
            self.assertEqual(list(c.audit(pin, seal)['arms']), list(c.BUDGET))
            for args in [(pin, 'bad'), ('bad', seal)]:
                with self.assertRaises(AssertionError):
                    c.audit(*args)
            for file in ['plan.json', 'mixed/receipt.json', 'coverage/deals.bin',
                         'ordinary/train/checkpoints/policy-1376256000.bin',
                         'coverage/train/checkpoints/policy-000000000.bin.json']:
                with patch.dict(files, {c.ROOT/file:'bad'}), self.assertRaises(AssertionError):
                    c.audit(pin, seal)


if __name__ == '__main__':
    main()
