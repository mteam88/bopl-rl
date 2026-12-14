"""Exercise the independent reader with the closed KS06 reference and memory-only fixtures."""
from copy import deepcopy
from unittest import TestCase, main
from unittest.mock import patch

import ks07_counts as c


def tables(old):
    # Zero-based indices from a separate tabulation of the sealed KS06 deals.
    positions = [(190,9,67,71),(17,38,66,79),(32,19,36,41),
                 (127,28,39,104),(77,30,46,65),(40,5,16,55)]
    rows = deepcopy(old['mixed'])
    for j,indices in enumerate(positions):
        for i in indices:
            rows[i][:3] = c.BOW[3+j%3]
    return dict(mixed=deepcopy(old['mixed']),ordinary=deepcopy(old['ordinary']),targeted=rows)


class Counts(TestCase):
    def test_lineups(self):
        old = c.baseline()[0]['tables']
        actual = tables(old)
        c.assignments(actual,old)
        for name,i,slot in [('mixed',0,0),('ordinary',4,3),('targeted',55,4),('targeted',5,1)]:
            bad = deepcopy(actual)
            bad[name][i][slot] += 1
            with self.assertRaises(AssertionError):
                c.assignments(bad,old)
        # Same permutation quotas but the wrong two-counter occurrence.
        target = actual['targeted']
        target[190][:3],target[254][:3] = target[254][:3],target[190][:3]
        with self.assertRaises(AssertionError):
            c.assignments(actual,old)

    def test_sealed_optimizer_and_counts(self):
        path = c.A/'ks06/mixed'
        rec = c.read(path/'receipt.json')
        done = c.read(path.parent/'complete.json')
        self.assertEqual(c.sha(path.parent/'complete.json'),c.PRIOR)
        self.assertEqual(c.sha(path/'receipt.json'),done['records']['mixed'])
        for out in ('train/pool/state.json','witness.json'):
            self.assertEqual(c.sha(path/out),rec['outputs'][out])
        opt = c.optimizer(path,rec)
        self.assertEqual(opt['size_bytes'],(path/'train/pool/momentum-983040000.bin').stat().st_size)
        self.assertEqual(len(opt['sha256']),64)
        with self.assertRaises(AssertionError):
            c.optimizer(path,dict(rec,updates=1))
        orders = c.bow_counts(path,c.baseline()[0]['tables']['mixed'])
        self.assertEqual([row['rows'] for row in orders],[16]*6)
        self.assertTrue(all(row['games']==row['witnessed']+row['inferred']>0 for row in orders))

    def test_closure(self):
        old,template = c.baseline()
        tabs = tables(old['tables'])
        jobs = [dict(name=name,seed=c.SEED,updates=28000) for name in tabs]
        configs = {k:c.expected_config(template,c.ROOT/k,v) for k,v in tabs.items()}
        spec = dict(protocol='KS07',proof=dict(ks06=c.PRIOR),environment=old['environment'],
                    proposal=old['proposal'],tables=tabs,trials=jobs,
                    configs={k:c.digest(v) for k,v in configs.items()})
        pin = c.digest(spec)
        plan = dict(pin=pin,spec=spec,upstream=spec['proof'])
        done = dict(allocation=c.digest(plan),records={})
        files = {c.ROOT/'plan.json':plan,c.ROOT/'complete.json':done}
        for name,cfg in configs.items():
            path = c.ROOT/name
            rec = dict(pin=pin,seed=c.SEED,updates=28000,learner_steps=c.STEPS,
                       physical_steps=2*c.STEPS,padded_steps=3*c.STEPS,bank_games=[7,9],matches=16)
            for label,n in [('initial',0),('endpoint',2*c.STEPS)]:
                model = path/'train/checkpoints'/f'policy-{n:09d}.bin'
                side = model.with_suffix('.bin.json')
                weight = name if n else spec['proposal']['parent']['sha256']
                files[model] = weight
                files[side] = dict(step=n,learner_steps=n//2,weights_sha256=weight,config=cfg)
                rec[label] = dict(sha256=weight,metadata_sha256=c.digest(files[side]))
                if n==0:
                    cfg = dict(cfg,evaluation_baseline=str(model),evaluation_baseline_identity=rec[label])
            rec['path'] = str(model)
            files[path/'train/config.json'] = cfg
            rec['outputs'] = {k:c.digest(files.setdefault(path/k,{})) for k in c.OUTPUTS}
            files[path/'receipt.json'] = rec
            done['records'][name] = c.digest(rec)
        seal = c.digest(done)
        def sha(path):
            obj = files[path]
            return obj if isinstance(obj,str) else c.digest(obj)
        def summarize(*args):
            return dict(families=dict(bow=dict(rows=0,games=0,witnessed=0,inferred=0)))
        with patch.object(c,'baseline',return_value=(old,template)),patch.object(c,'sha',sha), \
                patch.object(c,'read',files.__getitem__),patch.object(c,'optimizer',return_value={}), \
                patch.object(c,'bow_counts',return_value=[]),patch.object(c.prev,'summarize',summarize):
            self.assertEqual(list(c.audit(pin,seal)['arms']),list(c.BUDGET))
            for args in [(pin,'bad'),('bad',seal)]:
                with self.assertRaises(AssertionError):
                    c.audit(*args)
            for file in ['plan.json','mixed/receipt.json','targeted/deals.bin',
                         'ordinary/train/checkpoints/policy-1376256000.bin',
                         'targeted/train/checkpoints/policy-000000000.bin.json']:
                with patch.dict(files,{c.ROOT/file:'bad'}),self.assertRaises(AssertionError):
                    c.audit(pin,seal)


if __name__=='__main__':
    main()
