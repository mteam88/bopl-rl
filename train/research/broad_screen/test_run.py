"""Synthetic BR01 adapter tests. No checkpoints, outcomes, native libraries or GPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run as r

f = r.f


def synthetic():
    models = {k:[str(i)*64, 'c'*64] for i,k in enumerate(f.PATHS)}
    parity = {a+'/'+b:dict(gate=r.ev.layout.VERSION, a=models[a], b=models[b], seed=seed,
                          device='cuda', steps_per_seat=64, rows=2*248*64, max_abs=0.)
              for a,b,seed in f.pilots()}
    spec = dict(models=models)
    return dict(spec=spec, pin=r.ev.checksum(spec), parity=parity)


class Test(unittest.TestCase):
    def test_reject_source(self):
        with TemporaryDirectory() as path, patch.object(r.ev, 'OUT', Path(path)), \
                patch.object(r.parent.s, 'freeze', return_value={}), patch.object(r.parent,'panel'), \
                patch.object(r.ev,'verify',return_value={'decisions':{'replicate_g':False}}) as check:
            with self.assertRaisesRegex(ValueError, 'not closed'):
                r.freeze()
            check.assert_not_called()
            (Path(path)/'summary.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'no DC01 G'):
                r.freeze()
            self.assertEqual(check.call_args.args[1], r.DC)

    def test_parity(self):
        plan = synthetic()
        spec, p = plan['spec'], plan['parity']
        r.validate(spec,p)
        for field,bad in [('max_abs',.00000001), ('device','cpu'), ('a',p['base/k2']['b']),
                          ('rows',1), ('seed',0)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                r.validate(spec, dict(p, **{'base/k2':dict(p['base/k2'], **{field:bad})}))
        del p['base/r2']
        with self.assertRaisesRegex(ValueError,'incomplete'):
            r.validate(spec,p)

    def test_replay(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            plan, records = synthetic(), {}
            r.ev.trial.save(folder/'plan.json', plan)
            for name,_,a,b,kw in f.batches():
                games = [dict(task, a=str(f.PATHS[a].resolve()), b=str(f.PATHS[b].resolve()),
                              seed_base=kw['seed_base'], ticks=800, outcome='a' if a!='base' else 'draw',
                              draw_kind=None if a!='base' else 'both-dead') for task in f.schedule(a,b,kw)[0]]
                data = b''.join(map(r.canonical,games))
                path = folder/(name+'.jsonl')
                path.write_bytes(data)
                records[name] = r.ev.teacher.receipt(data,games)
            r.ev.trial.save(folder/'receipt.json', dict(allocation=r.ev.checksum(plan), blocks=records))
            report = r.reconstruct(plan,folder)
            self.assertEqual(report['differences']['all']['score'], .5)
            self.assertTrue(report['review_replication'])
            path.write_bytes(data.replace(b'"ticks":800', b'"ticks":801',1))
            with self.assertRaisesRegex(ValueError, 'receipt drift'):
                r.reconstruct(plan,folder)
            path.unlink()
            with self.assertRaisesRegex(ValueError, 'batch drift'):
                r.reconstruct(plan,folder)


if __name__ == '__main__':
    unittest.main()
