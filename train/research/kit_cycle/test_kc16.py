"""CPU integration with closed KS04 weights in a synthetic training tree and invented results."""
from contextlib import contextmanager, redirect_stdout
import io
import json
import os
from shutil import copyfile
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import check_kc12
import check_kc16 as audit
import kc16 as study
import kc16_phases

q = study.runner


@contextmanager
def temporary_training():
    with patch.dict(os.environ), TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        root = Path(tmp)
        ks = root/'synthetic'
        ks.mkdir()
        before = q.h.read(q.A/'kq03/plan.json')
        old = q.prior.prior.training(q.prior.prior.T)[0]
        spec = dict(protocol='KS09',proof=dict(kc15=audit.RECEIPT),score=audit.SCORE,
                    tables={k:old['tables']['mixed'] for k in study.JOBS},sources={})
        pin = q.r.sha256(audit.c.canonical(spec)+b'\n').hexdigest()
        q.h.save(ks/'plan.json',dict(spec=spec,pin=pin))
        allocation = q.h.sha(ks/'plan.json')
        records = {}
        for key,n in dict.fromkeys(study.JOBS, 28000).items():
            steps = n*24576
            donor = {'mixed':'joint','standard':'tilted'}.get(key,key)
            model = ks/key/f'train/checkpoints/policy-{2*steps}.bin'
            model.parent.mkdir(parents=True)
            copyfile(before['paths'][donor],model)
            side = q.h.read(Path(before['paths'][donor]+'.json'))
            side.update(step=2*steps,learner_steps=steps)
            rate = 2e-5 if key == 'standard' else 3e-5
            side['config'].update(seed=165047, adam_lr=rate/2)
            side['config']['native']['train'].update(seed=165047, learning_rate=rate,
                                                      anneal_lr=0, adam_lr_scale=.5)
            side['config']['loadouts']['lineups'] = spec['tables'][key]
            q.h.save(model.with_suffix('.bin.json'),side)
            weights,metadata = q.h.identify(model)
            rec = dict(path=str(model),seed=165047,pin=pin,updates=n,learner_steps=steps,
                       physical_steps=2*steps,padded_steps=3*steps,initial=dict(sha256=before['models']['founder'][0]),
                       endpoint=dict(sha256=weights,metadata_sha256=metadata))
            q.h.save(ks/key/'receipt.json',rec)
            records[key] = q.h.sha(ks/key/'receipt.json')
        q.h.save(ks/'complete.json',dict(allocation=allocation,records=records))
        override = dict(KS=ks,CONTROL=root/'controls',ALLOCATION=allocation,TRAIN=pin)
        with patch.multiple(study,OUT=root/'mock',**override),patch.multiple(audit,ROOT=study.OUT,**override):
            yield q.h.sha(ks/'complete.json')


class Panel(unittest.TestCase):
    def test_schedule(self):
        original = q.OUT
        with study.bind():
            tasks = q.design()
        self.assertEqual(q.OUT, original)
        self.assertEqual(q.digest(tasks),study.SCHEDULE)
        worlds = set()
        for item,fx in zip(tasks,audit.fixtures(),strict=True):
            self.assertEqual(item,audit.task(*fx))
            worlds.update(row['seed'] for row in fx[-1])
        self.assertEqual(len(worlds),3968)
        for base in (636000000, 638000000, 641000000, 643000000):
            with patch.object(check_kc12, 'BASE', base):
                self.assertFalse(worlds & {row['seed'] for *_,rows in check_kc12.fixtures() for row in rows})

    def test_controls(self):
        with temporary_training() as seal, study.bind():
            with self.assertRaisesRegex(ValueError,'KS09 seal'):
                q.controls('0'*64)
            q.controls(seal)
            paths = q.paths(seal)
            with self.assertRaises(FileExistsError):
                q.controls(seal)
            self.assertNotEqual(paths['blend'].read_bytes(), paths['stdblend'].read_bytes())
            side = paths['stdblend'].with_suffix('.bin.json')
            original = side.read_bytes()
            info = json.loads(original)
            info['config']['study'] = 'bad'
            side.write_bytes(q.p.teacher.canonical(info))
            with self.assertRaisesRegex(ValueError,'control'):
                q.paths(seal)
            side.write_bytes(original)
            paths['blend'].write_bytes(paths['pair'].read_bytes())
            with self.assertRaisesRegex(ValueError,'midpoint'):
                q.paths(seal)
            (study.KS/'mixed/receipt.json').write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError,'receipt'):
                q.paths(seal)

    def test_dispatch(self):
        @contextmanager
        def device(out):
            out.mkdir()
            yield

        def parity(h,a,b,seed):
            return dict(a=a,b=b,seed=seed,rows=31744,device='cuda',steps_per_seat=64,
                        max_abs=0.,gate='strided-fp32-exact-v1')

        rng = q.h.np.random.default_rng(108)
        def play(a,b,pa_loaded,pb_loaded,games_out,**kw):
            rows = q.h.schedule(kw)
            for x,z,t in zip(rows,rng.integers(0,3,248),rng.integers(0,6,248),strict=True):
                ticks = [1,600,601,6959,6960,10800][t]
                outcome = 'draw' if ticks==10800 else ('a','b','draw')[z]
                kind = 'timeout' if ticks==10800 else 'both-dead' if outcome=='draw' else None
                n = (ticks+3)//4
                x.update(a=a,b=b,seed_base=kw['seed_base'],ticks=ticks,outcome=outcome,draw_kind=kind,
                         behavior=dict(decisions=n,free_a=n,free_b=n-1,latched_a=0,latched_b=1))
            raw = b''.join(q.p.teacher.canonical(x)+b'\n' for x in rows)
            games_out.write_bytes(raw)
            return q.p.teacher.receipt(raw,rows)

        with temporary_training() as closure, study.bind():
            # Native CPU loading sets BOPL_RL_FORM_BODY. Model separate CLI processes.
            with patch.dict(os.environ):
                study.main(["controls",closure])
            with patch.dict(os.environ):
                study.main(['check',closure])
            with patch.multiple(q.r,device=device,guard=lambda out:None), \
                    patch.object(q.s,'load',lambda k,path,device:q.h.identify(path)), \
                    patch.object(q.gate,'preflight',parity),patch.object(q.gpu,'evaluate_matchup',play):
                plan = q.freeze(closure,q.TRAIN)
                q.launch(plan)
                with self.assertRaises(FileExistsError):
                    q.launch(plan)
            pin,seal = q.digest(plan),q.h.sha(q.OUT/'receipt.json')
            with self.assertRaisesRegex(ValueError, 'reserved'):
                study.main(['launch', closure, pin])
            with patch.dict(os.environ):
                study.main(['verify', closure, pin, seal])
            score_sha = q.h.sha(q.OUT/'score.json')
            result = kc16_phases.report(closure, pin, seal, score_sha)
            self.assertEqual(result['phases_pp']['roll/random']['games'],4464)
            check = audit.verify(closure,pin,seal)
            report = q.h.read(q.OUT/'score.json')
            self.assertEqual(len(report['groups']),107)
            audit.compare(check,dict(pin=pin,receipt=seal,**{k:v for k,v in report.items() if k!='groups'}))
            with self.assertRaises(AssertionError):
                audit.verify(closure,pin,'0'*64)
            raw = q.OUT/'roll_0_0_founder.jsonl'
            first,rest = raw.read_bytes().split(b'\n',1)
            row = json.loads(first)
            row['behavior']['free_a'] += 1
            raw.write_bytes(json.dumps(row).encode()+b'\n'+rest)
            with self.assertRaisesRegex(ValueError,'clock'):
                q.read(plan)
            with self.assertRaises(AssertionError):
                audit.verify(closure,pin,seal)


if __name__=='__main__':
    unittest.main()
