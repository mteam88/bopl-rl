"""No new training or active-trial outcomes. Run with the local venv, CUDA hidden."""
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import trial as t
else:
    import trial as t


class Tests(unittest.TestCase):
    def test_screen(self):
        for d, g, expected in [(True, True, 'direct'), (False, True, 'long'),
                               (True, False, 'direct'), (False, False, 'outcome')]:
            report = dict(contrasts={k:dict(replicate=v) for k,v in [('direct', d), ('long', g)]},
                          descriptive_only={k:dict(reversal_within_seed=[False]*2,
                              seed_reversal_by_stratum=[False]*2) for k in ('direct', 'long')})
            self.assertEqual(t.select(report), expected)
            if d or g:
                for key in report['descriptive_only'][expected]:
                    report['descriptive_only'][expected][key][0] = True
                    with self.assertRaisesRegex(ValueError, 'reversal'):
                        t.select(report)
                    report['descriptive_only'][expected][key][0] = False

    def test_order_and_pairing(self):
        runs = list(t.order())
        self.assertEqual(sorted(runs), [(arm,s) for arm in 'AB' for s in t.f.SEEDS])
        self.assertEqual(sum(arm == 'B' for arm,_ in runs[::2]), 3)
        starts = {}
        for arm,seed in runs:
            t.match(starts, seed, str(seed))
        for seed, init in [(seed,'bad'), (1,str(seed))]:
            with self.assertRaises(ValueError):
                t.match(starts, seed, init)

    def test_plans(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        control = None
        for factor in ('long','direct','outcome'):
            spec = t.plan(factor)
            self.assertEqual(spec, t.json.loads(t.canonical(spec)))
            a = [r for r in spec['trials'] if r['arm']=='A']
            if control is not None:
                self.assertEqual(a, control)
            control = a
            for r in spec['trials']:
                cfg = t.config(r['kind'], r['seed'])
                self.assertEqual(t.checksum(cfg), r['initial_config'])
                self.assertEqual(cfg['native']['env']['learner_delay'], 0)
                self.assertEqual(cfg['native_binding_sha256'], t.digest(t.rsp.BINDING))
                self.assertEqual(spec['environment']['PYTHONPATH'], str(t.rsp.fp32.PRIVATE))
                self.assertEqual(spec['environment']['BOPL_GPU_SPLIT'], '0')
                self.assertEqual(cfg['observation_delay_ticks'], 0)
                self.assertEqual(cfg['native']['env']['reward_kill_milli'], 0 if r['kind']=='outcome' else 288)
                self.assertEqual(cfg['style'] is None, r['kind']=='outcome')

    def test_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.log'
            for error in [b'', b'pufferl_load_frozen_bank: error', b'CUDA error', b'CUDA_ERROR_UNKNOWN', b'CUBLAS_STATUS_ALLOC_FAILED', b'NaN', b'nonfinite', b'-Inf']:
                path.write_bytes(error)
                with self.assertRaisesRegex(ValueError, 'alert'):
                    t.check_log(path)
            path.write_bytes(b'normal training inference')
            self.assertEqual(t.check_log(path), t.digest(path))

    def test_progress(self):
        def checkpoints(h, raw, ema):
            return dict(initial=h, checkpoints={name: [value, 'meta'] for name, value in [
                ('policy-000000000.bin', h), ('policy-000000000-ema.bin', h),
                ('policy-1310720000.bin', raw), ('policy-1310720000-ema.bin', ema)]})
        a = checkpoints('i','a','b')
        t.check_progress({'A':a, 'B':checkpoints('i','c','d')})
        for b in [checkpoints('i','c',x) for x in 'iabc']:
            with self.assertRaisesRegex(ValueError, 'repeated weights'):
                t.check_progress({'A':a,'B':b})
        with tempfile.TemporaryDirectory() as tmp:
            state, policy = (Path(tmp)/x for x in ('state','policy'))
            x = t.np.array([0., -1., 2.123456789], dtype='<f8')
            x.tofile(state)
            x.astype('<f4').tofile(policy)
            t.check_ema(state, policy)
            x[0] = 1
            x.tofile(state)
            with self.assertRaisesRegex(ValueError, 'EMA'):
                t.check_ema(state, policy)

    def test_exposure(self):
        zero = [0.]*16
        paid = zero.copy()
        paid[10:12] = [12., -70.]
        t.check_pay('outcome',zero,[])
        t.check_pay('direct',paid,[.01,0])
        for args in [('outcome',paid,[]),('outcome',zero,[0]),('long',zero,[1]),
                     ('legacy',paid,[0,0]),('direct',paid,[.01,float('nan')])]:
            with self.assertRaisesRegex(ValueError, 'shaping'):
                t.check_pay(*args)

    def test_monitor(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(t, 'guard'), patch.object(t, 'check_init', return_value='x'):
            dest = Path(tmp)/'A_16403'
            dest.mkdir()
            dest.with_suffix('.log').write_bytes(b'started')
            proc = Mock(pid=42,returncode=0)
            status = dict(pid=42, target_steps=t.PHYSICAL, target_learner_steps=t.p.STEPS,
                          learner_steps=t.rc.BATCH, step=t.rc.BATCH*4//3)
            t.p.save(dest/'status.json',status)
            trial = dict(kind='legacy',seed=16403)
            with (t.TEMPLATE.parent/'metrics.jsonl').open('rb') as log:
                row = t.json.loads(log.readline())
            data = t.canonical(row)
            stream = dest/'metrics.jsonl'
            stream.write_bytes(data[:200])
            proc.poll.side_effect = [None, None, 0]
            proc.wait.side_effect = lambda timeout: stream.write_bytes(data)
            starts = {}
            with patch.object(t, 'check_metric', wraps=t.check_metric) as check:
                t.monitor(proc, dest, trial, starts)
                check.assert_called_once_with(row,0,'legacy')
            self.assertEqual(starts, {16403:'x'})
            proc.poll.side_effect = [None,0]
            stream.write_bytes(t.canonical(dict(row, learner_steps=0)))
            with self.assertRaisesRegex(ValueError, 'learner_steps'):
                t.monitor(proc, dest, trial, starts)
            proc.poll.side_effect = [None,0]
            with patch.object(t.time,'monotonic', side_effect=[100,701]), self.assertRaisesRegex(ValueError,'timeout'):
                t.monitor(proc, dest, trial, starts)
            with self.assertRaisesRegex(ValueError, 'nonfinite'):
                t.check_metric(dict(row, entropy=float('inf')), 0, 'legacy')
            with self.assertRaisesRegex(ValueError, 'telemetry'):
                t.check_metric(row, 0, 'outcome')
            del row['style/early_kill']
            t.check_metric(row, 0, 'outcome')

    def test_pilot_cpu_cell(self):
        # Off-panel seeds, tiny cap. Test real labels, path resolution, JSON round trip,
        # ordering, summary reconstruction and rejection of changed delay/results.
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        actor = t.A/'renew_ab/direct_12401/checkpoints/policy-032768000.bin'
        _, opp, kw = next(t.f.cells(t.f.SEEDS[0]))
        kw.update(pairs=2, n_threads=1, n_slots=4, seed_base=98003100, device='cpu', max_ticks=256)
        paths = actor, opp
        with tempfile.TemporaryDirectory() as tmp, patch.object(t.f, 'N', 2), patch.dict(os.environ,
                dict(t.ENV, CUDA_VISIBLE_DEVICES='', BOPL_RL_LOG_DIR=tmp)):
            stem = Path(tmp)/'cpu'
            rows = t.p.play(stem, paths, kw, True, 'test')
            args = stem, paths, kw, True, 'test'
            self.assertEqual(t.verify_cell(*args),rows)
            meta = stem.with_suffix('.json')
            original = t.read(meta)
            for key in ('delay_b','score','pairs','games','wins'):
                changed = t.read(meta)
                changed['result'][key] += 1
                t.p.save(meta,changed)
                with self.assertRaisesRegex(ValueError,key):
                    t.verify_cell(*args)
                t.p.save(meta,original)
            raw = stem.with_suffix('.jsonl')
            raw.write_bytes(raw.read_bytes()+b'\n')
            with self.assertRaisesRegex(ValueError, 'sha256'):
                t.verify_cell(*args)

if __name__ == '__main__':
    unittest.main()
