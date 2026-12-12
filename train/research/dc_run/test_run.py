"""CPU-only supervisor tests. No DC01 output reads, trainer creation or tournament."""
import fcntl
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dc_run import audit, run, study as s
from dc_run.study import canonical, digest, mx, read, rsp


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.getenv('CUDA_VISIBLE_DEVICES') != '' or os.getenv('NVIDIA_TF32_OVERRIDE') != '0':
            raise RuntimeError('CPU only, disable TF32')

    def test_reference(self):
        # Replay the real historical D01 records against the same validators.
        # No boundary trace exists for D01; isolate those new checks below.
        for job in s.jobs(False):
            seed = job['seed']
            d = s.reference(seed).parents[1]
            saved = read(d/'receipt.json')
            cfg = dict(read(s.reference(seed)),evaluation_baseline=None,evaluation_baseline_identity=None)
            shape = {k:read(d/'train'/(rsp.INITIAL+'.json'))[k] for k in
                     ('architecture','hidden','num_layers','aim_fourier','aim_ar','v4_shape','obs_size')}
            spec = dict(configs={job['name']:mx.checksum(cfg)},proposal=dict(parent=saved['initial'],
                        trials={str(seed):dict(shape=shape)}))
            witness = dict(loads=[str(d/'train'/rsp.INITIAL)]*2,updates=job['updates'],
                           exposure={'test':[[saved['matches'],0]]})
            def historical_clock(dest,n,lines):
                self.assertEqual((dest,n,len(lines)),(d,10000,101))
                for i,line in enumerate(lines):
                    row = json.loads(line)
                    audit.metric(row,i)
                return row
            def historical_sha(path):
                if path.name in ('deals.bin','counts.jsonl','witness.json'):
                    return 'missing'
                return digest(path)
            with patch.object(s,'config',side_effect=lambda j:dict(cfg)), \
                 patch.object(s,'rows',return_value=rsp.lineups(s.design.FAMILY,seed)), \
                 patch.object(audit,'clocks',side_effect=historical_clock), \
                 patch.object(audit.engine,'replay',return_value=witness), \
                 patch.object(audit,'digest',side_effect=historical_sha):
                result = audit.receipt(spec,job,d)
                for k in ('matches','endpoint','initial','path','overflow','learner_steps','physical_steps'):
                    self.assertEqual(result[k],saved[k])
                self.assertTrue(result['motion']['hold']['changed'])
                with self.assertRaisesRegex(ValueError,'wrong parent'):
                    audit.receipt(dict(spec,proposal=dict(spec['proposal'],parent={'sha256':'wrong'})),job,d)
                with self.assertRaisesRegex(ValueError,'reference changed'):
                    audit.receipt(dict(spec,configs={job['name']:'wrong'}),job,d)

    def test_overlap(self):
        # Row one credits the second collected rollout. Row 100 credits the
        # last collected rollout, not an imaginary rollout 101.
        first,last = (s.reference(rsp.SEEDS[0]).parent/'metrics.jsonl').read_bytes().splitlines()[:2]
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            frames = np.zeros((101,*audit.engine.FRAME),dtype='<i4')
            lines = [first,last]
            counters = [b'{}\n']*101
            for i,line in enumerate(lines):
                row = json.loads(line)
                n = row['update']
                counters[n] = canonical({k:row[k] for k in ('matches','map_matches','learner_steps')})
                frames[min(n+1,100),:2,6] = [b['games'] for b in row['pool']['banks']]
            frames[:,:,6] += 2
            frames.tofile(d/'deals.bin')
            (d/'counts.jsonl').write_bytes(b''.join(counters))
            self.assertEqual(audit.clocks(d,100,lines),json.loads(last))
            for i in range(2):
                for key,value in [('matches',-1),('map_matches',{}),('overlap',False),('update',2)]:
                    bad = lines.copy()
                    bad[i] = canonical(dict(json.loads(bad[i]),**{key:value}))
                    with self.assertRaises(ValueError):
                        audit.clocks(d,100,bad)
            frames[2,:2,6] += [1,-1]
            frames.tofile(d/'deals.bin')
            with self.assertRaisesRegex(ValueError,'bank clock'):
                audit.clocks(d,100,lines)

    def test_status(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            root = dest/'train'
            root.mkdir()
            log = dest/'train.log'
            log.touch()
            job, = s.jobs(True)
            check = audit.progress({},job,dest)
            check(44)
            st = dict(status='running',pid=44,learner_steps=rsp.BATCH,step=2*rsp.BATCH,
                      target_learner_steps=rsp.METRICS,target_steps=2*rsp.METRICS)
            path = root/'status.json'
            path.write_bytes(canonical(st))
            with patch.object(audit,'initial') as init:
                check(44)
                check(44)
                init.assert_called_once()
            with self.assertRaises(ValueError):
                check(45)
            path.write_bytes(canonical(dict(st,learner_steps=0,step=0)))
            with self.assertRaises(ValueError):
                check(44)
            log.write_text('CUDA runtime error')
            with self.assertRaisesRegex(ValueError,'alarming'):
                check(44)

    def test_group(self):
        spec = dict(canary=s.jobs(True),trials=s.jobs(False))
        def record(spec,job,dest):
            return dict(seed=job['seed'],endpoint=dict(sha256=mx.checksum(job),metadata_sha256='a'*64))
        with TemporaryDirectory() as tmp, patch.object(run,'A',Path(tmp)), patch.object(s,'A',Path(tmp)), \
             patch.object(s,'guard'),patch.object(rsp,'preflight'),patch.object(s,'upstream',return_value='test'), \
             patch.object(s,'freeze',return_value=spec),patch.object(audit,'receipt',side_effect=record), \
             patch.object(mx,'supervise') as supervise:
            pin = mx.checksum(spec)
            with self.assertRaisesRegex(ValueError,'not closed'):
                run.launch(spec,False)
            with (Path(tmp)/'research-gpu.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):
                    run.launch(spec,True)
            self.assertFalse(s.folder(True).exists())
            run.launch(spec,True)
            self.assertEqual(set(run.verify_train(pin,True)),{s.SHORT})
            with self.assertRaisesRegex(ValueError,'already exists'):
                run.launch(spec,True)
            run.launch(spec,False)
            self.assertEqual(set(run.verify_train(pin)),set(rsp.SEEDS))
            self.assertEqual([c.args[1] for c in supervise.call_args_list],[360,7200,7200])
            for c in supervise.call_args_list:
                self.assertEqual((str(c.kwargs['fds'][0]),pin),(c.args[0][-1],c.args[0][-2]))
            with self.assertRaisesRegex(ValueError,'wrong training pin'):
                run.verify_train('f'*64)
            for path in [s.folder(True)/'plan.json',s.folder(False)/'complete.json',
                         s.folder(False)/spec['trials'][1]['name']/'receipt.json']:
                old = path.read_bytes()
                path.write_bytes(old+b' ')
                with self.assertRaises(ValueError):
                    run.verify_train(pin)
                path.write_bytes(old)

    def test_contract(self):
        spec = s.freeze()
        from dc_eval import run as ev
        actual = run.panel(spec)
        self.assertEqual(ev.checksum(actual),mx.checksum(actual))
        self.assertEqual(actual['trainer'],mx.checksum(spec))
        self.assertEqual(actual['panel']['games'],30752)
        self.assertEqual(spec['configs'],{'broad_12881':'3d1eaaa8ddd726b646b3950312570e71772e024fc1526c0235474120f1ae6842',
            'broad_13137':'5cdc597b9f75fae069cc99eb42a9a66aebb89a0a5bdddff1622e7343be614125',
            'broad_14785':'560b012bcd2ceac795141b8a8a1317060ec6eac06b7176ace50e9698693afba0'})
        with patch.object(ev,'freeze',return_value=dict(actual,pilot_sha256='drift')):
            with self.assertRaisesRegex(ValueError,'panel changed'):
                run.panel(spec)
        self.assertNotIn('pufferlib._C',sys.modules)


if __name__=='__main__':
    unittest.main()
