"""Offline only. The trainer loop runs on mocks only; no simulation or GPU calls."""
from collections import Counter
from contextlib import ExitStack, redirect_stdout
import configparser
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

if __package__:
    from . import run as r
else:
    import run as r


class Response(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = patch.object(r, 'OUT', Path(tmp.name)/'response01')
        out.start()
        self.addCleanup(out.stop)
        self.family, self.seed = r.FAMILIES[0], r.SEEDS[0]
        self.plan = r.manifest(self.family)
        self.train = r.trainer_module()

    def test_private_binding(self):
        self.assertNotEqual(r.BINDING, r.INSTALLED)
        self.assertEqual(self.plan['environment']['BOPL_GPU_SPLIT'], '0')
        self.assertEqual(Path(self.plan['environment']['PYTHONPATH'])/'pufferlib'/r.BINDING.name, r.BINDING)
        self.assertEqual(self.plan['inputs'][str(r.BINDING.relative_to(r.ROOT))], r.read(r.RECORD)['binary'])
        with patch.object(r.fp32, 'receipt', return_value={}):
            with self.assertRaisesRegex(ValueError, 'binding drift'):
                r.manifest(self.family)

    def test_tables(self):
        for family in r.FAMILIES:
            p = r.manifest(family)
            seen = set()
            for seed in r.SEEDS:
                trial = p['trials'][str(seed)]
                rows = r.lineups(family, seed)
                self.assertEqual(trial['lineups_sha256'], r.sha256(r.table(rows)).hexdigest())
                counts = Counter(tuple(row[:3]) for row in rows)
                self.assertEqual(counts, {tuple(k):64 for k in r.pins()['kits'][family]})
                self.assertEqual({a for row in rows for a in row[3:]}, set(r.IDS))
                self.assertTrue(any(len(set(row[3:])) < 3 for row in rows))
                seen.update(tuple(sorted(row[3:])) for row in rows)
                cmd = trial['argv']
                self.assertEqual(cmd[-len(r.common_args()):], r.common_args())
                self.assertEqual(cmd[cmd.index('--seed')+1], str(seed))
                for key, value in (('--learner-delay','9'),('--historical-every','2'),('--min-games','1')):
                    bad = cmd.copy()
                    bad[bad.index(key)+1] = value
                    with self.assertRaises(ValueError):
                        r.parsed(bad, rows)
            self.assertEqual(len(seen), 512)
        self.assertFalse('pufferlib._C' in sys.modules)
        self.assertFalse(r.OUT.exists())

    def test_geometry(self):
        import native_vector as vec
        with patch.object(vec.C, 'CDLL'), patch.object(vec.counters, 'bind'):
            v = vec.NativeVector(SimpleNamespace(__file__='unused'), r.WORKERS, r.BUFFERS, r.BANKS, 1)
        self.assertEqual((v.primary_rows, v.total_agents, v.learner_rows, v.live_per_bank,
                          v.historical_per_bank, v.physical_per_step), (48, 576, 192, 24, 96, 384))
        self.assertEqual(v.expected_layout(), [[3,2,2,1+b,b] for b in (0,1)]*96)
        self.assertEqual(r.STEPS // (v.learner_rows*128), 10000)
        self.assertEqual(r.STEPS % (v.learner_rows*128), 0)
        np = vec.np
        ratio = np.nextafter(np.float32(v.learner_rows/v.total_agents), np.float32(np.inf))
        self.assertEqual(int(ratio * (v.total_agents*128) / 12288), 2)

    def test_reservation_and_resources(self):
        with patch.object(r.subprocess,'Popen',side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, 'pin'):
                r.launch(self.plan, self.seed, 'stale')
        r.reserve(self.plan, self.seed)
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            r.reserve(self.plan, self.seed)
        with self.assertRaisesRegex(ValueError, 'family'):
            r.reserve(r.manifest(r.FAMILIES[1]), r.SEEDS[1])
        r.reserve(self.plan, r.SEEDS[1])
        with patch.object(r.shutil, 'disk_usage', return_value=SimpleNamespace(free=30*2**30)), \
             patch.dict(os.environ, r.ENV), patch.object(r.subprocess,'check_output') as smi:
            smi.side_effect = ['7700','', '7600', '7800','123']
            r.preflight()
            with self.assertRaisesRegex(ValueError, 'memory'):
                r.preflight()
            with self.assertRaisesRegex(ValueError, 'compute'):
                r.preflight()
            with patch.object(r, 'A', r.OUT.parent):
                for folder in (r.OUT, r.A, r.A/'horizon01', r.A/'teacher_screen01', r.A/'defense01'):
                    folder.mkdir(exist_ok=True)
                    (folder/'PAUSE').touch()
                    with self.assertRaisesRegex(ValueError, 'paused'):
                        r.preflight()
                    (folder/'PAUSE').unlink()

    def mock_outputs(self, overlap=True):
        # Keep the production geometry, final checks and metric cadence logic,
        # substituting only four updates and a two-update reporting interval.
        import pufferlib
        for key, value in [('STEPS', 4*r.BATCH), ('METRICS', 2*r.BATCH),
                           ('FINAL', f'checkpoints/policy-{8*r.BATCH:09d}.bin')]:
            change = patch.object(r, key, value)
            change.start()
            self.addCleanup(change.stop)
        self.plan = r.manifest(self.family)
        dest = r.reserve(self.plan, self.seed)
        trial = self.plan['trials'][str(self.seed)]
        argv = trial['argv'][3:]
        train, native, lib = self.train, Mock(__file__=str(r.BINDING), gpu=True), Mock()
        trainer = SimpleNamespace(global_step=0, hypers=SimpleNamespace(prio_beta0=.5))
        native.create_pufferl.return_value = trainer
        native.num_rollout_slots.return_value = 2 if overlap else 1
        native.bopl_v4_overflow.return_value = [0]*4
        weights = bytearray(Path(argv[argv.index('--init-weights')+1]).read_bytes())
        def save(_, name):
            if trainer.global_step:
                weights[0] ^= 1
            Path(name).write_bytes(weights)
        native.save_weights.side_effect = save
        lib.bopl_vec_reset.return_value = lib.bopl_bank_ablate_install.return_value = 0
        lib.bopl_bank_actflags_install.return_value = lib.bopl_bank_delay_install.return_value = 0
        def attach(v, _):
            v.gpu_obs_ptr = 0
        collected = credited = 0
        def rollout(_):
            nonlocal collected
            collected += 1
            return .1
        def update(_):
            # Patched PufferLib advances global_step on train, not on rollout.
            trainer.global_step += 3*r.BATCH
        def snapshot(*_):
            step = r.BATCH * collected
            return dict(train.empty_counters(), learner_steps=step, game_steps=2*step, matches=222*collected,
                        opponent_game_decisions=step, map_matches={str(m):2*collected for m in trial['maps']})
        def log(_):
            nonlocal credited
            # First overlapped train sees two rollouts; the last sees no new one.
            n = (collected-credited)*222
            credited = collected
            env = dict(n=n, hist_n_bank_0=.5, hist_n_bank_1=.5, hist_score_bank_0=.5,
                       hist_decided_bank_0=.5, hist_decided_bank_1=.5, hold_1=1.) if n else {}
            loss = dict(policy=0., value=0., kl=0., entropy=0., gradient_norm=0., clipfrac=0.,
                        learning_rate=2e-5, entropy_coefficient=.0005)
            return dict(env=env, perf={}, loss=loss, agent_steps=trainer.global_step,
                        epoch=trainer.global_step//(3*r.BATCH))
        native.log.side_effect = log
        native.train.side_effect = update
        native.rollouts.side_effect = native.rollouts_finish.side_effect = rollout
        pufferl = Mock()
        ini = configparser.ConfigParser()
        ini.read(r.PUFF/'config/bopl.ini')
        pufferl.load_config.return_value = dict(train={}, vec={}, policy={}, env=dict(warmup_ticks=ini.getint('env','warmup_ticks')))
        with ExitStack() as stack:
            enter = stack.enter_context
            enter(patch.dict(os.environ, dict(r.ENV, CUDA_VISIBLE_DEVICES='', BOPL_GPU_SPLIT='0')))
            enter(patch.object(sys, 'argv', argv))
            enter(patch.dict(sys.modules, {'torch': Mock(), 'pufferlib._C': native}))
            enter(patch.object(pufferlib, '_C', native, create=True))
            enter(patch.object(pufferlib, 'pufferl', pufferl, create=True))
            enter(patch('ctypes.CDLL', return_value=lib))
            enter(patch.object(train.counters, 'bind', return_value=lib))
            enter(patch.object(train.counters, 'snapshot', snapshot))
            enter(patch.object(train.signal, 'signal'))
            for fn in ('install_loadout_set', 'install_loadout_kits', 'install_loadout_weights', 'install_style'):
                enter(patch.object(train, fn))
            train.install_style.return_value.read.return_value = None
            enter(patch.object(train.NativeVector, 'attach', attach))
            with redirect_stdout(io.StringIO()):
                train.main()
            self.assertEqual(train.install_loadout_set.call_args.args[1], r.lineups(self.family, self.seed))
        self.assertEqual(native.train.call_count, 4)
        self.assertEqual(native.rollouts_finish.call_count, 3 if overlap else 0)
        self.assertEqual(lib.bopl_bank_delay_install.call_args_list, [call(0,0),call(1,0)])
        self.assertEqual([c.args[1:] for c in native.load_frozen_bank.call_args_list],
                         [(b, str(dest/'train'/r.INITIAL)) for b in (0,1)])
        return dest

    def test_serial(self):
        dest = self.mock_outputs(overlap=False)
        self.assertEqual(r.receipt(self.plan, self.seed, dest)['matches'], 888)

    def test_receipt_and_watchdog(self):
        dest = self.mock_outputs()
        root = dest/'train'
        def receipt():
            return r.receipt(self.plan, self.seed, dest)
        result = receipt()
        (dest/'receipt.json').write_bytes(r.canonical(result))
        self.assertEqual(r.verify(self.plan, self.seed), result)
        proc = Mock(pid=os.getpid(), returncode=0)
        proc.poll.side_effect = [None,0]
        with patch.object(r, 'guard'):
            r.monitor(proc, self.plan, self.seed, dest)
        for end in (600, 7200):
            proc.poll.side_effect = [None]
            with patch.object(r, 'guard'), patch.object(r.time, 'monotonic', side_effect=[0, end]), \
                    self.assertRaisesRegex(ValueError, 'timeout'):
                r.monitor(proc, self.plan, self.seed, dest)
        for name, key, bad in [('config.json', 'learner_delay_ticks', 9), ('pool/state.json', 'global_step', 1),
                               ('result.json', 'status', 'stopped')]:
            path = root/name
            good = path.read_bytes()
            path.write_bytes(r.canonical(dict(r.read(path), **{key:bad})))
            with self.assertRaises(ValueError):
                receipt()
            path.write_bytes(good)
        path = root/'pool/state.json'
        good = path.read_bytes()
        record = r.read(path)
        record['pool']['banks'][0]['cur_opp_path'] = 'rogue'
        path.write_bytes(r.canonical(record))
        with self.assertRaisesRegex(ValueError, 'cur_opp_path'):
            receipt()
        path.write_bytes(good)
        path = root/'metrics.jsonl'
        good = path.read_bytes()
        for bad in (good.split(b'\n',1)[1], good.replace(b'"kl": 0.0',b'"kl": NaN',1)):
            path.write_bytes(bad)
            with self.assertRaises(ValueError):
                receipt()
        path.write_bytes(good.replace(b'"kl": 0.0',b'"kl": 0.1',1))
        with self.assertRaisesRegex(ValueError, 'receipt drift'):
            r.verify(self.plan, self.seed)
        path.write_bytes(good)
        (root/r.FINAL).write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'hash'):
            receipt()


if __name__ == '__main__':
    unittest.main()
