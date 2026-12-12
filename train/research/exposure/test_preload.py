"""Exercise the real trainer loop and PFSP with CPU-only stand-ins for native calls."""
from contextlib import ExitStack, redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pufferlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import registry_pair as pair
import preload
import recipe

t = pair.t


class PreloadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.base = Path(tmp.name) / 'registries'
        cls.receipt = pair.prepare(cls.base, 'close-brawl')
        cls.init = pair.ROOT / cls.receipt['sources']['142b']['path']

    def args(self, arm, extra):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / 'run'
        return ['preload.py', *recipe.arguments(pair, self.base, arm, self.out, recipe.SEEDS[0]), *extra]

    def exercise(self, arm, *, overlap=True, error=None):
        for key, value in [('STEPS', 3 * preload.LEARNER), ('UPDATES', 3)]:
            ctx = patch.object(recipe, key, value)
            ctx.start()
            self.addCleanup(ctx.stop)
        argv = self.args(arm, [])
        binding, = Path(pufferlib.__file__).parent.glob('_C.*.so')
        native, lib = Mock(__file__=str(binding), gpu=True), Mock()
        trainer = SimpleNamespace(global_step=0, hypers=SimpleNamespace(prio_beta0=0.5))
        device = {}

        def readback(_, bank):
            if error == 'read-error':
                raise RuntimeError('device read failed')
            if bank == 3 and error == 'bad-final' and n == 3:
                return device[0]
            if bank == 3 and error == 'bad-load':
                return b'not loaded'
            return device[bank]

        native.load_frozen_bank.side_effect = lambda _, b, path: device.update({b: Path(path).read_bytes()})
        if error == 'missing':
            del native.frozen_bank_bytes
        else:
            native.frozen_bank_bytes.side_effect = readback
        native.create_pufferl.return_value = trainer
        native.num_rollout_slots.return_value = 2 if overlap else 1
        native.log.return_value = dict(env={}, perf={}, loss=dict(learning_rate=.001, entropy_coefficient=.01))
        native.bopl_v4_overflow.return_value = [0]*4
        native.save_weights.side_effect = lambda _, dest: shutil.copyfile(self.init, dest)
        lib.bopl_vec_reset.return_value = lib.bopl_bank_kit_redraw_count.return_value = 0
        lib.bopl_bot_kit_install.return_value = lib.bopl_bank_ablate_install.return_value = 0
        lib.bopl_bank_actflags_install.return_value = 0
        delays, gen, flags, writers = [0]*4, [0]*4, [1]*4, [0]*4
        counts, rows = np.zeros((4, 2), int), np.zeros((4, 2, 64, 6), int)

        def delay(b, ticks):
            delays[b] = ticks + 1
            return 0

        def install(b, flat, count):
            gen[b] += 1
            counts[b, 1] = count
            for i in range(count):
                rows[b, 1, i] = flat[6*i:6*i+6]
            return gen[b]

        lib.bopl_bank_delay_install.side_effect = delay
        lib.bopl_bank_kits_install.side_effect = install
        n = 0
        lay = np.zeros((128, 22), np.int32)

        def attach(v, _):
            v.gpu_obs_ptr = 0
            lay[:, [0, 1, 2, 3, 5]] = v.expected_layout()
            lay[:, 4] = np.arange(128) // 8 % 2

        def read(*_):
            pins, dealt = np.zeros((128, 4), np.int32), np.zeros((128, 6), np.int32)
            for i in np.flatnonzero(lay[:, 2]):
                b = lay[i, 5]
                pins[i, 3] = gen[b]
                if counts[b, 1]:
                    pins[i, 2] = 1
                    side = 1 - lay[i, 4]
                    dealt[i, 3*side:3*side+3] = rows[b, 1, (i//8) % 4, :3]
            if n == 1:
                if error == 'off-kit':
                    dealt[7] = 0
                if error == 'pin':
                    pins[1, 2] = 1
                if error == 'stale':
                    pins[7, 3] = 0
                if error == 'routing':
                    lay[7, 7] -= 1
            return lay, dealt, pins

        def rollout(_):
            nonlocal n
            n += 1
            trainer.global_step += 448 * 128
            lay[:, 7] += 128
            if n == 1 and error == 'delay':
                delays[3] = 0
            if n == 1 and error == 'writer':
                writers[3] = 17
            if n == 1 and error == 'flags':
                flags[1] = 6
            return .1

        def snapshot(*_):
            return dict(t.empty_counters(), learner_steps=preload.LEARNER*n, game_steps=preload.PHYSICAL*n,
                        opponent_game_decisions=(preload.PHYSICAL-preload.LEARNER)*n)

        native.rollouts.side_effect = native.rollouts_finish.side_effect = rollout
        pufferl = Mock()
        pufferl.load_config.return_value = dict(train={'gae_lambda': .95}, vec={}, policy={}, env={})
        with ExitStack() as stack:
            enter = stack.enter_context
            enter(patch.dict(os.environ, BOPL_RL_BACKEND='rust', CUDA_VISIBLE_DEVICES='', BOPL_GPU_SPLIT='0',
                             BOPL_OMP_THREADS='1'))
            enter(patch.object(sys, 'argv', argv))
            enter(patch.dict(sys.modules, {'torch': Mock(), 'pufferlib._C': native}))
            enter(patch.object(pufferlib, '_C', native, create=True))
            enter(patch.object(pufferlib, 'pufferl', pufferl, create=True))
            enter(patch('ctypes.CDLL', return_value=lib))
            enter(patch.object(t.counters, 'bind', return_value=lib))
            enter(patch.object(t.counters, 'snapshot', snapshot))
            enter(patch.object(t.signal, 'signal'))
            for fn in ('install_loadout_set', 'install_loadout_kits', 'install_loadout_weights', 'install_style'):
                enter(patch.object(t, fn))
            t.install_style.return_value.read.return_value = None
            enter(patch.object(t.NativeVector, 'attach', attach))
            enter(patch.object(t.bank_kits, 'read', read))
            enter(patch.object(preload, 'tables', lambda _: (delays, flags, writers, gen, counts, rows)))
            if error in ('pending', 'load'):
                def tamper(trainer, backend, pool, ledger, epoch):
                    if error == 'load':
                        backend.load_frozen_bank(trainer, 3, pool['banks'][0]['cur_opp_path'])
                    pool['banks'][3]['pending_opp_path'] = pool['banks'][0]['cur_opp_path']
                enter(patch.object(t.native_selfplay, 'step', tamper))
            with redirect_stdout(io.StringIO()):
                receipt = preload.run(t, arm)
        initial = str(self.out / 'checkpoints/policy-000000000.bin')
        expected = [initial]*3 + [initial if arm == 'plain' else str(self.base / arm / 'teacher.bin')]
        self.assertEqual([c.args[1:] for c in native.load_frozen_bank.call_args_list], list(enumerate(expected)))
        self.assertEqual(receipt['bank_weights_sha256'], [pair.reg.sha256_file(p) for p in expected])
        self.assertEqual(receipt, json.loads((self.out / 'exposure.json').read_text()))
        self.assertEqual(receipt['device_load_sha256'], receipt['bank_weights_sha256'])
        self.assertEqual(receipt['device_final_sha256'], receipt['bank_weights_sha256'])
        self.assertEqual(native.frozen_bank_bytes.call_count, 8)
        self.assertEqual(receipt['updates'], 3)
        self.assertEqual(receipt['rollout_checks'], 3)
        self.assertEqual(receipt['reset_checks'], 1)
        self.assertEqual(receipt['teacher_steps'], 0 if arm == 'plain' else 3 * 2048)
        self.assertEqual(receipt['pinned_envs'], [0]*3 + [0 if arm == 'plain' else 16])
        self.assertEqual(receipt['bank_delay_ticks'], [0]*4)
        self.assertEqual((receipt['off_kit'], receipt['swaps']), (0, 0))
        self.assertEqual(native.train.call_count, 3)
        self.assertEqual(pufferl.load_config.return_value['env']['bank_kits'], 1)
        self.assertEqual(lib.bopl_bank_kits_install.call_count, 4)
        self.assertEqual(gen, [1]*4)
        self.assertEqual(counts[:, 1].tolist(), [0, 0, 0, 0 if arm == 'plain' else 4])
        config = json.loads((self.out / 'config.json').read_text())
        self.assertEqual(config['bank_kits']['pinned_opponents'], [] if arm == 'plain' else ['auto'])

    def test_fresh_registry_import_preserves_trainer_and_backend(self):
        native = Mock()
        original_backend = t.native_selfplay.CheckedBackend
        argv = self.args('plain', [])
        with patch.object(sys, 'argv', argv), patch.dict(sys.modules, {'pufferlib._C': native}), \
                patch.object(pufferlib, '_C', native, create=True), patch.object(pufferlib.selfplay, '_C', native):
            a = t.arguments()
            original_path = sys.path.copy()
            sys.modules.pop('registry_pair')
            preload.inputs(t, a, 'plain')
            self.assertEqual(sys.path, original_path)
            self.assertIs(pufferlib._C, native)
            self.assertIs(pufferlib.selfplay._C, native)
            self.assertIs(sys.modules['pufferlib._C'], native)
            self.assertIs(sys.modules['native_selfplay'], t.native_selfplay)
            self.assertIs(t.native_selfplay.CheckedBackend, original_backend)
            self.assertIsNot(sys.modules['registry_pair'].t, t)

    def test_preload_all_arms_serial_and_overlap(self):
        for arm in ('plain', 's3', 'w4'):
            for overlap in (True, False):
                with self.subTest(arm=arm, overlap=overlap):
                    self.exercise(arm, overlap=overlap)

    def test_reject_corruption_on_first_async_rollout_and_swaps(self):
        for arm, error, msg in [('w4', 'off-kit', 'off-kit'), ('plain', 'pin', 'extra pin'), ('s3', 'stale', 'stale'),
                                ('plain', 'stale', 'stale'), ('plain', 'delay', 'non-D0'), ('s3', 'routing', 'per-environment'),
                                ('s3', 'writer', 'writer drift'), ('plain', 'flags', 'action'),
                                ('s3', 'pending', 'armed'), ('w4', 'load', 'unexpected bank load')]:
            with self.subTest(error=error):
                with self.assertRaisesRegex(RuntimeError, msg):
                    self.exercise(arm, error=error)
                self.assertFalse((self.out / 'exposure.json').exists())
                self.assertEqual(json.loads((self.out / 'result.json').read_text())['status'], 'failed')

    def test_reject_missing_failed_stale_or_corrupt_bank_readback(self):
        for error, msg in [('missing', 'missing frozen_bank'), ('read-error', 'device read failed'),
                           ('bad-load', 'device weight mismatch'), ('bad-final', 'device weight mismatch')]:
            with self.subTest(error=error), self.assertRaisesRegex(RuntimeError, msg):
                self.exercise('w4', error=error)
            self.assertFalse((self.out / 'exposure.json').exists())

    def test_reject_flag_errors_before_starting(self):
        for arm, bad in [('plain', ['--learner-delay', '9']), ('plain', ['--pinned-opponents', 'auto']),
                         ('plain', ['--min-games', '1']), ('s3', ['--pinned-mirror']), ('s3', ['--resume']),
                         ('w4', ['--opponents-file', str(self.base / 's3/registry.json')]),
                         ('w4', ['--loadout-pool', 'all']), ('w4', ['--steps', '5']),
                         ('plain', ['--loadout-no-dup']), ('w4', ['--seed', '123']),
                         ('s3', ['--minibatch-div', '4']), ('plain', ['--gamma', '.99']),
                         ('s3', ['--loadout-weights', '4=3'])]:
            with self.subTest(bad=bad), patch.object(sys, 'argv', self.args(arm, bad)), patch.object(t, 'main') as main:
                with self.assertRaises(RuntimeError):
                    preload.run(t, arm)
                main.assert_not_called()
                self.assertFalse(self.out.exists())


if __name__ == '__main__':
    unittest.main()
