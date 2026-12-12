"""Offline only. The real train.main(), pool and backend stack run on a modelled binding.

No GPU, simulator, participant weights or results directories are touched.
B and G are synthetic: B is the final checkpoint of a mocked nine-tick scratch
run and G the final checkpoint of a mocked zero-delay run from B, so both
sidecars were written by the production checkpoint writer.

The model (World) holds what the real binding would hold: learner bytes, one
byte string per bank, and the three host tables with binding.c's +1 encoding.
Every rollout records which bytes and tables were in force when it started.
"""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import configparser
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import route
from response import run as rsp

BATCH = rsp.BATCH
UPDATES = 4
SEED = 20261


def sha(data):
    return sha256(data).hexdigest()


class World:
    def __init__(self, t, size, maps, binding, overlap=True, readback=False, fail=(), aligned=96):
        self.t, self.maps, self.overlap, self.fail, self.aligned = t, maps, overlap, set(fail), aligned
        self.events = []
        self.learner = np.linspace(-1, 1, size, dtype='<f4').tobytes()
        self.banks = [b'creation'] * 2
        self.tables = dict(delay=[0, 0], actflags=[0, 0], ablate=[0, 0])
        self.collected = self.credited = 0
        self.trainer = SimpleNamespace(global_step=0, hypers=SimpleNamespace(prio_beta0=.5))
        n = self.native = Mock(__file__=str(binding), gpu=True)
        n.create_pufferl.return_value = self.trainer
        n.num_rollout_slots.return_value = 2 if overlap else 1
        n.bopl_v4_overflow.return_value = [0] * 4
        n.load_weights.side_effect = self.load_weights
        n.save_weights.side_effect = lambda _, name: Path(name).write_bytes(self.learner)
        n.load_frozen_bank.side_effect = self.load_bank
        n.count_aligned.side_effect = lambda *_: self.aligned
        n.rollouts.side_effect = n.rollouts_finish.side_effect = self.rollout
        n.train.side_effect = self.train
        n.log.side_effect = self.log
        if readback:   # the exposure binding
            n.frozen_bank_bytes.side_effect = lambda _, bank: self.banks[bank]
        else:          # the response_debug binding that trained R and G
            del n.frozen_bank_bytes
        self.readback = readback
        lib = self.lib = Mock()
        lib.bopl_vec_reset.side_effect = lambda _: self.events.append(('reset',)) or 0
        lib.bopl_bank_delay_install.side_effect = lambda b, v: self.install('delay', b, v, v == -1 or v in (0, 1, 5, 9))
        lib.bopl_bank_actflags_install.side_effect = lambda b, v: self.install('actflags', b, v, v >= -1)
        lib.bopl_bank_ablate_install.side_effect = lambda b, v: self.install('ablate', b, v, v >= -1)

    def install(self, name, bank, value, valid):
        if not valid or not 0 <= bank < 2:
            return -1
        self.tables[name][bank] = 0 if value < 0 else value + 1
        return 0

    def load_weights(self, _, path):
        self.learner = Path(path).read_bytes()
        self.events.append(('init', sha(self.learner)))

    def load_bank(self, _, bank, path):
        """pufferl_load_frozen_bank: on failure the bank keeps what it held."""
        data = Path(path).read_bytes() if os.path.isfile(path) else None
        if data is None or len(data) != len(self.learner) or bank in self.fail:
            print(f'pufferl_load_frozen_bank: failed {path}', file=sys.stderr)
            if self.readback and bank not in self.fail:   # readback.patch raises on file errors
                raise RuntimeError('load_frozen_bank failed')
            return
        self.banks[bank] = data
        self.events.append(('bank', bank, sha(data)))

    def rollout(self, _):
        self.collected += 1
        self.events.append(('rollout', [sha(b) for b in self.banks], {k: list(v) for k, v in self.tables.items()}))
        return .1

    def train(self, _):
        weights = np.frombuffer(self.learner, '<f4').copy()
        weights[0] += 1
        self.learner = weights.tobytes()
        self.trainer.global_step += 3 * BATCH   # padded agent steps, as the patched PufferLib counts
        self.events.append(('train',))

    def snapshot(self, *_):
        step = BATCH * self.collected
        return dict(self.t.empty_counters(), learner_steps=step, game_steps=2*step, matches=222*self.collected,
                    opponent_game_decisions=step, map_matches={str(m): 2*self.collected for m in self.maps})

    def log(self, _):
        n = (self.collected - self.credited) * 222
        self.credited = self.collected
        env = dict(n=n, hist_n_bank_0=.5, hist_n_bank_1=.5, hist_score_bank_0=.5,
                   hist_decided_bank_0=.5, hist_decided_bank_1=.5, hold_1=1.) if n else {}
        loss = dict(policy=0., value=0., kl=0., entropy=0., gradient_norm=0., clipfrac=0.,
                    learning_rate=2e-5, entropy_coefficient=.0005)
        return dict(env=env, perf={}, loss=loss, agent_steps=self.trainer.global_step,
                    epoch=self.trainer.global_step // (3 * BATCH))

    # What the learner actually faced.
    def faced(self):
        return [e[1] for e in self.events if e[0] == 'rollout']

    def live(self):
        return [e[2] for e in self.events if e[0] == 'rollout']


class Harness:
    """One temporary tree; every trainer run goes through the production CLI parser."""
    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='challenger-route-')
        self.root = Path(self.tmp.name).resolve()
        self.game = self.root/'game/libsynthetic.so'
        self.game.parent.mkdir()
        self.game.write_bytes(b'not a simulator')
        # The trainer refuses a binding outside the repository and hashes it into the config.
        self.inside = tempfile.TemporaryDirectory(prefix='.modelled-', dir=HERE)
        self.binding = Path(self.inside.name)/'binding.so'
        self.binding.write_bytes(b'not a binding')
        self.t = rsp.trainer_module()
        ini = configparser.ConfigParser()
        ini.read(rsp.PUFF/'config/bopl.ini')
        self.warmup = ini.getint('env', 'warmup_ticks')
        self.rows = rsp.lineups('close-brawl', rsp.SEEDS[0])   # a stand-in table; Step 3 needs a fresh one

    def argv(self, name, init, delay=0, opponents='self', extra=()):
        """The production response command, with four updates and synthetic files."""
        dest = self.root/name
        dest.mkdir()
        (dest/'lineups.txt').write_bytes(rsp.table(self.rows))
        with patch.object(rsp, 'STEPS', UPDATES * BATCH), patch.object(rsp, 'METRICS', 2 * BATCH), \
                patch.object(rsp, 'GAME', self.game):
            cmd = rsp.command(SEED, dest, init)[3:]
        cmd[cmd.index('--learner-delay')+1] = str(delay)
        cmd[cmd.index('--opponents')+1] = opponents
        if init is None:
            at = cmd.index('--init-weights')
            del cmd[at:at+2]
        return dest, cmd + list(extra)

    def run(self, name, init, drive=None, delay=0, opponents='self', extra=(), **world):
        """drive(t, a, world) runs the trainer; the default is the unwrapped CLI."""
        t = self.t
        dest, argv = self.argv(name, init, delay, opponents, extra)
        pufferl = Mock()
        pufferl.load_config.return_value = dict(train={}, vec={}, policy={}, env=dict(warmup_ticks=self.warmup))
        import pufferlib
        with ExitStack() as stack:
            enter = stack.enter_context
            enter(patch.dict(os.environ, dict(rsp.ENV, CUDA_VISIBLE_DEVICES='', BOPL_GPU_SPLIT='0',
                                              BOPL_RL_GAME=str(self.game))))
            enter(patch.object(sys, 'argv', argv))
            a = t.arguments()
            shape = {key: getattr(a, 'v4_' + field) for field, (_, key) in t.V4_SHAPE.items()}
            size = t.layout.policy_v4_weights(a.hidden, a.layers, aim_fourier=a.aim_fourier, aim_ar=a.aim_ar,
                                              **{**t.layout.V4_DEFAULTS, **shape})
            w = World(t, size, a.training_maps, self.binding, **world)
            enter(patch.dict(sys.modules, {'torch': Mock(), 'pufferlib._C': w.native}))
            enter(patch.object(pufferlib, '_C', w.native, create=True))
            enter(patch.object(pufferlib, 'pufferl', pufferl, create=True))
            enter(patch('ctypes.CDLL', return_value=w.lib))
            enter(patch.object(t.counters, 'bind', return_value=w.lib))
            enter(patch.object(t.counters, 'snapshot', w.snapshot))
            enter(patch.object(t.signal, 'signal'))
            for fn in ('install_loadout_set', 'install_loadout_kits', 'install_loadout_weights', 'install_style'):
                enter(patch.object(t, fn))
            t.install_style.return_value.read.return_value = None
            enter(patch.object(t.NativeVector, 'attach', lambda v, _: setattr(v, 'gpu_obs_ptr', 0)))
            # in_dll needs a real library; the model's tables stand in for the live views.
            enter(patch.object(route, 'tables', lambda lib: tuple(w.tables[k] for k in ('delay', 'actflags', 'ablate'))))
            w.error, w.result, w.stderr = None, None, io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(w.stderr):
                try:
                    w.result = drive(t, a, w) if drive else t.main()
                except (Exception, SystemExit) as error:
                    w.error = error
        w.dest, w.out = dest, dest/'train'
        w.initial = w.out/route.INITIAL
        w.final = w.out/f'checkpoints/policy-{2*UPDATES*BATCH:09d}.bin'
        return w


def naive(target, relabel=False, ledger=False):
    """A redirect without route.run's guards, to exhibit the pitfalls."""
    def drive(t, a, w):
        sp = t.native_selfplay
        state, members = sp.state, sp.members
        initial = str(a.output.resolve()/route.INITIAL)
        calls = []

        class Banks(sp.CheckedBackend):
            def load_frozen_bank(self, trainer, bank, path):
                calls.append(path)
                super().load_frozen_bank(trainer, bank, str(target) if len(calls) <= 2 else path)

        def relabelled(*args, **kwargs):
            pool = state(*args, **kwargs)
            for bank in pool['banks']:
                bank['cur_opp_path'] = str(target)
            return pool

        def with_defender(bootstrap, league=()):
            rows = members(bootstrap, league)
            rows[str(target)] = dict(step=None, learner_steps=None, games=0, wins=0, draws=0, name='defender')
            return rows

        with patch.object(sp, 'CheckedBackend', Banks), patch.object(sp, 'state', relabelled if relabel else state), \
                patch.object(sp, 'members', with_defender if ledger else members):
            t.main()
        return calls
    return drive


def routed(defender, parent_sha, defender_sha):
    return lambda t, a, w: route.run(t, a, defender, parent_sha, defender_sha)


class Route(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h = cls.h = Harness()
        cls.addClassCleanup(h.tmp.cleanup)
        cls.addClassCleanup(h.inside.cleanup)
        # B: a nine-tick parent, like pinned 142B. G: a zero-delay response to B.
        b = h.run('make-b', None, delay=9)
        assert b.error is None, b.error
        cls.B = b.final
        g = h.run('make-g', cls.B)
        assert g.error is None, g.error
        cls.G = g.final
        cls.b, cls.g = sha(cls.B.read_bytes()), sha(cls.G.read_bytes())
        assert cls.b != cls.g
        cls.ordinary = g
        reg = h.t.registry
        assert (reg.trained_delay(cls.B), reg.trained_delay(cls.G)) == (9, 0)
        assert reg.action_flags(cls.G) == 0 and reg.writer_ablate(cls.G) == 112

    def check_clean(self, w, bank_sha):
        """Learner at B, both banks at `bank_sha` before reset and in every rollout, zero-delay tables."""
        self.assertIsNone(w.error)
        kinds = [e[0] for e in w.events]
        first = kinds.index('rollout')
        self.assertEqual(w.events[:3], [('init', self.b), ('bank', 0, bank_sha), ('bank', 1, bank_sha)])
        self.assertEqual(kinds[3], 'reset')
        self.assertEqual((kinds.count('reset'), kinds.count('bank'), kinds.count('init')), (1, 2, 1))
        self.assertLess(3, first)
        self.assertEqual(w.faced(), [[bank_sha]*2] * UPDATES)
        self.assertEqual(w.live(), [dict(delay=[1, 1], actflags=[1, 1], ablate=[0, 0])] * UPDATES)
        self.assertEqual(sha(w.initial.read_bytes()), self.b)
        self.assertEqual(kinds.count('train'), UPDATES)
        self.assertEqual(json.loads((w.out/'result.json').read_text())['status'], 'complete')

    def test_redirect_reaches_both_banks_before_first_rollout(self):
        for overlap in (True, False):
            with self.subTest(overlap=overlap):
                w = self.h.run(f'z-{overlap}', self.B, routed(self.G, self.b, self.g), overlap=overlap)
                self.check_clean(w, self.g)
                self.assertEqual(w.result['loads'], [str(self.G)]*2)
                self.assertTrue(w.result['redirected'])
                self.assertEqual(w.result['table_checks'], 1 + UPDATES)
                self.assertIsNone(w.result['device_sha256'])   # the training binding cannot say
                self.assertEqual(w.stderr.getvalue(), '')

    def test_b_arm_uses_the_snapshot(self):
        w = self.h.run('b-arm', self.B, routed(None, self.b, self.b))
        self.check_clean(w, self.b)
        self.assertEqual(w.result['loads'], [str(w.initial)]*2)
        self.assertFalse(w.result['redirected'])
        # Same events as the unwrapped response command: the wrapper only watches.
        self.assertEqual(w.events, self.ordinary.events)

    def test_readback_binding_confirms_device_bytes(self):
        w = self.h.run('z-readback', self.B, routed(self.G, self.b, self.g), readback=True)
        self.check_clean(w, self.g)
        self.assertEqual(w.result['device_sha256'], [self.g]*4)   # two at load, two after the last update

    def test_trainer_outputs_cannot_tell_the_defender(self):
        z = self.h.run('z-outputs', self.B, routed(self.G, self.b, self.g))
        self.assertIsNone(z.error)
        w = self.ordinary
        self.assertNotEqual(z.faced(), w.faced())

        def text(run, name):
            return (run.out/name).read_text().replace(str(run.dest), 'RUN')

        def stable(obj):
            """Drop wall-clock fields, and the hash of the step-zero sidecar: that file embeds
            the run directory (its normalised content is compared below)."""
            if isinstance(obj, dict):
                return {k: stable(v) for k, v in obj.items() if k not in ('elapsed', 'pid', 'metadata_sha256') and not k.endswith(('sps', '_seconds'))}
            return [stable(v) for v in obj] if isinstance(obj, list) else obj

        for name in ('config.json', 'pool/state.json', 'result.json',
                     str(z.final.relative_to(z.out)) + '.json', route.INITIAL + '.json'):
            self.assertEqual(stable(json.loads(text(z, name))), stable(json.loads(text(w, name))), name)
        rows = [[stable(json.loads(line)) for line in text(run, 'metrics.jsonl').splitlines()] for run in (z, w)]
        for x, y in zip(*rows):
            self.assertEqual({k for k in set(x) | set(y) if x.get(k) != y.get(k)}, set())
        self.assertEqual(*rows)
        self.assertEqual({tuple(row['pool_opponents']) for row in rows[0]}, {('self@0', 'self@0')})
        state = json.loads(text(z, 'pool/state.json'))
        self.assertEqual({b['cur_opp_path'] for b in state['pool']['banks']}, {'RUN/train/' + route.INITIAL})

    def test_parent_file_as_defender_plays_nine_tick(self):
        # Unguarded: B by its own path inherits the environment's nine-tick ring.
        w = self.h.run('b-d9', self.B, naive(self.B))
        self.assertIsNone(w.error)
        self.assertEqual(w.faced(), [[self.b]*2] * UPDATES)
        self.assertEqual({tuple(v['delay']) for v in w.live()}, {(0, 0)})
        # Guarded: refused before any bank load.
        w = self.h.run('b-d9-guard', self.B, routed(self.B, self.b, self.b))
        self.assertRegex(str(w.error), 'bank 0: wrong defender weights or runtime settings')
        self.assertEqual(w.events, [('init', self.b)])

    def test_same_bytes_redirect_changes_nothing(self):
        # The canary's no-op arm: start at G, redirect the banks to G's own file.
        x = self.h.run('x', self.G)
        y = self.h.run('y', self.G, routed(self.G, self.g, self.g))
        self.assertIsNone(x.error)
        self.assertIsNone(y.error)
        self.assertTrue(y.result['redirected'])
        self.assertEqual(y.events, x.events)
        self.assertEqual(y.final.read_bytes(), x.final.read_bytes())

    def test_wrong_or_unlabelled_defender_is_refused_before_any_rollout(self):
        bare = self.h.root/'bare.bin'               # right bytes, no sidecar
        shutil.copyfile(self.G, bare)
        w = self.h.run('bare', self.B, naive(bare))
        self.assertEqual(w.faced(), [[self.g]*2] * UPDATES)
        # Inherits the learner's clock and flags: same behaviour, different table.
        self.assertEqual(w.live(), [dict(delay=[1, 1], actflags=[0, 0], ablate=[0, 0])] * UPDATES)
        w = self.h.run('bare-guard', self.B, routed(bare, self.b, self.g))
        self.assertRegex(str(w.error), 'wrong defender weights or runtime settings')
        self.assertNotIn('rollout', [e[0] for e in w.events])

        other = self.h.root/'other.bin'             # wrong bytes under the right sidecar
        other.write_bytes(self.ordinary.initial.read_bytes())
        shutil.copyfile(str(self.G) + '.json', str(other) + '.json')
        w = self.h.run('other-guard', self.B, routed(other, self.b, self.g))
        self.assertRegex(str(w.error), 'wrong defender weights')
        self.assertNotIn('rollout', [e[0] for e in w.events])

        short = self.h.root/'short.bin'             # the trainer's own size check still applies
        short.write_bytes(self.G.read_bytes()[:-4])
        w = self.h.run('short', self.B, naive(short))
        self.assertRegex(str(w.error), "the run's weights are")
        self.assertNotIn('rollout', [e[0] for e in w.events])
        w = self.h.run('missing', self.B, naive(self.h.root/'absent.bin'))
        self.assertRegex(str(w.error), "None bytes")

    def test_relabelling_the_pool_breaks_the_run(self):
        # The defender has no ledger row: the first credited update dies.
        w = self.h.run('relabel', self.B, naive(self.G, relabel=True))
        self.assertIsInstance(w.error, KeyError)
        self.assertEqual(w.error.args, (str(self.G),))
        # With a ledger row the bank is stale (not a candidate), redraws the only
        # candidate and silently puts B back.
        w = self.h.run('relabel-ledger', self.B, naive(self.G, relabel=True, ledger=True))
        self.assertIsNone(w.error)
        faced = w.faced()
        self.assertEqual(faced[0], [self.g]*2)
        self.assertEqual(faced[-1], [self.b]*2)
        self.assertEqual(w.result[2:], [str(w.initial)]*2)   # the pool's own reloads

    def test_silent_native_failure_needs_readback(self):
        # A read or device-copy fault in bank 1: the training binding returns nothing.
        w = self.h.run('silent', self.B, routed(self.G, self.b, self.g), fail={1})
        self.assertIsNone(w.error)
        self.assertEqual(w.result['loads'], [str(self.G)]*2)          # the witness is clean
        self.assertEqual(w.faced(), [[self.g, sha(b'creation')]] * UPDATES)   # the exposure is not
        self.assertIn('pufferl_load_frozen_bank', w.stderr.getvalue())
        w = self.h.run('silent-readback', self.B, routed(self.G, self.b, self.g), fail={1}, readback=True)
        self.assertRegex(str(w.error), 'bank 1: device weights differ')
        self.assertNotIn('rollout', [e[0] for e in w.events])

    def test_league_route_starts_against_b(self):
        # The no-wrapper alternative: name the defender as the only league member.
        reg = self.h.t.registry
        member = dict(name='defender', kind='main', path=str(self.G), id=self.g,
                      metadata_sha256=reg.sha256_file(str(self.G) + '.json'))
        league = dict(schema=reg.SCHEMA, members=[member], league_sha256=reg.league_hash([member]))
        path = self.h.root/'league.json'
        path.write_text(json.dumps(league))
        extra = ['--opponents-file', str(path), '--bank-groups', 'league,league']
        for overlap, aligned in ((True, 96), (False, 96), (True, 0)):
            with self.subTest(overlap=overlap, aligned=aligned):
                w = self.h.run(f'league-{overlap}-{aligned}', self.B, opponents='defender', extra=extra,
                               overlap=overlap, aligned=aligned)
                self.assertIsNone(w.error)
                self.assertEqual(w.live()[0]['delay'], [1, 1])
                faced = w.faced()
                against_b = sum(f == [self.b]*2 for f in faced)
                self.assertEqual(faced[0], [self.b]*2)
                self.assertGreaterEqual(against_b, 2)       # 49,152 learner decisions at the very least
                if aligned:
                    self.assertEqual(faced[-1], [self.g]*2)
                    self.assertEqual(against_b, 3 if overlap else 2)
                else:                                       # alignment is the environment's to grant
                    self.assertEqual(against_b, UPDATES)


if __name__ == '__main__':
    unittest.main()
