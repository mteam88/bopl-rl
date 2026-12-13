"""Run the real trainer control loop on an invented host world, never on a GPU."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import resolve as r

INITIAL = 'checkpoints/policy-000000000.bin'
MIDDLE = 'checkpoints/policy-019660800.bin'
FINAL = 'checkpoints/policy-032768000.bin'
OTHER = 'pool/0000000024576000.bin'
RECIPE = 'bb7afa3827788ae1ff58ef72b3a261aa4a37200a9fb7ac1011abbd5a3bcd1c10'


def simulate(rt, dest, fault=None):
    p, t, binding, torch, _ = rt
    recipe = r.resolve(rt)
    r.require(p.checksum(recipe) == RECIPE, 'recipe changed')
    import pufferlib
    from challenger_route.test_route import World

    class Scratch(World):
        active = False

        def save(self, trainer, name):
            path = Path(name).relative_to(dest)
            checkpoint = (path.parent.parent == Path('checkpoints') and path.name == 'weights.bin'
                          and path.parent.name.startswith('.checkpoint-'))
            self.saves.append((trainer.global_step // r.PADDED, self.collected, self.active,
                               'checkpoint' if checkpoint else str(path)))
            Path(name).write_bytes(self.learner)

        def alignment(self, trainer, tag, reset):
            r.require(not self.active and tag in (1, 2), 'alignment lookup')
            old = self.ready[tag-1]
            if reset:
                self.ready[tag-1] = 0
            return old

        def train(self, trainer):
            n = trainer.global_step // r.PADDED + 1
            r.require(self.active == (n < r.UPDATES), 'overlap')
            # Only two changes, to distinguish initial, snapshot and final bytes cheaply.
            if n in (1, 601):
                self.learner = bytes([n % 256]) + self.learner[1:]
            trainer.global_step += r.PADDED

        def start(self, trainer):
            r.require(not self.active, 'duplicate collection')
            if self.collected % 100 == 0:
                r.guard()
            r.require(self.ready == ([0,0] if self.collected == 602 else [32,32]), 'alignment drift')
            self.active = True
            self.events.append(('start', self.collected + 1, tuple(self.banks),
                                {k: list(v) for k,v in self.tables.items()}))

        def rollout(self, trainer):
            if self.collected == 0:
                self.start(trainer)
            r.require(self.active, 'missing start')
            self.active = False
            self.collected += 1
            self.ready = [32,32]  # one synthetic finish per worker
            return .1

        def load_bank(self, trainer, bank, path):
            r.require(not self.active, 'load during rollout')
            if fault == 'silent' and self.collected and bank == 0:
                return
            super().load_bank(trainer, bank, path)

        def snapshot(self, *_):
            n = self.collected
            return dict(t.empty_counters(), learner_steps=n*r.LEARNER, game_steps=n*r.PHYSICAL,
                        matches=128*n, opponent_game_decisions=8192*n,
                        map_matches={str(m): (1+int(i<17))*n for i,m in enumerate(self.maps)})

        def log(self, trainer):
            # Each fake collection has exactly one finish per worker. The first window
            # contains two collections, the last none. Native exclusions tested in swap_credit.
            k = self.collected - self.credited
            skip = int(self.credited < 603 <= self.collected)
            data = super().log(trainer)
            env = dict(n=256*k, hold_1=1.) if k else {}
            if k > skip:
                for bank in range(2):
                    env[f'hist_n_bank_{bank}'] = env[f'hist_decided_bank_{bank}'] = .125
                    env[f'hist_score_bank_{bank}'] = .0625
            return dict(data, env=env, epoch=trainer.global_step//r.PADDED)

    with ExitStack() as s:
        enter = s.enter_context
        enter(patch.dict(os.environ, r.environment(p), clear=True))
        enter(patch.object(sys, 'argv', r.argv(dest)))
        a = t.arguments()
        r.check_args(t, a, dest)
        enter(patch.object(t, 'arguments', return_value=a))
        shape = {key: getattr(a, "v4_" + field) for field, (_, key) in t.V4_SHAPE.items()}
        size = t.layout.policy_v4_weights(a.hidden, a.layers, aim_fourier=a.aim_fourier, aim_ar=a.aim_ar,
                                          **{**t.layout.V4_DEFAULTS, **shape})
        w = Scratch(t, size, a.training_maps, Path(binding.__file__), readback=True, aligned=32)
        w.trainer.hypers.prio_beta0 = .2
        n = w.native
        w.saves, w.ready = [], [32,32]
        n.count_aligned.side_effect = w.alignment
        n.save_weights.side_effect = w.save
        n.rollouts_start.side_effect = w.start

        def allocation(config):
            r.require(r.effective(dest) == recipe['at_create'], 'allocation env drift')
            r.require(config['nccl_id'] == b'' and p.checksum(dict(config, nccl_id='')) ==
                      p.checksum(recipe['config']['native']), 'allocation drift')
            return w.trainer

        n.create_pufferl.side_effect = allocation
        n.save_momentum.side_effect = lambda _, path: Path(path).write_bytes(b'model only')
        for fn in ('load_weights','load_momentum','load_reference_bank','load_ema'):
            getattr(n, fn).side_effect = AssertionError('external learner input')
        enter(patch.object(binding, 'create_pufferl', side_effect=AssertionError('CPU only')))
        enter(patch.dict(sys.modules, {'pufferlib._C': n}))
        enter(patch.object(pufferlib, '_C', n))
        enter(patch.object(torch.cuda, 'init'))
        enter(patch.object(torch.cuda, 'set_device'))
        enter(patch.object(torch, 'manual_seed'))
        enter(patch.object(t.registry, 'load', side_effect=AssertionError('registry')))
        enter(patch('ctypes.CDLL', return_value=w.lib))
        enter(patch.object(t.counters, 'bind', return_value=w.lib))
        enter(patch.object(t.counters, 'snapshot', w.snapshot))
        enter(patch.object(t.signal, 'signal'))
        for fn in ('install_loadout_set', 'install_loadout_kits', 'install_loadout_weights', 'install_style'):
            enter(patch.object(t, fn))
        t.install_style.return_value.read.return_value = None
        enter(patch.object(t.NativeVector, 'attach', lambda v, _: setattr(v, 'gpu_obs_ptr', 0)))
        step = t.native_selfplay.step
        reads, loads, checks = [], [], []

        def read(trainer, bank, expected):
            r.require(not w.active and n.frozen_bank_bytes(trainer, bank) == (dest/expected).read_bytes(),
                      'bank master mismatch')
            reads.append((w.collected, bank, expected))

        class Observed(t.native_selfplay.CheckedBackend):
            def load_frozen_bank(self, trainer, bank, path):
                when = (trainer.global_step // r.PADDED, w.collected)
                target = OTHER if when == (601, 602) and bank == 0 else INITIAL
                r.require(path == str(dest/target), 'unexpected member')
                if w.collected:
                    read(trainer, bank, INITIAL)
                super().load_frozen_bank(trainer, bank, path)
                read(trainer, bank, target)
                loads.append((*when, bank, target))

        def observe(trainer, backend, pool, ledger, epoch):
            u = epoch+1
            r.require(not w.active and trainer.global_step == u*r.PADDED
                      and w.collected == min(u+1, 1000), 'clock drift')
            if fault == 'delay' and u == 600:
                w.tables['delay'][1] = 0
            step(trainer, backend, pool, ledger, epoch)
            picks = [str(dest/OTHER), str(dest/INITIAL)]
            r.require(pool['picks'] == (picks if u >= 600 else []), 'draws')
            r.require([b['pending_opp_path'] for b in pool['banks']] == (picks if u == 600 else [None,None]),
                      'pending draw')
            r.require([b['cur_opp_path'] for b in pool['banks']] == (picks if u >= 601 else [picks[1]]*2),
                      'installed draw')
            r.require(w.tables == dict(delay=[1,1], actflags=[int(u < 601),1], ablate=[0,0]), 'table drift')
            if u in (602,1000):
                read(trainer, 0, OTHER)
                read(trainer, 1, INITIAL)
            h = w.collected
            games = {str(dest/INITIAL): 64*min(602,h) + 32*max(0,h-603)}
            if u > 600:
                games[str(dest/OTHER)] = 32*max(0,h-603)
            r.require({k:v['games'] for k,v in ledger.items()} == games, 'credit or registration drift')
            checks.append(u)

        enter(patch.object(t.native_selfplay, 'CheckedBackend', Observed))
        enter(patch.object(t.native_selfplay, 'step', observe))
        with redirect_stdout(StringIO()):
            t.main()
        r.require(not torch.cuda.is_initialized() and n.create_pufferl.call_count == n.close.call_count == 1,
                  'allocation/close')
    return w, loads, reads, checks


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rt = r.runtime()
        sys.path.insert(0, str(r.HERE.parent))

    def test_resolved(self):
        data = r.resolve(self.rt)
        self.assertEqual(self.rt[0].checksum(data), RECIPE)

    def test_forbid_external_inputs(self):
        p, t, *_ = self.rt
        with TemporaryDirectory() as tmp, patch.dict(os.environ, r.environment(p), clear=True):
            dest = Path(tmp)/'scratch'
            with patch.object(sys, 'argv', r.argv(dest)):
                args = t.arguments()
                for name in ('evaluation_opponents','evaluation_baseline','opponents_file','init_weights',
                             'resume','kl_reference','sync_server','dump_rows'):
                    with self.subTest(name=name), patch.object(args, name, Path('unexpected')), \
                            self.assertRaisesRegex(ValueError, 'not isolated scratch'):
                        r.check_args(t, args, dest)
                sys.argv.extend(['--evaluation-opponents','unexpected'])
                with self.assertRaisesRegex(ValueError, 'recipe drift'):
                    r.check_args(t, args, dest)

    def test_swaps(self):
        with TemporaryDirectory(prefix='cl01-model-') as tmp:
            d = Path(tmp)/'scratch'
            w, loads, reads, checks = simulate(self.rt, d)
            self.assertEqual(loads, [(0,0,0,INITIAL), (0,0,1,INITIAL), (601,602,0,OTHER), (601,602,1,INITIAL)])
            self.assertEqual(w.saves, [(0,0,False,'checkpoint'), (600,601,False,OTHER),
                                       (600,601,True,'checkpoint'), (1000,1000,False,'checkpoint')])
            self.assertEqual([e[0] for e in w.events[:4]], ['bank','bank','reset','start'])
            self.assertEqual(w.events.count(('reset',)), 1)
            self.assertEqual(sorted(str(p.relative_to(d)) for p in (d/'checkpoints').glob('policy-*.bin')),
                             [INITIAL,MIDDLE,FINAL])
            self.assertEqual(len(reads), 10)
            self.assertEqual(checks, list(range(1,1001)))
            self.assertEqual([c.args[1:] for c in w.native.count_aligned.call_args_list], [(1,0),(1,1),(2,0),(2,1)])
            self.assertEqual((d/MIDDLE).read_bytes(), (d/OTHER).read_bytes())
            original, other = (d/INITIAL).read_bytes(), (d/OTHER).read_bytes()
            self.assertEqual(len({original, other, (d/FINAL).read_bytes()}), 3)
            self.assertFalse(Path(str(d/OTHER)+'.json').exists())
            stages = {original: 0, other: 1}
            starts = [(i, tuple(stages[b] for b in banks), tables) for e in w.events if e[0] == 'start'
                      for _,i,banks,tables in (e,)]
            self.assertEqual(starts, [(i, (int(i>=603),0), dict(delay=[1,1],actflags=[int(i<603),1],ablate=[0,0]))
                                      for i in range(1,1001)])
            cfg = json.loads((d/'config.json').read_bytes())
            self.assertEqual(cfg['evaluation_baseline'], str(d/INITIAL))
            self.assertEqual(json.loads((d/'status.json').read_bytes())['status'], 'complete')

    def test_bad_load(self):
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, 'bank master mismatch'):
            simulate(self.rt, Path(tmp)/'scratch', 'silent')

    def test_inherited_delay(self):
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, 'table drift'):
            simulate(self.rt, Path(tmp)/'scratch', 'delay')


if __name__ == '__main__':
    unittest.main()
