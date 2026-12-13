"""Synthetic binding integration for FM01. No CUDA, simulator, study outputs or weights.

Exercise the real parser, trainer loop, checkpoint writer, pool, and FM worker.
The challenge harness creates a fake nine-delay parent in temporary storage.
The synthetic game schedule deliberately makes the two banks finish games
at different rates. Physical rows come from NativeVector's own permutation.
"""
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from challenger_route import test_route as model
from mix_design import deals, design, units
from response import run as r
from mix_run import audit, engine

SEED = 73413  # parser fixture, not a study seed
UPDATES = 100


class Binding(model.World):
    def __init__(self, *args, fault=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.trainer.hypers.prio_beta0 = .2
        self.fault = fault
        self.completed = Counter()
        self.per_map = Counter()
        self.reported = Counter()
        self.expected = []
        self.seen = []
        self.boundaries = []
        self.by_boundary = []
        self.native.save_momentum.side_effect = self.save_momentum

        self.native.bopl_v4_overflow.side_effect = self.packing

    def packing(self):
        n = self.trainer.global_step // (128*self.vector.total_agents)
        # Include interior bursts invisible to instantaneous metrics, and
        # coincident overflows on two sets so total updates are not additive.
        excess = {1:1, 37:49, 53:8000}.get(n,0)
        slimes = 32 if n == 37 else 0
        return [0,0,excess,slimes, 24576,73728,221184 if excess else 120005,
                98304 if slimes else 190, 12288,0,0,0,0]

    def save_momentum(self, trainer, path):
        # Sparse zero arrays + synthetic Adam step for the receipt, not a
        # simulated optimizer. The actual checkpoint path is the trainer's.
        with Path(path).open('wb') as f:
            f.seek(3*len(self.learner))
            f.write(np.float32(2 * trainer.global_step // (128*self.vector.total_agents)).tobytes())

    def attach(self, v):
        self.vector = v
        v.gpu_obs_ptr = 0
        self.layout = np.full((v.workers, 22), -1, dtype=np.int32)
        self.layout[:, [0, 1, 2, 3, 5]] = v.expected_layout()
        perm = v.permutation(self.layout)
        self.kits = np.empty((v.workers, 6), dtype=np.int32)
        self.pins = np.zeros((v.workers, 4), dtype=np.int32)
        self.draws = []
        slot = 0
        for i, row in enumerate(self.layout):
            row[8:8+row[0]] = perm[slot:slot+row[0]]
            slot += row[0]
            row[6:8] = 0
            self.draws.append(deals.stream(SEED, i, self.maps, row[5] >= 0))
            self.deal(i)  # identity reset

        def reset(_):
            self.events.append(('reset',))
            for i in range(v.workers):
                self.deal(i)
            return 0
        self.lib.bopl_vec_reset.side_effect = reset

    def deal(self, i):
        _, arena, seat, *ids = next(self.draws[i])
        self.kits[i] = ids
        self.pins[i, 0] = arena
        self.layout[i, 4] = seat
        self.layout[i, 6] += 1

    def rollout(self, _):
        self.collected += 1
        if self.fault == 'inherit' and self.collected == 3:
            self.tables['delay'][1] = 0
        self.events.append(('rollout', [b == self.initial_bytes for b in self.banks],
                            {k: list(v) for k, v in self.tables.items()}))
        self.layout[:, 7] += 128
        for i, row in enumerate(self.layout):
            bank = int(row[5])
            # Offset workers within each route. Occasionally finish twice in
            # one rollout to force the unseen-completion reconstruction path.
            period = {0: 4, 1: 7, -1: 5}[bank]
            if (self.collected + i // (2*self.vector.every)) % period == 0:
                for _ in range(1 + (self.collected % 9 == 0)):
                    self.completed[bank] += 1
                    self.per_map[str(self.pins[i, 0])] += 1
                    self.deal(i)
        if self.fault == 'slots' and self.collected == 3:
            self.layout[1, 8] = self.layout[0, 8]
        return .1

    def load_weights(self, trainer, path):
        super().load_weights(trainer, path)
        self.initial_bytes = self.learner

    def train(self, _):
        if self.trainer.global_step == 0:
            # Mutate once after the step-zero save; avoid copying a large
            # synthetic policy every iteration, keep frozen bank bytes intact.
            self.learner = (np.frombuffer(self.learner, '<f4') * np.float32(.9999)).tobytes()
        self.trainer.global_step += self.vector.total_agents * 128
        if self.fault == 'padding' and self.collected == 3:
            self.trainer.global_step -= 128
        self.events.append(('train',))

    def read(self, lib, ptr, workers):
        assert lib is self.lib and ptr == 0 and workers == self.vector.workers
        self.boundaries.append(self.collected)
        self.by_boundary.append(self.completed.copy())
        return self.layout.copy(), self.kits.copy(), self.pins.copy()

    def snapshot(self, *_):
        v = self.vector
        steps = 128*self.collected
        counts = self.t.empty_counters()
        counts.update(learner_steps=v.learner_rows*steps, game_steps=v.physical_per_step*steps,
                      opponent_game_decisions=2*v.historical_per_bank*steps,
                      matches=self.completed.total(), map_matches=dict(self.per_map))
        counts['telemetry'][12] = float(self.completed.total()+self.completed[-1])
        if self.collected == 3:
            if self.fault == 'terminals':
                counts['telemetry'][12] = float(self.completed.total())
            if self.fault == 'frozen_clock':
                counts['opponent_game_decisions'] += 1
        return counts

    def log(self, trainer):
        out = super().log(trainer)
        if trainer.global_step:
            out['loss'].update(prio_beta=trainer.hypers.prio_beta, entropy_coefficient=trainer.hypers.ent_coef)
        out['epoch'] = trainer.global_step // (128*self.vector.total_agents)
        target = self.completed.copy()
        if self.collected == 2 and self.fault == 'lag':
            target[0] -= 1  # paid back on the next update: closure totals still match
        delta = target - self.reported
        self.reported = target
        # c_step logs one n per physical seat, not one per match. PufferLib
        # normalizes the bank counts by n in float32; credit() rounds back.
        n = 2 * delta.total()
        if self.fault == 'final_credit' and self.collected == UPDATES and not n:
            n, delta[1] = 2, 1
        out['env'] = env = dict(n=n, hold_1=1.) if n else {}
        for bank in range(2):
            k = 1-bank if self.fault == 'swap' else bank
            if delta[k]:
                env[f'hist_n_bank_{bank}'] = float(np.float32(delta[k] / n))
                env[f'hist_decided_bank_{bank}'] = env[f'hist_n_bank_{bank}']
        if self.collected:
            self.expected.append((self.collected, self.completed[0], self.completed[1]))
        return out


class Worker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or any(k.startswith('BOPL') for k in os.environ):
            raise RuntimeError('CUDA hidden and clean environment required')
        # Keep the dummy binding (the trainer requires an in-repo path) here.
        with patch.object(model, 'HERE', HERE):
            h = cls.h = model.Harness()
        cls.addClassCleanup(h.tmp.cleanup)
        cls.addClassCleanup(h.inside.cleanup)
        scratch = h.run('synthetic-parent', None, delay=9)
        if scratch.error:
            raise scratch.error
        cls.parent = scratch.final
        cls.identity = h.t.checkpoint_identity(cls.parent)
        assert h.t.registry.trained_delay(cls.parent) == 9

    def simulate(self, arm, fault=None):
        h = self.h
        dest = h.root / str(fault) / f'{arm.lower()}_{SEED}'
        dest.mkdir(parents=True)
        parent = dict(self.identity, path=str(self.parent))
        # Test-only fixture seed, outside the live reservation. The real
        # canary/full assignment rules are covered by the design tests.
        with patch.object(units, 'jobs', return_value=[(arm, SEED)]):
            job = engine.Job(arm, SEED, True, dest)

        def drive(t, args, w):
            step = t.native_selfplay.step
            t.install_style.return_value.read.return_value = dict(scale=1., paid_per_decision=0.,
                terms={'early_kill': dict(pay_per_decision=0.)})
            cfg = {}

            class Captured(Exception):
                pass

            def capture(path, data):
                assert path == dest/'train/config.json'
                cfg.update(json.loads(r.canonical(data)))
                raise Captured

            # A dry pass generates a config with the fake paths and binding
            # defaults. No study files or design.expected() are read here.
            with patch.object(t, 'atomic_json', capture), patch.dict(os.environ), patch.object(sys, 'argv', sys.argv[:]):
                with self.assertRaises(Captured):
                    t.main()
            (dest/'train').rename(dest/'probe')
            w.config, w.job = cfg, job
            # Native banner is a fixture; no actual native training binary runs.
            rows = {'F': '96 of 144', 'M': '64 of 80'}[arm]
            (dest/'train.log').write_text(
                f'bopl batched rollout forward: 3 groups, {rows} rows per buffer, '
                'H=512, layers=1, zero_copy=0 (actions 0), tf32=0, bf16=0, sparse_obs=1\n'
                'policy v4/v5 chain\npacked observation rows\nmemcpys captured in the graph\n'
                'v4 train graph: slot 0\nv4 train graph: slot 1\n')

            def observe(trainer, backend, pool, ledger, epoch):
                banks = tuple(b['hist_n'] for b in pool['banks'])
                w.seen.append((w.collected, *banks))
                return step(trainer, backend, pool, ledger, epoch)

            with patch.object(engine.Job, 'config', side_effect=lambda: deepcopy(cfg)), patch.object(t.native_selfplay, 'step', observe), \
                    patch.object(t.NativeVector, 'attach', lambda v, trainer: w.attach(v)), \
                    patch.object(t.bank_kits, 'library', return_value=w.lib), patch.object(t.bank_kits, 'read', w.read), \
                    patch.object(engine, 'bank_views', model.route.tables):
                w.contract = job.contract()
                engine.train(t, job, w.contract)
                callback = audit.progress(job, w.contract)
                callback(os.getpid())
                callback(os.getpid())  # should not reconsume metrics
                w.receipt = audit.receipt(job, w.contract)

        with patch.object(r, 'GAME', h.game), patch.object(r, 'pins', return_value={'models': {'142b': parent}}):
            cmd = design.command(arm, SEED, dest, short=True)
            with patch.object(h, 'argv', return_value=(dest, cmd[3:])), patch.object(model, 'World', Binding):
                return h.run(arm, self.parent, drive, fault=fault, overlap=fault != 'serial')

    def test_both_arms(self):
        for arm, workers, frozen, physical, padded in [('F',192,2457600,4915200,7372800),
                                                        ('M',128,819200,3276800,4096000)]:
            with self.subTest(arm=arm):
                w = self.simulate(arm)
                if w.error:
                    raise w.error
                sha = self.identity['sha256']
                self.assertEqual(w.events[:4], [('init',sha),('bank',0,sha),('bank',1,sha),('reset',)])
                self.assertEqual(len(w.events), 4+2*UPDATES)
                self.assertEqual(w.faced(), [[True, True]]*UPDATES)
                self.assertEqual(w.live(), [dict(delay=[1,1], actflags=[1,1], ablate=[0,0])]*UPDATES)
                self.assertEqual(w.boundaries, list(range(101)))
                self.assertEqual(w.expected, w.seen)
                self.assertEqual([row[0] for row in w.seen], [*range(2,101),100])
                totals = (2664, 1520, 0) if arm == 'F' else (888, 506, 1422)
                self.assertEqual(tuple(w.completed[i] for i in (0, 1, -1)), totals)
                self.assertEqual(w.completed[-1] > 0, arm == 'M')
                state = r.read(w.out/'pool/state.json')
                self.assertEqual(state['global_step'], padded)
                initial = str(w.out/r.INITIAL)
                bank_games = [w.completed[i] for i in range(2)]
                hist = sum(bank_games)
                self.assertEqual(state['ledger'][initial]['games'], hist)
                self.assertEqual([b['hist_n'] for b in state['pool']['banks']], bank_games)
                self.assertEqual(self.h.t.registry.trained_delay(initial), 0)
                final = w.out / f'checkpoints/policy-{physical:09d}.bin'
                self.assertEqual(final, w.out / units.checkpoint(arm, short=True))
                self.assertNotEqual(r.digest(final), sha)
                self.assertEqual(r.read(w.out/'result.json')['status'], 'complete')
                self.assertEqual((w.dest/'deals.bin').stat().st_size, 101*workers*32*4)
                counts = [json.loads(line) for line in (w.dest/'counts.jsonl').read_bytes().splitlines()]
                self.assertEqual(len(counts), 101)
                for n, frame in enumerate(counts):
                    self.assertEqual((frame['learner_steps'],frame['game_steps'],frame['opponent_game_decisions']),
                                     (n*24576,n*physical//100,n*frozen//100))
                    c = w.by_boundary[n]
                    self.assertEqual(frame['matches'], c.total())
                    self.assertEqual(frame['learner_terminals'], c[0]+c[1]+2*c[-1])
                    self.assertEqual((frame['delays'], frame['flags'], frame['writers']), ([1,1], [1,1], [0,0]))
                metrics = [json.loads(line) for line in (w.out/'metrics.jsonl').read_bytes().splitlines()]
                self.assertEqual([m['update'] for m in metrics], [1, 100])
                for m in metrics:
                    n = m['update']
                    self.assertEqual((m['learner_steps'], m['step'], m['native_agent_steps'],m['opponent_game_decisions']),
                                     (n*24576, n*physical//100, n*padded//100, n*frozen//100))
                    self.assertEqual(m['matches'], counts[n]['matches'])
                    credits = w.by_boundary[min(n+1, UPDATES)]
                    self.assertEqual(m['pool']['pfsp']['games'], credits[0] + credits[1])
                # A plausible but wrong receipt counts historical games only
                # through the optimized rollout, not the one collected ahead.
                wrong_pool = metrics[0]['pool']
                for i, bank in enumerate(wrong_pool['banks']):
                    bank['games'] = w.by_boundary[1][i]
                wrong_pool['pfsp']['games'] = sum(b['games'] for b in wrong_pool['banks'])
                with self.assertRaisesRegex(ValueError, 'metric credit clock'):
                    audit.clocks(w.job, [r.canonical(m) for m in metrics])
                witness = r.read(w.dest/'witness.json')
                self.assertEqual(witness['loads'], [initial]*2)
                with (w.dest/'deals.bin').open('rb') as trace, (w.dest/'counts.jsonl').open('rb') as counters:
                    replay = deals.replay(arm, SEED, w.maps, UPDATES, trace, counters, bank_games, hist)
                self.assertEqual(witness['exposure'], replay)
                self.assertEqual(w.receipt['bank_games'], bank_games)
                self.assertEqual(w.receipt['self_matches'], w.completed[-1])
                self.assertEqual(w.receipt['matches'], w.completed.total())
                self.assertEqual(w.receipt['learner_terminals'], hist+2*w.completed[-1])
                self.assertEqual(w.receipt['path'], str(final))
                self.assertEqual(w.receipt['optimizer_steps'], 200)
                p = w.receipt['packing']
                self.assertEqual(p['observed_entity_affected_slots_bounds'], [170,7730])
                self.assertEqual(p['overflow_updates'], 3)
                self.assertEqual(p['by_set_updates'], [0,0,3,1])
                self.assertEqual(p['dropped'], [0,0,8050,32])
                self.assertEqual(p['peak_dropped'], [0,0,8000,32])
                self.assertEqual(p['demand'][2], 97*120005 + 3*221184 + 8050)
                self.assertEqual(w.receipt['outputs']['packing.bin'], r.digest(w.dest/'packing.bin'))

    def test_faults_refuse_witness(self):
        for fault, reason in [('terminals','learner terminal ledger'), ('slots','route or seat'),
                              ('inherit','bank delay'), ('frozen_clock','clock: opponent_game_decisions'),
                              ('padding','overlap clock'), ('swap','historical credit'), ('lag','historical credit'),
                              ('final_credit','historical credit'), ('serial','overlap clock')]:
            with self.subTest(fault=fault):
                w = self.simulate('M', fault)
                self.assertIsInstance(w.error, ValueError, repr(w.error))
                self.assertRegex(str(w.error), reason)
                self.assertFalse((w.dest/'witness.json').exists())


if __name__ == '__main__':
    unittest.main()
