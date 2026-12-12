"""CPU-only worker seam and trace tests. No native trainer or game is created."""
from collections import Counter
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dc_run import engine as e
from dc_run.engine import deals, rsp, s, canonical


class Worker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or 'pufferlib._C' in sys.modules:
            raise RuntimeError('use a clean CPU-only interpreter')
        cls.job = dict(s.jobs(True)[0], updates=2)
        cls.rows = s.rows(cls.job)
        cls.cfg = s.config(cls.job)
        # Real Python pool mechanics with response's import-only extension stub.
        cls.sp = rsp.trainer_module().native_selfplay
        cls.frames = [cls.frame(n, done) for n, done in enumerate((0, 2, 3))]

    @classmethod
    def frame(cls, n, completed):
        maps = Counter()
        frame = []
        for i in range(192):
            stream = deals.reset_stream(cls.job['seed'], i, cls.cfg['training_maps'])
            next(stream)
            done = completed if i == 3 else 0
            for _ in range(done):
                maps[str(next(stream)[1])] += 1
            _, arena, index, seat = next(stream)
            row = cls.rows[index]
            kits = row[3:] + row[:3] if seat else row
            frame.append([3, 2, 2, 1+i%2, seat, i%2, 2+done, n*128, *deals.slots(i), *kits, arena, 0, 0, 0])
        return np.asarray(frame, dtype='<i4'), dict(learner_steps=n*rsp.BATCH, game_steps=n*2*rsp.BATCH,
            opponent_game_decisions=n*rsp.BATCH, matches=completed, map_matches=dict(maps), ignored=[1])

    def exercise(self, dest, fault=None):
        output = dest/'train'
        output.mkdir()
        (output/'config.json').write_bytes(canonical(self.cfg))
        initial = str(output/rsp.INITIAL)
        args = NS(seed=self.job['seed'], steps=2*rsp.BATCH, training_maps=self.cfg['training_maps'])
        live = ([1, 1], [1, 1], [0, 0])
        backend = Mock()
        trainer = NS(global_step=0)
        frames = self.frames
        sp = self.sp

        class Vector:
            workers = 192
            backend = None
            n = 0

            def reset(self):
                self.gpu_obs_ptr = self

            def snapshot(self):
                return frames[self.n][1]

        def read(lib, vec, workers):
            frame = frames[vec.n][0]
            return frame[:, :22], frame[:, 22:28], frame[:, 28:]

        def main():
            banks = sp.CheckedBackend(backend)
            for i in range(2):
                banks.load_frozen_bank(trainer, i, initial)
            pool = sp.state(output/'pool', initial, 2, 96, 0, max_size=1, min_games=rsp.STEPS+1,
                            snapshot_interval=3*(rsp.STEPS+1), opp_timeout_steps=3*(rsp.STEPS+1), pfsp_p=1, seed=args.seed)
            ledger = sp.members(initial)
            v = t.NativeVector()
            v.reset()
            for _ in range(3):
                v.snapshot()  # setup calls are not additional boundaries
            if fault == 'reset':
                v.reset()
            if fault == 'reload':
                banks.load_frozen_bank(trainer, 0, initial)
            if fault == 'snapshot':
                banks.save_weights(trainer, initial)
            if fault == 'swap':
                pool['banks'][1]['pending_opp_path'] = initial
            if isinstance(fault, int):
                live[fault][1] ^= 1
            for n in (1, 2):
                v.n = n
                if fault != 'missing' or n != 2:
                    v.snapshot()
            for epoch in range(1 if fault == 'short' else 2):
                trainer.global_step += 3*rsp.BATCH
                sp.step(trainer, banks, pool, ledger, epoch)
            (output/'result.json').write_bytes(canonical(dict(status='complete', learner_steps=args.steps, step=2*args.steps)))

        registry = NS(sha256_file=lambda _: rsp.pins()['models']['142b']['sha256'], trained_delay=lambda _: 0,
                      action_flags=lambda _: 0, writer_ablate=lambda _: 112)
        t = NS(main=main, arguments=None, NativeVector=Vector, native_selfplay=sp, registry=registry,
               bank_kits=NS(library=lambda _: None, read=read))
        with patch.object(e, 'inputs', return_value=args), patch.object(e, 'bank_views', return_value=live):
            e.train(t, self.job, dest)
        self.assertEqual(backend.load_frozen_bank.call_count, 2)
        self.assertNotIn('pufferlib._C', sys.modules)

    def test_overlapped_round_trip(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            self.exercise(dest)
            self.assertEqual((dest/'deals.bin').read_bytes(), b''.join(f.tobytes() for f, _ in self.frames))
            self.assertEqual(len((dest/'counts.jsonl').read_bytes().splitlines()), 3)
            witness = e.replay(self.job, dest)
            self.assertEqual(witness['updates'], 2)
            self.assertEqual(witness['loads'], [str(dest/'train'/rsp.INITIAL)]*2)
            self.assertEqual({k: sum(map(sum, v)) for k, v in witness['exposure'].items()},
                             {'boundary_witnessed': 2, 'reconstruction_only': 1})
        self.assertEqual(deals.ROLLOUTS, 10000)

    def test_reject_bad_worker(self):
        for fault in (0, 1, 2, 'swap', 'reload', 'reset', 'snapshot', 'missing', 'short'):
            with self.subTest(fault=fault), TemporaryDirectory() as tmp:
                dest = Path(tmp)
                with self.assertRaises(ValueError):
                    self.exercise(dest, fault)
                self.assertFalse((dest/'witness.json').exists())
                self.assertEqual(deals.ROLLOUTS, 10000)

    def test_replay_reject_corruption(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            self.exercise(dest)
            binary = (dest/'deals.bin').read_bytes()
            lines = (dest/'counts.jsonl').read_bytes().splitlines(keepends=True)
            last = json.loads(lines[-1])
            witness = rsp.read(dest/'witness.json')
            for name, data in [('deals.bin', binary[:-1]), ('deals.bin', binary+b'\0'),
                               ('deals.bin', binary[:-4]+b'\x01\0\0\0'),
                               ('counts.jsonl', b''.join(lines[:-1])), ('counts.jsonl', b''.join(lines)+b'\n'),
                               ('witness.json', canonical(dict(witness, loads=['x', 'x']))),
                               ('witness.json', canonical(dict(witness, exposure={})))] + [
                                   ('counts.jsonl', b''.join(lines[:-1])+canonical(dict(last, **diff))) for diff in
                                   [dict(matches=True), dict(matches=0), dict(learner_steps=0), dict(map_matches={}),
                                    dict(delays=[0, 1]), dict(flags=[1, 2]), dict(writers=[112, 0]), dict(ignored=7)]]:
                with self.subTest(name=name, size=len(data)):
                    path = dest/name
                    saved = path.read_bytes()
                    path.write_bytes(data)
                    with self.assertRaises(ValueError):
                        e.replay(self.job, dest)
                    path.write_bytes(saved)


if __name__ == '__main__':
    unittest.main()
