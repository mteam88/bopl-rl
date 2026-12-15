"""CPU-only KB14 assignment, intervention, scoring and synthetic dispatch."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import check_kb14 as audit
import check_kb14_score
import kb14 as study
from kb14 import runner, torch
import test_check_kb14_score
import test_kb14_metrics


class Timing(unittest.TestCase):
    def test_assignment(self):
        self.assertEqual(study.design(), list(audit.fixtures()))

    def test_trigger(self):
        rng = np.random.default_rng(248)
        for kit in study.opening.metrics.ORDERS:
            tape = np.zeros((35, 248, 24), np.int32)
            tape[:, :, 1] = rng.integers(2, size=(35, 248))
            tape[31, :, 6:9] = kit
            tape[31, :, 9:12] = 1
            tape[31, :, 22:] = 65535
            for j in range(200):
                t = rng.integers(32)
                col = rng.choice([1, 2, 6, 9+kit.index(16), 12, 17, 22])
                tape[t if col in (1, 12, 17) else 31, j, col] = rng.integers(16)
            index, bits = study.roots(tape, kit)
            np.testing.assert_array_equal(index, [audit.trigger(tape[:, j], kit) for j in range(248)])
            self.assertTrue((bits == 2 << kit.index(16)).all())
            self.assertTrue((study.roots(tape[:31], kit)[0] == -1).all())

    def test_sample(self):
        class Actor:
            init_state = None

            def act(self, obs, mask, state, **kwargs):
                return obs, state+1

        tape = np.zeros((32, 4, 24), np.int32)
        tape[31, :, 1] = [0, 1, 2, 1]
        tape[31, :, 6:9] = [28, 16, 14]
        tape[31, :, 10] = 1
        tape[31, :, 22] = 65535
        tape[30, 3, 1] = 2
        idx, bits = study.roots(tape, (28, 16, 14))
        mask = torch.ones(4, 277)
        packet = torch.from_numpy(tape[31, :, :3])
        def step():
            actor = runner.prior.Choose(Actor(), tape, idx, bits)
            actor.t = 31
            return actor.act(packet, mask, 3)
        changed, state = step()
        self.assertEqual(state, 4)
        self.assertEqual(changed[:, 1].tolist(), [4, 5, 2, 1])
        self.assertEqual(packet[:, 1].tolist(), [0, 1, 2, 1])
        for col in (261, 272):
            mask[1, col] = 0
            with self.assertRaisesRegex(ValueError, 'legality'):
                step()
            mask[1, col] = 1

    def test_scores(self):
        for source in (test_kb14_metrics, test_check_kb14_score):
            report = study.metrics.score(source.panel())
            audit.old.compare(report, check_kb14_score.reconstruct(source.panel()))

    def test_dispatch(self):
        class Stub:
            init_state = None

        def library(out):
            os.environ.update(study.k.r.environment(out), BOPL_GPU_EVAL_LIB=str(study.k.LIB))
            return True

        def invented(lib, kw, rival, actors=None, replay=None, steps=2700):
            kit = kw['a_kits'][0]
            slot = kit.index(16)
            ticks = np.full(248, 127, np.int32)
            result = np.zeros(248, np.int32)
            if replay is None:
                tape = np.full((steps, 248, 24), -1, np.int32)
                tape[:32] = 0
                tape[:32, :, 6:9] = kit
                tape[:32, :, 22:] = 65535
                tape[31, 1, 9+slot] = 1
                tape[31, 1, 1] = 1
                if isinstance(actors[0], runner.prior.Choose):
                    self.assertEqual(actors[0].indices.tolist(), [-1, 31]+[-1]*246)
                    tape[31, 1, 1] |= actors[0].bit[1]
                    tape[31, 1, 12+slot] = 1
            else:
                tape = replay
            if tape[31, 1, 1] != 1:
                result[1] = 1
            return dict(tape=tape, ticks=ticks, result=result, active=None)

        with TemporaryDirectory() as tmp, patch.dict(os.environ), redirect_stdout(io.StringIO()), \
                patch.object(study, 'OUT', Path(tmp)/'kb14'), patch.object(audit, 'ROOT', study.OUT), \
                patch.object(study.k, 'library', library), patch.object(runner.full, 'play', invented), \
                patch.object(study.k, 'actors', lambda paths:{k:dict(actor=Stub()) for k in paths}):
            pin = study.digest(study.spec())
            study.main(['check'])
            with self.assertRaises(ValueError):
                study.main(['launch', 'wrong'])
            self.assertFalse(study.OUT.exists())
            study.main(['launch', pin])
            seal = study.h.sha(study.OUT/'complete.json')
            for key in study.spec()['env']:
                os.environ.pop(key)
            with self.assertRaisesRegex(ValueError, 'reserved'):
                study.main(['launch', pin])
            study.main(['verify', pin, seal])
            result = audit.verify(pin, seal)
            self.assertEqual(result['all']['edits'], 12)
            self.assertEqual(result['all']['roll_gains'], 12)
            self.assertEqual(result['all']['better'], 12)
            with self.assertRaises(AssertionError):
                audit.verify(pin, '0'*64)


if __name__ == '__main__':
    unittest.main()
