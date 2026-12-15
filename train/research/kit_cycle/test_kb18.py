"""Synthetic KB18 intervention, scoring and dispatch without simulator access."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import check_kb18 as audit
import check_kb18_score
import kb18 as study
from kb18 import runner, torch
from test_check_kb18 import sample
from test_check_kb18_score import panel


class Beam(unittest.TestCase):
    def test_design(self):
        self.assertEqual(study.design(), list(audit.fixtures()))

    def test_trigger(self):
        rng = np.random.default_rng(650)
        for kit in study.metrics.ORDERS:
            roll, beam, platform = map(kit.index, (16, 28, 14))
            tapes = []
            for i in range(248):
                r = int(rng.integers(30, 61))
                t = int(rng.integers(r+1, 151))
                x = sample(kit, r, t, i % 2)['tape']
                j = int(rng.integers(r, t))
                if i % 9 == 0:
                    x[t, 1] |= 2 << roll
                elif i % 9 == 1:
                    x[j, 12+platform] = 2
                elif i % 9 == 2:
                    x[j, 6] = -1
                elif i % 9 == 3:
                    x[t, 12+beam] = 1
                elif i % 9 == 4:
                    x[t, 9+roll] = 1
                elif i % 9 == 5:
                    x[t:] = -1
                elif i % 9 == 6:
                    x[t, 22] = 1 << x[t, 1]
                tapes.append(x)
            idx, bits = study.roots(np.stack(tapes, axis=1), kit)
            self.assertTrue((bits == 2 << beam).all())
            self.assertTrue((idx >= 0).any())
            np.testing.assert_array_equal(idx, [audit.trigger(x, kit) for x in tapes])

    def test_packet(self):
        class Actor:
            init_state = None

            def act(self, obs, mask, state, **kwargs):
                return obs, state+1

        kit = (28, 16, 14)
        x = np.stack([sample(kit, t=149, jump=i)['tape'] for i in range(4)], axis=1)
        x[149, :, 0] = 43
        idx, bits = study.roots(x, kit)
        packet = torch.from_numpy(x[149, :, :3])
        mask = torch.ones(4, 277)

        def step():
            actor = runner.prior.Choose(Actor(), x, idx, bits)
            actor.t = 149
            return actor.act(packet, mask, 5)

        result, state = step()
        self.assertEqual(state, 6)
        self.assertEqual(result[:, 1].tolist(), [2, 3, 2, 3])
        self.assertEqual(result[:, 0].tolist(), [43]*4)
        self.assertEqual(packet[:, 1].tolist(), [0, 1, 2, 3])
        for col in (259, 272):
            mask[1, col] = 0
            with self.assertRaisesRegex(ValueError, 'legality'):
                step()
            mask[1, col] = 1

    def test_scores(self):
        audit.old.compare(study.metrics.score(panel()), check_kb18_score.reconstruct(panel()))

    def test_dispatch(self):
        class Stub:
            init_state = None

        def library(out):
            os.environ.update(study.k.r.environment(out), BOPL_GPU_EVAL_LIB=str(study.k.LIB))
            return True

        def invented(lib, kw, rival, actors=None, replay=None, steps=2700):
            kit = kw['a_kits'][0]
            beam = kit.index(28)
            tape = replay
            if tape is None:
                tape = np.full((steps, 248, 24), -1, np.int32)
                tape[:33] = 0
                tape[:33, :, 6:9] = kit
                tape[:33, :, 22:] = 65535
                tape[:33, 1] = sample(kit, t=32, jump=1)['tape'][:33]
                if isinstance(actors[0], runner.prior.Choose):
                    self.assertEqual(actors[0].indices.tolist(), [-1, 32]+[-1]*246)
                    tape[32, 1, 1] |= actors[0].bit[1]
                    self.assertEqual(tape[32, 1, 1], 1 | (2 << beam))
                    tape[32, 1, 12+beam] = 1
            return dict(tape=tape, ticks=np.full(248, 129, np.int32),
                        result=tape[32, :, 12+beam].copy(), active=None)

        with TemporaryDirectory() as tmp, patch.dict(os.environ), redirect_stdout(io.StringIO()), \
                patch.object(study, 'OUT', Path(tmp)/'kb18'), patch.object(audit, 'ROOT', study.OUT), \
                patch.object(study.k, 'library', library), patch.object(runner.full, 'play', invented), \
                patch.object(study.k, 'actors', lambda paths:{k:dict(actor=Stub()) for k in paths}), \
                patch.object(study.k, 'guard') as guard, patch.object(np, 'savez', np.savez_compressed):
            pin = study.digest(study.spec())
            study.main(['check'])
            with self.assertRaises(ValueError):
                study.main(['launch', 'wrong'])
            self.assertFalse(study.OUT.exists())
            study.main(['launch', pin])
            self.assertGreaterEqual(guard.call_count, 48)
            seal = study.h.sha(study.OUT/'complete.json')
            for key in study.spec()['env']:
                os.environ.pop(key)
            with self.assertRaisesRegex(ValueError, 'reserved'):
                study.main(['launch', pin])
            study.main(['verify', pin, seal])
            result = audit.verify(pin, seal)
            for key in ('edits', 'better', 'beam_early', 'beam600_early'):
                self.assertEqual(result['all'][key], 12)
            with self.assertRaises(AssertionError):
                audit.verify(pin, '0'*64)


if __name__ == '__main__':
    unittest.main()
