"""Exercise KB10 sampling, scope, scoring and full dispatch on synthetic data."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import check_kb10 as audit
import check_kb10_score
import kb10 as q
from test_check_kb10 import batch
from test_check_kb10_score import panel


class TestPriority(unittest.TestCase):
    def test_design(self):
        self.assertEqual(q.design(), list(audit.fixtures()))
        self.assertEqual(q.digest(q.design()), q.SCHEDULE)
        self.assertEqual(q.opening.BASE, 635000000)

    def test_eligibility(self):
        rng = np.random.default_rng(29)
        for kit in q.metrics.ORDERS:
            x = np.zeros((76, 248, 24), np.int32)
            x[:, :, 6:9] = kit
            x[:, :, 9:12] = rng.integers(0, 2, (76, 248, 3))
            x[:, :, 1] = rng.integers(0, 16, (76, 248))
            x[:, :, 22] = rng.integers(0, 65536, (76, 248))
            x[rng.integers(0, 76, 248), np.arange(248), 12] = 1
            idx, bit = q.roots(x, kit)
            for j in range(248):
                t, other = audit.prior.trigger(x[:, j], kit)
                self.assertEqual(idx[j], t)
                if t >= 0:
                    self.assertEqual(bit[j], 2 << min(kit.index(2), kit.index(other)))

    def test_action(self):
        class Fixed:
            def init_state(self, n):
                return 0

            def act(self, obs, mask, state, **kw):
                return obs, state+1
        data = batch()
        tape = data['tape']
        kit = [9, 2, 20]
        tape[:3, :, 6:9] = kit
        tape[0, 1:3, 1] = 15
        tape[0, 1:3, 9:12] = 1
        tape[0, 2, 9] = 0
        index, bit = q.roots(tape, kit)
        self.assertEqual(index[:4].tolist(), [-1, 0, 0, -1])
        packet = q.torch.from_numpy(tape[0, :, :3])
        mask = q.torch.ones((248, 277))
        def step():
            actor = q.prior.Choose(Fixed(), tape, index, bit)
            return actor.act(packet, mask, 0)
        out, state = step()
        self.assertEqual(state, 1)
        self.assertEqual(out[:4, 1].tolist(), [2, 3, 5, 0])
        self.assertEqual(packet[:4, 1].tolist(), [2, 15, 15, 0])
        for code in (259, 272):
            mask[1, code] = 0
            with self.assertRaisesRegex(ValueError, 'legality'):
                step()
            mask[1, code] = 1

    def test_score(self):
        report = q.metrics.score(panel())
        audit.old.compare(report, check_kb10_score.reconstruct(panel()))
        first = next(panel())
        for stream in ([first], [first, first], [dict(first, root=75)]):
            with self.assertRaises(ValueError):
                q.metrics.score(stream)

    def test_dispatch(self):
        def library(out):
            os.environ.update(q.k.r.environment(out), BOPL_GPU_EVAL_LIB=str(q.k.LIB))
            return True

        def invented(lib, kw, rival, actors=None, replay=None, steps=2700):
            data = batch()
            tape = data['tape']
            tape[:3, :, 6:9] = kw['a_kits'][0]
            tape[0, 1, 9:12] = 1
            if replay is not None:
                data['tape'] = replay
                edited = replay[0, 1, 1] == 3
            else:
                edited = isinstance(actors[0], q.prior.Choose)
                if edited:
                    self.assertEqual(actors[0].indices[1], 0)
                    tape[0, 1, 1] = actors[0].bit[1] | 1
            if edited:
                data['result'][1] = 0
            data['active'] = None
            return data

        class Stub:
            init_state = None
        with TemporaryDirectory() as tmp, patch.dict(os.environ), redirect_stdout(io.StringIO()), \
                patch.object(q, 'OUT', Path(tmp)/'experiment'), patch.object(audit, 'ROOT', q.OUT), \
                patch.object(q.k, 'library', library), patch.object(q.full, 'play', invented), \
                patch.object(q.k, 'actors', lambda paths:{k:dict(actor=Stub()) for k in paths}):
            pin = q.digest(q.spec())
            q.main(['check'])
            with self.assertRaises(ValueError):
                q.main(['launch', 'bad'])
            self.assertFalse(q.OUT.exists())
            q.main(['launch', pin])
            seal = q.h.sha(q.OUT/'complete.json')
            for key in q.spec()['env']:
                os.environ.pop(key)
            with self.assertRaises(FileExistsError):
                q.main(['launch', pin])
            q.main(['verify', pin, seal])
            result = audit.verify(pin, seal)
            self.assertEqual(result['all']['edits'], 12)
            self.assertEqual(result['all']['worse'], 12)
            with self.assertRaises(AssertionError):
                audit.verify(pin, '0'*64)


if __name__ == '__main__':
    unittest.main()
