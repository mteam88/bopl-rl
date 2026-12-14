"""KB11 single-button intervention, synthetic full-panel dispatch and scoring."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import check_kb11 as audit
import check_kb11_score
import kb11 as study
from kb11 import q
from test_check_kb10 import batch
from test_check_kb11_score import panel


class TestRelease(unittest.TestCase):
    def test_trigger(self):
        rng = np.random.default_rng(639)
        self.assertEqual(study.design(), list(audit.fixtures()))
        self.assertEqual(q.BASE, 637000000)
        for kit in study.metrics.ORDERS:
            x = np.zeros((76, 248, 24), np.int32)
            x[:, :, 6:9] = kit
            x[:, :, 22:] = 65535
            for j in range(248):
                t = j % 75
                x[t, j, 9:12] = 1
                x[t, j, 1] = 15
                x[t, j, 12+kit.index(20)] = 1
                x[t+1, j, 1] = j % 16
                if j % 5 == 0:
                    x[t+1, j, 22] = rng.integers(1, 65536)
                if j % 7 == 0:
                    x[t+1, j, 2] = 1
                if j % 11 == 0:
                    x[t+1, j, 6] = -1
                if j % 13 == 0 and t:
                    x[t-1, j, 12] = 1
            idx, bits = study.roots(x, kit)
            for j, t in enumerate(idx):
                self.assertEqual(t, audit.trigger(x[:, j], kit))
                if t >= 0:
                    self.assertEqual(bits[j] | (j & 1), (j % 16) ^ (2 << kit.index(20)))

    def test_packet(self):
        class Fixed:
            init_state = None

            def act(self, obs, mask, state, **kwargs):
                return obs, state+1

        kit = [20, 2, 9]
        x = batch()['tape'][:3]
        x[:, 1:5, 6:9] = kit
        x[0, 1:5, 1] = 7
        x[0, 1:5, 9:12] = 1
        x[0, 1:5, 12] = 1
        x[1, 1:5, 1] = [6, 7, 14, 15]
        x[1, 1:5, 0] = 45
        idx, bits = study.roots(x, kit)
        mask = q.torch.ones((248, 277))
        def sample():
            actor = q.prior.Choose(Fixed(), x, idx, bits)
            for t in range(2):
                y, state = actor.act(q.torch.from_numpy(x[t, :, :3]), mask, t)
            return y, state
        y, state = sample()
        self.assertEqual(state, 2)
        self.assertEqual(y[1:5, 1].tolist(), [4, 5, 12, 13])
        self.assertEqual(y[1:5, 0].tolist(), [45]*4)
        self.assertEqual(x[1, 1:5, 1].tolist(), [6, 7, 14, 15])
        mask[4, 256+13] = 0
        with self.assertRaisesRegex(ValueError, 'legality'):
            sample()

    def test_metrics(self):
        report = study.metrics.score(panel())
        audit.old.compare(report, check_kb11_score.reconstruct(panel()))
        first = next(panel())
        for stream in ([first], [first, first], [dict(first, root=76)]):
            with self.assertRaises(ValueError):
                study.metrics.score(stream)

    def test_dispatch(self):
        def library(out):
            os.environ.update(q.k.r.environment(out), BOPL_GPU_EVAL_LIB=str(q.k.LIB))
            return True

        def invented(lib, kw, rival, actors=None, replay=None, steps=2700):
            data = batch()
            tape = data['tape']
            kit = kw['a_kits'][0]
            tape[:3, :, 6:9] = kit
            tape[0, 1, 9:12] = 1
            tape[0, 1, 12+kit.index(20)] = 1
            tape[1, 1, 1] = 15
            if replay is not None:
                data['tape'] = replay
                edited = replay[1, 1, 1] != 15
            else:
                edited = isinstance(actors[0], q.prior.Choose)
                if edited:
                    self.assertEqual(actors[0].indices[1], 1)
                    tape[1, 1, 1] = actors[0].bit[1] | 1
            if edited:
                data['tape'][1, 1, 12+kit.index(2)] = 1
                data['result'][1] = 0
            data['active'] = None
            return data

        class Stub:
            init_state = None
        with TemporaryDirectory() as tmp, patch.dict(os.environ), redirect_stdout(io.StringIO()), \
                patch.object(study, 'OUT', Path(tmp)/'experiment'), patch.object(audit, 'ROOT', study.OUT), \
                patch.object(q.k, 'library', library), patch.object(q.full, 'play', invented), \
                patch.object(q.k, 'actors', lambda paths: {k:dict(actor=Stub()) for k in paths}):
            pin = study.digest(study.spec())
            study.main(['check'])
            with self.assertRaises(ValueError):
                study.main(['launch', 'bad'])
            self.assertFalse(study.OUT.exists())
            study.main(['launch', pin])
            seal = study.h.sha(study.OUT/'complete.json')
            for key in study.spec()['env']:
                os.environ.pop(key)
            with self.assertRaises(FileExistsError):
                study.main(['launch', pin])
            study.main(['verify', pin, seal])
            result = audit.verify(pin, seal)
            self.assertEqual(result['all']['edits'], 12)
            self.assertEqual(result['all']['dash_gain'], 12)
            self.assertEqual(result['all']['worse'], 12)
            with self.assertRaises(AssertionError):
                audit.verify(pin, '0'*64)


if __name__ == '__main__':
    unittest.main()
