"""Synthetic full dispatch only, with a temporary reservation and no simulator."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import check_kb17 as audit
import kb17 as study


class SlotCoverage(unittest.TestCase):
    def test_schedule(self):
        tasks = study.design()
        self.assertEqual(tasks, list(audit.fixtures()))
        self.assertEqual(study.digest(tasks), study.SCHEDULE)
        self.assertEqual(len({tuple(sorted(a)) for a, _ in study.orders()}), 248)

    def test_dispatch(self):
        def library(out):
            os.environ.update(study.k.r.environment(out), BOPL_GPU_EVAL_LIB=str(study.k.LIB))
            return True

        def invented(lib, kw, rival, actors=None, replay=None, steps=2700, base=None):
            self.assertIsNone(base)
            if replay is None:
                self.assertEqual(actors[1], rival)
                self.assertIn(actors[0], study.metrics.PILOTS)
                tape = np.full((steps, 248, 24), -1, np.int32)
                tape[0] = 0
                tape[0, :, 6:9] = np.repeat(kw['a_kits'], 2, axis=0)
                tape[0, :, 22:] = 65535
                tape[0, :, 1] = int(actors[0] == 'mixed8')
            else:
                tape = replay
            return dict(tape=tape, ticks=np.full(248, 3, np.int32), result=tape[0, :, 1].copy())

        with TemporaryDirectory() as tmp, patch.dict(os.environ), redirect_stdout(io.StringIO()), \
                patch.object(study, 'OUT', Path(tmp)/'kb17'), patch.object(audit, 'ROOT', study.OUT), \
                patch.object(study.k, 'library', library), patch.object(study.runner, 'collect', invented), \
                patch.object(study.k, 'actors', lambda paths:{k:dict(actor=k) for k in paths}), \
                patch.object(study.k, 'guard') as guard, patch.object(np, 'savez', np.savez_compressed):
            pin = study.digest(study.spec())
            study.main(['check'])
            with self.assertRaises(ValueError):
                study.main(['launch', 'wrong'])
            self.assertFalse(study.OUT.exists())
            study.main(['launch', pin])
            self.assertGreaterEqual(guard.call_count, 64)
            seal = study.h.sha(study.OUT/'complete.json')
            for key in study.spec()['env']:
                os.environ.pop(key)
            with self.assertRaisesRegex(ValueError, 'reserved'):
                study.main(['launch', pin])
            study.main(['verify', pin, seal])
            result = audit.verify(pin, seal)
            self.assertEqual(result['games'], 7936)
            self.assertEqual(result['all']['effects_pp']['mean']['missing'], [50, 0])
            with self.assertRaises(AssertionError):
                audit.verify(pin, '0'*64)


if __name__ == '__main__':
    unittest.main()
