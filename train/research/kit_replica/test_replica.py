"""CPU-only synthetic tests: no game, GPU, gate result or trial artifact reads."""
import fcntl
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from kit_replica import run as r, audit as independent

k, t, a = r.original, r.trial, independent.a
BUSY = ValueError('other GPU compute job or unknown utilization: 211, /example/job, 500')


class Replica(unittest.TestCase):
    def test_schedule_and_independent_reconstruction(self):
        inputs, _, _ = r.freeze()
        self.assertEqual(inputs['protocol'], 'KX02')
        self.assertEqual(inputs['original_pin'], independent.KX01)
        self.assertEqual(inputs['games'], 17856)
        self.assertEqual(inputs['audit']['max_shared_ids'][0], 268)
        old = {kw['seed_base'] for *_, kw in k.p.scenarios()}
        old.update(kw['seed_base'] for *_, kw in k.tx.blocks())
        old.update(kw['seed_base'] for *_, kw in k.fixtures())
        new = {kw['seed_base'] for *_, kw in t.fixtures()}
        self.assertEqual(new, {497000000 + 1000*i for i in range(4)})
        for seed_set in (lambda bases: {n+i for n in bases for i in range(124)},
                         lambda bases: {s % 2**32 for n in bases for s in (13*n+1, 17*n+2)},
                         lambda bases: {n ^ 0x5A5A5A5A for n in bases}):
            self.assertTrue(seed_set(old).isdisjoint(seed_set(new)))
        paths = {**k.RIVALS, **{p:k.p.endpoint(p, 0) for p in k.PILOTS}}
        grid = list(independent.grid02(a.fixtures('KX01', k.training_defenders())))
        self.assertEqual(inputs['schedule_sha256'], a.fingerprint('KX01', grid, paths))
        self.assertEqual(len(list(t.blocks())), 72)
        for old, new in zip(k.fixtures(), t.fixtures(), strict=True):
            self.assertEqual(old[:2], new[:2])
            self.assertEqual(old[2], dict(new[2], seed_base=old[2]['seed_base']))
            self.assertEqual((new[2]['delay_a'], new[2]['delay_b']), (0, 0))

    def mock_runner(self):
        self.root = Path(self.enterContext(TemporaryDirectory(dir=HERE)))
        self.enterContext(patch.object(t, 'OUT', self.root/'kit_transfer02'))
        self.enterContext(patch.object(t.p, 'A', self.root))
        self.enterContext(patch.object(t.d, 'OUT', self.root/'gate'))
        self.enterContext(patch.object(t.rsp, 'guard'))
        self.enterContext(patch.object(t.signal, 'alarm'))
        self.enterContext(patch.dict(os.environ, {'BOPL_BAD_ENV':'bad'}))
        self.torch = self.enterContext(patch.object(t.p.gpu, 'torch'))
        self.torch.cuda.device_count.return_value = 1
        self.torch.backends.cuda.matmul.allow_tf32 = False
        self.proof = {'pilots':{}, 'gate_sha256':a.GATE}
        self.snapshot = self.enterContext(patch.object(r, 'snapshot', return_value=self.proof))
        self.preflight = self.enterContext(patch.object(t.rsp, 'preflight', side_effect=lambda **kw:t.rsp.guard()))

        def load(path, device, use_bf16):
            actor = SimpleNamespace(hidden=512, aim_ar=1, use_bf16=use_bf16)
            return dict(path=str(Path(path).resolve()), ablate=112, actflags=0, actor=actor)

        def mock(left, right, games_out, pa_loaded, pb_loaded, **kw):
            self.assertNotIn('BOPL_BAD_ENV', os.environ)
            self.assertEqual((kw['delay_a'], kw['delay_b']), (0, 0))
            win = ('random' in games_out.name) != ('base' in games_out.name)
            rows = [dict(row, a=str(Path(left).resolve()), b=str(Path(right).resolve()),
                         seed_base=kw['seed_base'], ticks=10, outcome='a' if win else 'b', draw_kind=None)
                    for row in t.p.schedule(kw)[0]]
            data = b''.join(map(t.canonical, rows))
            games_out.write_bytes(data)
            return t.p.teacher.receipt(data, rows)

        self.enterContext(patch.object(t.p.gpu, 'parse_participant', side_effect=load))
        self.match = self.enterContext(patch.object(t.p.gpu, 'evaluate_matchup', side_effect=mock))

    def test_fail_closed(self):
        self.mock_runner()
        with (self.root/'research-gpu.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                r.release('pin')
        self.snapshot.side_effect = [self.proof, {}]
        with self.assertRaisesRegex(ValueError, 'D01 provenance drift'):
            r.release('pin')
        self.snapshot.side_effect = None
        self.preflight.side_effect = BUSY
        with patch.object(r.idle.time, 'sleep') as sleep, self.assertRaisesRegex(ValueError, 'other GPU'):
            r.release('pin')
        sleep.assert_not_called()
        self.assertFalse(t.OUT.exists())
        self.torch.cuda.device_count.assert_not_called()
        self.match.assert_not_called()
        t.OUT.mkdir()
        with self.assertRaisesRegex(ValueError, 'nonfresh'):
            r.release('pin')
        with self.assertRaisesRegex(ValueError, 'no completed'):
            r.verify('pin')
        with self.assertRaises(FileNotFoundError):
            independent.audit('pin', self.root)

    def test_pause_while_yielding(self):
        self.mock_runner()
        def busy(*, allow_self=False):
            t.rsp.guard()
            if allow_self:
                raise BUSY
        self.preflight.side_effect = busy
        for folder in (t.d.OUT, self.root/'horizon01/panel', t.OUT):
            folder.mkdir(parents=True)
            (folder/'PAUSE').touch()
            with self.assertRaisesRegex(ValueError, 'paused:'):
                r.release('pin')
            (folder/'PAUSE').unlink()
            folder.rmdir()
        with patch.object(r.idle.time, 'sleep', side_effect=lambda _: (t.OUT/'PAUSE').touch()), \
                self.assertRaisesRegex(ValueError, 'paused:'):
            r.release('pin')
        self.match.assert_not_called()
        self.assertFalse((t.OUT/'receipt.json').exists())
        (t.OUT/'PAUSE').unlink()
        with self.assertRaisesRegex(ValueError, 'nonfresh'):
            r.release('pin')

    def test_synthetic_closure_and_tampering(self):
        inputs, _, _ = r.freeze()
        pin = t.d.checksum(inputs)
        paths = {**k.RIVALS, **{p:k.p.endpoint(p, 0) for p in k.PILOTS}}
        real_root = t.p.A
        self.mock_runner()
        r.release(pin)
        self.assertEqual((self.snapshot.call_count, self.preflight.call_count, self.match.call_count), (3, 73, 72))
        summary = json.loads((t.OUT/'summary.json').read_bytes())
        self.assertEqual(summary['protocol'], 'KX02')
        self.assertTrue(summary['transfer'])
        self.assertEqual(summary['descriptive']['disjoint_random']['worlds'], 268)
        sha = r.verify(pin)
        ids = (paths, k.training_defenders(), t.d.ENV, inputs['rivals'], self.proof)
        frozen = a.frozen
        # Only the manifest strings use the production root; ALL rows come from temp files.
        def manifest(protocol, folder, *args):
            return frozen(protocol, real_root/folder.name, *args)
        with patch.object(a, 'identities', return_value=ids), patch.object(a, 'frozen', side_effect=manifest):
            self.assertEqual(independent.audit(pin, self.root)['summary_sha256'], sha)
            path = next(t.OUT.glob('*.jsonl'))
            path.write_bytes(path.read_bytes().replace(b'"ticks":10', b'"ticks":11', 1))
            with self.assertRaisesRegex(ValueError, 'receipt'):
                independent.audit(pin, self.root)
            with self.assertRaisesRegex(ValueError, 'receipt'):
                r.verify(pin)


if __name__ == '__main__':
    unittest.main()
