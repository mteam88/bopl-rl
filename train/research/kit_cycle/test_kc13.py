"""KC13 CPU checks. Only invented games in a temporary reservation."""
from contextlib import contextmanager, redirect_stdout
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import kc13 as study
from kc13 import q, audit


class Panel(unittest.TestCase):
    def test_fresh(self):
        v = audit.v
        old = {x['seed'] for *_, rows in v.fixtures() for x in rows}
        with study.bind():
            tasks = q.design()
            self.assertEqual(q.digest(tasks), study.SCHEDULE)
            seeds = set()
            for entry, fx in zip(tasks, v.fixtures(), strict=True):
                self.assertEqual(entry, v.task(*fx))
                seeds.update(x['seed'] for x in fx[-1])
            self.assertEqual(len(seeds), 3968)
            self.assertFalse(seeds & old)
            self.assertEqual(min(seeds), 638000000)
            self.assertEqual(max(seeds), 638067123)
        self.assertEqual(q.OUT, v.c.ROOT/'kc12')
        self.assertEqual(v.BASE, 636000000)

    def test_closed_modes(self):
        for args in (['controls', study.T], ['launch', 'wrong', 'pin'], ['check', 'bad']):
            with self.assertRaises(ValueError):
                study.main(args)
        with patch.object(study, 'OUT', q.HERE):
            with self.assertRaisesRegex(ValueError, 'reserved'):
                study.main(['launch', study.T, 'pin'])
        with patch.object(study, 'PREVIOUS', '0'*64):
            with self.assertRaisesRegex(ValueError, 'prior inputs changed'):
                with study.bind():
                    self.fail('accepted drift')

    def test_dispatch(self):
        @contextmanager
        def device(out):
            self.assertEqual(out, root)
            out.mkdir()
            yield

        def parity(h, a, b, seed):
            return dict(a=a, b=b, seed=seed, rows=31744, device='cuda', steps_per_seat=64,
                        max_abs=0., gate='strided-fp32-exact-v1')

        def play(a, b, pa_loaded, pb_loaded, games_out, **kw):
            self.assertEqual(games_out.parent, root)
            rows = q.h.schedule(kw)
            for row in rows:
                row.update(a=a, b=b, seed_base=kw['seed_base'], ticks=601, draw_kind=None,
                           outcome=('a', 'b')[row['side']],
                           behavior=dict(decisions=151, free_a=151, latched_a=0,
                                         free_b=150, latched_b=1))
            raw = b''.join(q.p.teacher.canonical(x)+b'\n' for x in rows)
            games_out.write_bytes(raw)
            return q.p.teacher.receipt(raw, rows)

        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ):
            root = Path(folder)/'kc13'
            with patch.object(study, 'OUT', root), patch.object(audit, 'ROOT', root), study.bind():
                plan = q.freeze(study.T, q.TRAIN)
                pin = q.digest(plan)
                self.assertEqual(plan['study'], 'KC13')
                self.assertEqual(plan['pilots'][0][-1], 638500000)
                self.assertEqual(plan['pilots'][-1][-1], 638512000)
                with self.assertRaises(AssertionError):
                    audit.validate_plan(plan, study.PREVIOUS, study.T)
                with patch.multiple(q.r, device=device, guard=lambda out: None), \
                        patch.object(q.s, 'load', lambda k,path,device: q.h.identify(path)), \
                        patch.object(q.gate, 'preflight', parity), \
                        patch.object(q.gpu, 'evaluate_matchup', play), redirect_stdout(io.StringIO()):
                    q.launch(plan)
                self.assertEqual(len(list(root.glob('*.jsonl'))), 1232)
                receipt = q.h.sha(root/'receipt.json')
                score = q.h.sha(root/'score.json')
                with self.assertRaises(AssertionError):
                    audit.v.verify(study.T, pin, '0'*64)
                report = audit.phases.report(study.T, pin, receipt, score)
                self.assertEqual(report['pin'], pin)
                self.assertEqual(report['phases_pp']['bow/last']['games'], 2976)
                self.assertEqual(report['interactions_pp']['bow']['targeted']['total'], [0., 0.])
                self.assertIsNone(q.h.read(root/'score.json')['nominee'])
                with self.assertRaises(AssertionError):
                    audit.phases.report(study.T, pin, receipt, '0'*64)


if __name__ == '__main__':
    unittest.main()
