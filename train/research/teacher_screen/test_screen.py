"""CPU only: actual task ABI, invented results, mocked GPU checks. No games or inference."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run
import screen as s


def synthetic(pilot, kw):
    rows = []
    for task in s.schedule(kw)[0]:
        # Exactly half the maps are wins for Close Brawl, regardless of shuffle.
        # Magnet Pull ties S3. Both controls are behind Close Brawl.
        win = pilot == 'close-brawl' and task['map'] < 62
        loss = pilot == '142b'
        rows.append(dict(task, seed_base=kw['seed_base'], a=str(s.MODELS[pilot].resolve()),
                         b=str(s.MODELS['142b'].resolve()), outcome='a' if win else 'b' if loss else 'draw',
                         ticks=6960 if win else 6959 if loss else 10800,
                         draw_kind=None if win or loss else 'timeout'))
    return rows


def encode(rows):
    return b''.join(s.canonical(r) + b'\n' for r in rows)


class TestScreen(unittest.TestCase):
    def test_inputs_and_real_tasks(self):
        s.check_pins()
        batches = list(s.blocks())
        self.assertEqual(len(batches), 24)
        self.assertEqual(len(set(kw['seed_base'] for *_, kw in batches)), 8)
        self.assertEqual(len(s.POOL), 35)
        for offset in range(0, 24, 3):
            triple = batches[offset:offset+3]
            _, family, _, kw = triple[0]
            self.assertEqual([p for _, _, p, _ in triple], [family, 's3', '142b'])
            self.assertTrue(all(t[-1] == kw for t in triple))
            self.assertEqual(kw['n_slots'], 2*kw['pairs'])
            self.assertFalse(kw['swap_kits'] or kw['use_bf16'])
            rows, tasks = s.schedule(kw)
            self.assertEqual(sorted(r['map'] for r in rows[::2]), list(range(124)))
            for i, (r, task) in enumerate(zip(rows, tasks, strict=True)):
                pair, side = divmod(i, 2)
                x, y = s.KITS[family][offset//3 % 4], kw['b_kits'][pair]
                self.assertTrue(set(y) <= set(s.POOL))
                self.assertEqual(list(task.kits), y+x if side else x+y)
                self.assertEqual((task.map, task.seed, task.side_a), (rows[2*pair]['map'], kw['seed_base']+pair, side))
                self.assertEqual((list(task.delay), list(task.ablate), list(task.actflags)), ([0,0], [112,112], [0,0]))

    def test_complete_synthetic_panel(self):
        with TemporaryDirectory(dir=s.HERE) as d:
            out, records = Path(d), {}
            for name, _, pilot, kw in s.blocks():
                rows = synthetic(pilot, kw)
                data = encode(rows)
                games = out / f'{name}.jsonl'
                games.write_bytes(data)
                records[name] = s.receipt(data, rows)
            receipt = out/'receipt.json'
            receipt.write_bytes(s.canonical(dict(pins=s.digest(s.PINS), blocks=records)))
            report = s.score(out)
            self.assertEqual(sum(r['games'] for r in report['blocks'].values()), 5952)
            f = report['families']['close-brawl']
            self.assertTrue(f['clears_both'])
            self.assertFalse(report['families']['magnet-pull']['clears_both'])
            c = f['specialist_minus']['s3']
            self.assertEqual(c['delta'], .25)
            self.assertAlmostEqual(c['simultaneous_ci'][0], .25 - 2.4977054744*.25/(123**.5))
            self.assertEqual(c['late_as_draw_delta'], 0.)
            self.assertEqual(f['pilots']['s3']['timeouts'], 992)
            self.assertEqual(f['pilots']['142b']['late'], 0)
            games.write_bytes(b' ' + data)  # different bytes, still exactly the same valid JSON rows
            with self.assertRaisesRegex(ValueError, 'receipt'):
                s.score(out)
            games.write_bytes(data)
            records[name]['delay_b'] = 9
            receipt.write_bytes(s.canonical(dict(pins=s.digest(s.PINS), blocks=records)))
            with self.assertRaisesRegex(ValueError, 'receipt'):
                s.score(out)

    def test_invalid_data(self):
        _, _, pilot, kw = next(s.blocks())
        rows = synthetic(pilot, kw)
        for bad in (rows[:-1], rows + rows[:1], [rows[1]] + rows[1:], rows[::-1]):
            with self.assertRaises(ValueError):
                s.validate(encode(bad), pilot, kw)
        for change in (dict(a='other'), dict(seed=-1), dict(side=True), dict(kits=[1]*6),
                       dict(ticks=0), dict(ticks=10801), dict(outcome='x'),
                       dict(outcome='draw', draw_kind='timeout', ticks=100)):
            with self.assertRaises(ValueError):
                s.validate(encode([dict(rows[0], **change)] + rows[1:]), pilot, kw)

    def test_resource_guards(self):
        with TemporaryDirectory(dir=s.HERE) as d, patch.object(run, 'OUT', Path(d)), \
                patch.object(run.shutil, 'disk_usage') as disk, patch.object(run.subprocess, 'check_output') as smi:
            disk.return_value.free = 22*2**30
            smi.side_effect = ['8000', '', '7600', '8000', '12345678', 'N/A']
            run.resources()
            for reason in ('GPU memory', 'other GPU', 'invalid literal'):
                with self.assertRaisesRegex(ValueError, reason):
                    run.resources()
            disk.return_value.free = 0
            with self.assertRaisesRegex(ValueError, 'low disk'):
                run.resources()
            (Path(d)/'PAUSE').touch()
            with self.assertRaisesRegex(ValueError, 'paused'):
                run.resources()


if __name__ == '__main__':
    unittest.main()
