"""CPU only: schedule inspection, synthetic ledgers. No checkpoints or matches."""
from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scratch_bridge import fixture as b, score as s


class Schedule(unittest.TestCase):
    def test_grid(self):
        worlds, streams, deals = set(), set(), {}
        for scene, kw in b.scenarios():
            base = kw['seed_base']
            streams.update((13*base+1, 17*base+2))
            self.assertEqual((kw['pairs'], kw['n_slots'], kw['use_bf16']), (124, 248, False))
            self.assertEqual(kw['temp_a'], kw['temp_b'])
            self.assertEqual(kw['temp_a'], [1.]*3)
            counts = Counter()
            rows, tasks = b.f.schedule(kw, flags=5)
            plain_rows, plain_tasks = b.f.schedule(kw)
            self.assertEqual(rows, plain_rows)
            self.assertEqual(Counter(r['map'] for r in rows), dict.fromkeys(s.MAPS, 2))
            for i, (r, t, plain) in enumerate(zip(rows, tasks, plain_tasks, strict=True)):
                pair, side = divmod(i, 2)
                self.assertEqual((r['pair'], r['seed'], r['side']), (pair, base+pair, side))
                self.assertEqual((t.seed, t.side_a, t.map, list(t.kits)), (base+pair, side, r['map'], r['kits']))
                self.assertEqual((t.max_ticks, list(t.delay), list(t.ablate)), (10800, [0, 0], [112, 112]))
                self.assertEqual((t.actflags[side], t.actflags[1-side], list(plain.actflags)), (5, 0, [0, 0]))
                x, y = kw['a_kits'][pair], kw['b_kits'][pair]
                self.assertEqual((r['a_kit'], r['kits']), (x, y+x if side else x+y))
                self.assertTrue(set(r['kits']) <= set(b.p.teacher.POOL))
                if side:
                    continue
                worlds.add(r['seed'])
                key = scene['seed'], scene['cell'], r['map']
                if scene['block'] == 0:
                    deals[key] = x, y
                else:
                    self.assertEqual(deals[key], (y, x))
                if scene['cell'] == 'same':
                    self.assertNotEqual(x, y)
                    self.assertEqual(sorted(x), sorted(y))
                    counts[tuple(sorted(x))] += 1
            if counts:
                self.assertEqual((len(counts), set(counts.values())), (21, {5, 6}))
        self.assertEqual((len(worlds), len(streams), len(deals)), (992, 16, 496))
        self.assertEqual(b.fingerprint(), dict(games=15872,
            batch_sha256='e2917db57c2877ad7f1706e5e4e2ba76972784617af9b18e556d4a6e5c754045',
            schedule_sha256='6640f1180dd5015528921430a10c63c0b04c41ccfa2feff1ab1880607d88f554'))

    def test_direct_telemetry(self):
        label = dict(arm='directlong')
        r = dict(map=0, seed=1, side=1, kits=[2]*6, ticks=300, outcome='a', draw_kind=None)
        clean = dict(chords_a=0, hold_gt0_a=0, latched_a=0)
        for k in clean:
            dirty = dict(r, behavior={**clean, k: 1})
            with self.assertRaisesRegex(ValueError, 'control leak'):
                b.compact(label, dirty)
            self.assertEqual(b.compact(dict(arm='legacy'), dirty)['score'], 1)


class Synthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = []
        a, foe = Path('/synthetic/A'), Path('/synthetic/B')
        for _, label, _, _, kw in b.batches():
            raw = b.f.schedule(kw, b.FLAGS[label['arm']])[0]
            for row in raw:
                # Mid: all losses. Final: half early wins, half timeout draws; clustered by map.
                mid = label['rung'] == s.RUNGS[0]
                timeout = not mid and row['map'] % 2 == 1
                row.update(a=str(a), b=str(foe), seed_base=kw['seed_base'], ticks=10800 if timeout else 100,
                           outcome='draw' if timeout else 'b' if mid else 'a', draw_kind='timeout' if timeout else None,
                           behavior=dict(latched_a=0, hold_gt0_a=0, chords_a=0))
            raw[0]['ticks'] = 6960 if mid else raw[0]['ticks']
            data = b''.join(map(b.canonical, raw))
            cls.rows.extend(b.compact(label, r) for r in b.validated(data, a, foe, kw))
        cls.raw, cls.kw = data, kw

    def test_paired(self):
        report = s.score(reversed(self.rows))
        self.assertEqual(set(report['arms']), set(s.ARMS))
        for arm in report['arms'].values():
            self.assertEqual((arm['mid']['games'], arm['final']['timeouts']), (1984, 992))
            self.assertEqual((arm['mid']['gap'], arm['final']['gap'], arm['growth']), (-.5, .25, .75))
            self.assertAlmostEqual(arm['late_as_draw_growth'], .75 - 4/1984)
            self.assertEqual(arm['by_seed']['12632']['by_cell']['same']['mid']['games'], 496)
            self.assertEqual(arm['by_seat']['1']['mid']['late'], 0)
            half = s.Z*.25/123**.5
            self.assertAlmostEqual(arm['intervals']['growth']['simultaneous_ci'][0], .75-half)

    def test_end_to_end_receipt(self):
        from scratch_bridge import run
        models = {str(b.BASE): list(b.BASE_ID)}
        models.update({str(path): [str(i), 'mock'] for i, (path, _, _) in enumerate(run.candidates())})
        parity = {str(p): dict(a=models[str(p)], b=models[str(b.BASE)], seed=seed, rows=992,
                               max_abs=0., device='cuda') for p, _, seed in run.candidates()}
        plan = dict(proof=dict(models=models), parity=parity, pin='test')
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/'plan.json').write_bytes(b.canonical(plan))
            blocks = {}
            for name, label, a, foe, kw in b.batches():
                batch = b.f.schedule(kw, b.FLAGS[label['arm']])[0]
                for row in batch:
                    row.update(a=str(a), b=str(foe), seed_base=kw['seed_base'], ticks=100,
                               outcome='a' if row['side'] == 0 else 'b', draw_kind=None,
                               behavior=dict(latched_a=0, hold_gt0_a=0, chords_a=0))
                data = b''.join(map(b.canonical, batch))
                path = folder/f'{name}.jsonl'
                path.write_bytes(data)
                result = run.t.receipt(data, batch)
                blocks[name] = run.gate.check_batch(name, a, foe, kw, result, path)
            receipt = dict(allocation=run.gate.checksum(plan), blocks=blocks)
            (folder/'receipt.json').write_bytes(b.canonical(receipt))
            report = run.reconstruct(folder, plan)
            self.assertEqual(report['games'], 15872)
            for arm in report['arms'].values():
                self.assertEqual(arm['final']['score'], .5)
                self.assertEqual(arm['by_seat']['0']['mid']['score'], 1.)
            path.write_bytes(data.replace(b'"ticks":100', b'"ticks":101', 1))
            with self.assertRaisesRegex(ValueError, 'receipt drift'):
                run.reconstruct(folder, plan)
            next(iter(parity.values()))['rows'] -= 1
            with self.assertRaisesRegex(ValueError, 'preflight identity'):
                run.reconstruct(folder, plan)

    def test_tampering(self):
        with self.assertRaisesRegex(ValueError, 'task or actor'):
            b.validated(self.raw, Path('/synthetic/B'), Path('/synthetic/A'), self.kw)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            s.score(self.rows[:-1])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            s.score([self.rows[0], *self.rows])
        for change in (dict(seed=192000000), dict(fixture='0'*64), dict(sudden_death=False),
                       dict(ticks=10800, timeout=True), dict(rung=655360000), dict(score=True)):
            with self.assertRaises(ValueError):
                s.score([dict(self.rows[0], **change), *self.rows[1:]])


if __name__ == '__main__':
    unittest.main()
