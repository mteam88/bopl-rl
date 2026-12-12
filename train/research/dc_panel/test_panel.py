"""Synthetic rows only. No real games, models or trial directories."""

from math import sqrt
from pathlib import Path
from statistics import stdev
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dc_panel import fixture as m, score as s
from response.run import canonical


def row(label, i):
    # World: a map within a panel/block. Test on deliberately different seat outcomes.
    b = label['block'] + (8 if label['panel'] == 'target' else 0)
    return dict(
        label,
        map=i // 2,
        seat=i % 2,
        fixture=f'{124 * b + i // 2:064x}',
        score=0.5,
        ticks=1050,
        timeout=False,
        sudden_death=False,
    )


def end(r, points=0.5, ticks=1050):
    r.update(score=points, ticks=ticks, timeout=ticks == 10800, sudden_death=ticks >= 6960)


def advantages(rows):
    # Paired, fixed differences on every map. B baseline 0.5; broad G-B +1/8,
    # R-G +1/8. Target G-B zero, R-G +1/4. G defense gain vs R +1/8,
    # vs B +1/16. This makes reversal of the defender sign detectable.
    for r in rows:
        a, b, k = r['pilot'], r['rival'], r['block'] % 4
        if r['panel'] == 'broad':
            if (a in s.G and k == 0) or (a in s.R and k < 2):
                end(r, 1)
        elif a in s.R and k < (2 if b == 'base' else 1):
            end(r, 1)
        elif a == 'base' and b in s.G and k == 0 and r['seat'] == 1:
            end(r, 0)


class Design(unittest.TestCase):
    def test_schedule(self):
        spec = m.fingerprint()
        self.assertEqual(
            spec['schedule_sha256'], '2a47e624c5b6b3f6d83e8e891473b507db0095447a52ab9d5dc1b458a46e5d9d'
        )
        self.assertEqual(
            spec['batch_sha256'], '91ad53b568f5501b82602891b9c1cab8ca60c6523aeb4fb98637732e1d3e7cc3'
        )
        self.assertEqual(spec['panels'], dict(broad=19840, target=10912))
        self.assertEqual(spec['collision_check']['streams'], 2413)
        self.assertEqual(spec['overlap']['broad/random']['g_defender_unordered'], 43)
        self.assertEqual(spec['overlap']['broad/authored']['g_defender_unordered'], 46)
        self.assertEqual(len(spec['pilots']), 7)
        self.assertEqual({a for a, _, _ in m.pilots()}, set(m.PATHS))
        self.assertEqual({b for _, b, _ in m.pilots()}, set(m.PATHS))
        for bad in (
            [m.BASE] * 2,
            [m.BASE, m.BASE + 2**31],
            [497000000],
            [483000123],
            [472143000],
            [193015000],
            [510000000, 510000000 * 13 + 1],
        ):
            with self.assertRaisesRegex(ValueError, 'collision'):
                m.check_streams(bad)

    def test_native(self):
        excluded = {tuple(sorted(row[3:])) for seed in s.SEEDS for row in m.rsp.lineups('close-brawl', seed)}
        authored = {tuple(sorted(k)) for k in m.f.lineups(m.p.MIX)}
        for label, kw in m.scenarios():
            b = label['block']
            self.assertEqual(kw['n_slots'], 248)
            self.assertEqual((kw['temp_a'], kw['temp_b']), ([1.0] * 3, [1.0] * 3))
            self.assertFalse(kw['use_bf16'])
            if label['panel'] == 'target':
                self.assertEqual(kw['a_kits'], [m.rsp.pins()['kits']['close-brawl'][b]] * 124)
                defenders = {tuple(sorted(k)) for k in kw['b_kits']}
                self.assertEqual(len(defenders), 124)
                self.assertTrue(defenders.isdisjoint(excluded))
            elif b >= 4:
                for a, r in zip(kw['a_kits'], kw['b_kits']):
                    x, y = tuple(sorted(a)), tuple(sorted(r))
                    self.assertTrue(x in authored and y in authored and x != y)
            tasks, native = m.f.schedule(kw)
            self.assertCountEqual([r['map'] for r in tasks[::2]], range(124))
            for i, (r, t) in enumerate(zip(tasks, native, strict=True)):
                pair, side = divmod(i, 2)
                a, b = kw['a_kits'][pair], kw['b_kits'][pair]
                self.assertEqual(t.side_a, side)
                self.assertEqual(t.seed, kw['seed_base'] + pair)
                self.assertEqual(t.map, tasks[i - side]['map'])
                self.assertEqual(t.max_ticks, 10800)
                self.assertEqual(list(t.kits), b + a if side else a + b)
                self.assertEqual(r['a_kit'], a)
                self.assertEqual(list(t.delay), [0, 0])
                self.assertEqual(list(t.ablate), [112, 112])
                self.assertEqual(list(t.actflags), [0, 0])

    def test_reconstruct(self):
        models = {key: dict(path=str(path.relative_to(m.f.ROOT))) for key, path in m.PATHS.items()}
        plan = dict(pin='synthetic', models=models)
        with TemporaryDirectory() as temp:
            out = Path(temp)
            (out / 'plan.json').write_bytes(canonical(plan))
            records = {}
            for name, label, a, b, kw in m.batches():
                batch = [
                    dict(
                        task,
                        a=str(m.PATHS[a].resolve()),
                        b=str(m.PATHS[b].resolve()),
                        seed_base=kw['seed_base'],
                        ticks=1030,
                        outcome='draw',
                        draw_kind='both-dead',
                    )
                    for task in m.f.schedule(kw)[0]
                ]
                path = out / f'{name}.jsonl'
                data = b''.join(map(canonical, batch))
                path.write_bytes(data)
                records[name] = m.p.teacher.receipt(data, batch)
            proof = dict(allocation=m.audit.checksum(plan), blocks=records)
            receipt = out / 'receipt.json'
            receipt.write_bytes(canonical(proof))
            report = m.reconstruct(out, plan)
            self.assertEqual(report['games'], 30752)
            self.assertEqual(report['matchups']['target']['base/base']['draws'], 992)
            self.assertTrue(report['decisions']['deprioritize_concentration'])
            self.assertFalse(report['decisions']['replicate_g'])
            first = next(iter(records))
            path = out / f'{first}.jsonl'
            source = path.read_bytes()
            path.write_bytes(source.replace(b'"ticks":1030', b'"ticks":1031', 1))
            with self.assertRaisesRegex(ValueError, 'block receipt drift'):
                m.reconstruct(out, plan)
            path.write_bytes(source.replace(b'"map":', b'"map":124,"oldmap":', 2))
            with self.assertRaisesRegex(ValueError, 'task or actor drift'):
                m.reconstruct(out, plan)
            path.write_bytes(source)
            records.pop(first)
            receipt.write_bytes(canonical(proof))
            with self.assertRaisesRegex(ValueError, 'receipt'):
                m.reconstruct(out, plan)


class Scoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [row(label, i) for _, label, *_ in m.batches() for i in range(248)]
        advantages(cls.rows)

    def test_rejects(self):
        for patch in (
            dict(seat=True),
            dict(map=124),
            dict(pilot='B'),
            dict(block=-1),
            dict(rival='g13137'),
            dict(fixture='f' * 64),
            dict(score=True),
            dict(score=0.75),
            dict(ticks=6960),
            dict(ticks=0),
            dict(ticks=10800, sudden_death=True, timeout=True, score=1),
            dict(unknown=123),
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                s.score([dict(self.rows[0], **patch), *self.rows[1:]])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            s.score([self.rows[1], *self.rows[1:]])
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            s.score(self.rows[:-1])
        with self.assertRaisesRegex(ValueError, 'fixture reused'):
            s.score(dict(r, fixture='f' * 64) if r['map'] == 0 else r for r in self.rows)

    def test_signed_re_attack(self):
        report = s.score(reversed(self.rows))
        self.assertEqual(report['worlds'], 1488)
        self.assertEqual(
            report['decisions'],
            dict(
                replicate_g=True,
                replicate_concentration=True,
                target_stress=True,
                deprioritize_concentration=False,
            ),
        )
        self.assertEqual(sum(row['games'] for x in report['matchups'].values() for row in x.values()), 30752)
        for p, expect in [('broad', [0.125, 0.125, 0.25]), ('target', [0, 0.25, 0.25])]:
            effects = report['contrasts'][p]
            for name, val in zip(('g_minus_b', 'r_minus_g', 'r_minus_b'), expect):
                self.assertEqual(effects[name]['map_deltas'], [val] * 124)
                if name == 'r_minus_b':
                    self.assertNotIn('simultaneous_ci', effects[name])
                else:
                    self.assertEqual(effects[name]['simultaneous_ci'], [val, val])
        x = report['reattack']
        self.assertEqual(x['gain_vs_b'], 0.0625)
        self.assertEqual(x['gain_vs_r'], 0.125)
        self.assertEqual(x['interaction'], 0.0625)
        self.assertEqual(x['r_attack_lift_vs_g'], 0.1875)
        self.assertEqual(x['by_attack_seat']['1']['interaction'], 0.0)
        self.assertTrue(x['r_lift_3pp_vs_each_g'])

    def test_map_weights_and_guards(self):
        rows = [r.copy() for r in self.rows]
        for r in rows:
            if r['panel'] == 'broad' and r['pilot'] == s.G[0]:
                end(r)
            if r['panel'] == 'broad' and r['map'] == 0 and r['pilot'] == s.G[1]:
                end(r, 0)
            if r['panel'] == 'broad' and r['pilot'] in s.R and r['block'] == 7:
                end(r, 0.5, 10800)
        report = s.score(rows)
        x = report['contrasts']['broad']
        ds = [-0.25] + [0.0625] * 123
        g = x['g_minus_b']
        self.assertEqual(g['map_deltas'], ds)
        self.assertEqual(g['by_seed']['12881']['score'], 0.0)
        self.assertFalse(g['checks']['positive_seeds'])
        self.assertAlmostEqual(g['simultaneous_ci'][0], sum(ds) / 124 - 2.498 * stdev(ds) / sqrt(124))
        self.assertFalse(x['r_minus_g']['checks']['timeout_cap'])
        self.assertFalse(x['r_minus_g']['checks']['late_cap'])
        self.assertFalse(report['decisions']['replicate_g'])
        self.assertFalse(report['decisions']['replicate_concentration'])
        self.assertTrue(report['decisions']['target_stress'])

    def test_late_recode_and_rival(self):
        rows = [r.copy() for r in self.rows]
        for r in rows:
            if r['pilot'] in s.R and r['panel'] == 'target' and r['score'] == 1:
                end(r, 1, 6960)
            if r['rival'] == 's2' and r['pilot'] in s.G:
                end(r)
        report = s.score(rows)
        x = report['contrasts']
        self.assertFalse(x['broad']['g_minus_b']['checks']['positive_rivals'])
        self.assertTrue(x['broad']['g_minus_b']['checks']['positive_strata'])
        self.assertEqual(x['target']['r_minus_g']['late_as_draw'], 0.0)
        self.assertFalse(report['decisions']['target_stress'])


if __name__ == '__main__':
    unittest.main()
