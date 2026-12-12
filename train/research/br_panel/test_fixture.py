"""Synthetic layout and replay tests. No native game, real outcomes, checkpoints or study folders."""
from collections import Counter
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from br_panel import fixture as f, score

canonical, checksum = f.canonical, f.dc.audit.checksum
SHA = '0b6a4483728b2c854cf9f2c2d3470d85625563f6a4f9f90a73a127209cd220e0'


def fake(j):
    """Made-up results covering each legal outcome shape; not from any game."""
    return [dict(ticks=800, outcome='a', draw_kind=None), dict(ticks=7000, outcome='b', draw_kind=None),
            dict(ticks=300, outcome='draw', draw_kind='both-dead'),
            dict(ticks=10800, outcome='draw', draw_kind='timeout')][j % 4]


def games(a, b, kw):
    for j, task in enumerate(f.schedule(a, b, kw)[0]):
        result = fake(j)
        n = (result['ticks']+3)//4
        log = dict(decisions=n, free_a=n, latched_a=0, free_b=n-1, latched_b=1)
        yield dict(task, a=str(f.PATHS[a].resolve()), b=str(f.PATHS[b].resolve()),
                   seed_base=kw['seed_base'], behavior=log, **result)


class TestLayout(unittest.TestCase):
    def test_clock(self):
        log = dict(decisions=2, free_a=1, latched_a=1, free_b=2, latched_b=0)
        for ticks in range(5, 9):
            f.check_clock(dict(ticks=ticks, behavior=log))
        for bad in (None, {}, log | {'decisions':1}, log | {'free_a':True}, log | {'free_b':1},
                    log | {'free_a':3, 'latched_a':-1}, log | {'latched_b':0.}):
            with self.assertRaisesRegex(ValueError, 'clock drift'):
                f.check_clock(dict(ticks=5, behavior=bad))

    def test_allocation(self):
        todo = list(f.batches())
        self.assertEqual((len(todo), len({x[0] for x in todo}), 248*len(todo)), (384, 384, 95_232))
        self.assertEqual(list(f.PATHS), ['base', 'k2', 'r2', '70b', 's2', *f.G])
        self.assertEqual(len(set(f.PATHS.values())), 11)
        old = set(f.dc.PATHS.values()) | set(f.screen.PATHS.values())
        for seed, key in zip(f.SEEDS, f.G, strict=True):
            self.assertEqual(f.PATHS[key], f.rsp.A/'br01'/f'broad_{seed}'/'train'/f.rsp.FINAL)
            self.assertNotIn(f.PATHS[key], old)
        scenes = {(s, i): kw for s in f.SEEDS for i, kw in f.design.scenes(s)}
        self.assertEqual(len({kw['seed_base'] for kw in scenes.values()}), 72)
        seen = Counter()
        for n, (name, label, a, b, kw) in enumerate(todo):
            seed, i = label['seed'], label['block']
            self.assertEqual(list(label.items()), [('seed', seed), ('block', i), ('pilot', a), ('rival', b)])
            self.assertEqual(name, f'{seed}_{i}_{a}_{b}')
            self.assertIn(a, ('base', f'g{seed}'))
            self.assertEqual(kw, scenes[seed, i])
            seen[seed, i, b] += 1
            if n % 2:  # paired legs are adjacent and share one settings object
                self.assertEqual((todo[n-1][2], a, todo[n-1][3]), ('base', f'g{seed}', b))
                self.assertIs(todo[n-1][4], kw)
        want = {(s, i, b) for s in f.SEEDS for i in range(12)
                for b in (('k2', 'r2', '70b', 's2') if i in (0, 1, 6, 7) else ('k2', 'r2'))}
        self.assertEqual(seen, dict.fromkeys(want, 2))
        self.assertEqual([(x[1]['seed'], x[1]['block']) for x in todo],
                         sorted(((x[1]['seed'], x[1]['block']) for x in todo),
                                key=lambda k: (f.SEEDS.index(k[0]), k[1])))

    def test_pilots(self):
        probes = list(f.pilots())
        self.assertEqual([s for _, _, s in probes], [527_000_000 + i*1000 for i in range(28)])
        self.assertEqual(Counter(p[:2] for p in probes), Counter({(x[2], x[3]) for x in f.batches()}))
        scored = {kw['seed_base'] for *_, kw in f.batches()}
        self.assertTrue(scored.isdisjoint(s for _, _, s in probes))

    def test_bind(self):
        proof = f.fingerprint()
        self.assertEqual((proof['games'], proof['batches'], proof['worlds']), (95_232, 384, 8928))
        self.assertEqual(proof['schedule_sha256'], SHA)
        self.assertEqual(proof['pilots'], [list(p) for p in f.pilots()])
        self.assertEqual(proof['combined_streams'], f.design.streams())
        self.assertEqual(f.canonical(proof), f.canonical(f.fingerprint()))
        for key, bits in [('r2', 112), ('s2', 16), ('g38683', 48)]:
            with self.subTest(key=key), patch.dict(f.WRITERS, {key: bits}):
                self.assertNotEqual(f.fingerprint()['schedule_sha256'], SHA)
        with patch.object(f, 'PILOT', 528_000_000), self.assertRaisesRegex(ValueError, 'pilot layout'):
            f.fingerprint()
        with patch.object(f, 'RIVALS', ('k2', 'r2', '70b')), self.assertRaisesRegex(ValueError, 'pilot layout'):
            f.fingerprint()
        with patch.object(f.design, 'LINEAGE', (0, 1, 6)), self.assertRaisesRegex(ValueError, 'allocation'):
            f.fingerprint()

    def test_role(self):
        seed = f.SEEDS[-1]
        for i, opts in f.design.scenes(seed):
            for rival, bits in [('k2', 16), ('r2', 48), ('70b', 112), ('s2', 112)]:
                rows, tasks = f.schedule(f'g{seed}', rival, opts)
                self.assertEqual(rows, f.dc.f.schedule(opts)[0])
                self.assertEqual(rows, f.schedule('base', rival, opts)[0])
                for pair, (x, y) in enumerate(zip(opts['a_kits'], opts['b_kits'], strict=True)):
                    for side in (0, 1):
                        task = tasks[2*pair + side]
                        self.assertEqual((task.seed, task.side_a, task.max_ticks),
                                         (opts['seed_base'] + pair, side, 10800))
                        self.assertEqual(list(task.kits), y+x if side else x+y)
                        self.assertEqual(list(task.ablate), [bits, 112] if side else [112, bits])
        for a, b, bad in [('base', 'k2', dict(delay_b=9)), ('base', 'k2', dict(use_bf16=True)),
                          ('base', 'k2', dict(temp_a=[.5]*3)), ('base', 'k2', dict(max_ticks=9000)),
                          ('base', 'k2', dict(maps=list(range(123)))), ('k2', 'base', {}),
                          ('base', f'g{seed}', {}), ('base', 'base', {}), ('base', 'p1', {})]:
            with self.subTest(a=a, b=b, bad=bad), self.assertRaises(ValueError):
                f.schedule(a, b, dict(opts, **bad))
        with patch.object(f.h.gpu.GpuEvalTask, 'side_a', 0), self.assertRaisesRegex(ValueError, 'routing'):
            f.schedule('base', 'k2', opts)


class TestReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.folder = Path(cls.tmp.name)
        cls.plan = dict(spec=dict(models={k: [str(i % 10)*64, 'c'*64] for i, k in enumerate(f.PATHS)}),
                        pin='0'*64, parity={})
        cls.receipt = cls.folder/'receipt.json'
        cls.blocks, cls.want = {}, []
        (cls.folder/'plan.json').write_bytes(canonical(cls.plan))
        for name, label, a, b, kw in f.batches():
            rows = list(games(a, b, kw))
            data = b''.join(map(canonical, rows))
            (cls.folder/(name+'.jsonl')).write_bytes(data)
            cls.blocks[name] = f.dc.p.teacher.receipt(data, rows)
            cls.want += [f.dc.p.compact(label, r) for r in rows]
        cls.names = list(cls.blocks)
        cls.receipt.write_bytes(canonical(dict(allocation=checksum(cls.plan), blocks=cls.blocks)))

    def replay(self, plan=None):
        return f.validated_records(self.folder, plan or self.plan, self.receipt)

    @contextmanager
    def changed(self, path, data):
        old = path.read_bytes() if path.exists() else None
        try:
            if data is None:
                path.unlink()
            else:
                path.write_bytes(data)
            yield
        finally:
            if old is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(old)

    def sealed(self, **blocks):
        return canonical(dict(allocation=checksum(self.plan), blocks=self.blocks | blocks))

    def test_complete(self):
        got = list(self.replay())
        self.assertEqual(len(got), 95_232)
        self.assertEqual(got, self.want)
        report = score.score(iter(got))
        self.assertEqual(report['decision']['mean'], 0.)
        self.assertFalse(report['decision']['review_mix'])
        self.assertEqual(report['by_seed']['27579']['primary_through_600']['base'],
                         dict(starts=5952, wins=0, losses=0, draws=1488))
        self.assertTrue(canonical(report))
        self.assertEqual([list(r)[:4] for r in got[::248]], [['seed', 'block', 'pilot', 'rival']]*384)
        self.assertEqual(got[0] | dict(fixture=0), dict(
            seed=27579, block=0, pilot='base', rival='k2', map=got[0]['map'], seat=0, fixture=0,
            score=1., ticks=800, timeout=False, sudden_death=False))
        # Both arms of a unit see byte-identical fixtures against the same rival.
        self.assertEqual([r['fixture'] for r in got[:248]], [r['fixture'] for r in got[248:496]])
        self.assertEqual(Counter(r['seed'] for r in got), dict.fromkeys(f.SEEDS, 15_872))

    def test_layout_checked_before_any_record(self):
        last = self.folder/(self.names[-1]+'.jsonl')
        other = dict(self.plan, pin='1'*64)
        cases = [('batch drift', last, None), ('batch drift', self.folder/'extra.jsonl', b''),
                 ('plan drift', self.folder/'plan.json', canonical(other)),
                 ('receipt drift', self.receipt, self.sealed()[:-1]),
                 ('receipt drift', self.receipt, canonical(dict(allocation=checksum(other), blocks=self.blocks))),
                 ('receipt drift', self.receipt, self.sealed(extra=self.blocks[self.names[0]])),
                 ('receipt drift', self.receipt, canonical(dict(
                     allocation=checksum(self.plan), blocks=self.blocks, pin='0'*64)))]
        for reason, path, data in cases:
            with self.subTest(path=path.name, reason=reason), self.changed(path, data), \
                    self.assertRaisesRegex(ValueError, reason):
                self.replay()
        with self.assertRaisesRegex(ValueError, 'plan drift'):
            self.replay(other)
        # Nothing above needed iteration, and the folder is intact again.
        self.assertEqual(next(self.replay()), self.want[0])

    def test_raw_rows(self):
        name, pair = self.names[0], self.names[1]  # base and g legs of one fixture
        path, twin = (self.folder/(n+'.jsonl') for n in (name, pair))
        data = path.read_bytes()
        lines = data.splitlines(keepends=True)
        base, g = (str(f.PATHS[k].resolve()).encode() for k in ('base', 'g27579'))
        cases = [('receipt drift', data.replace(b'"ticks":800', b'"ticks":801', 1)),
                 ('task or actor drift', data.replace(b'"a":"'+base, b'"a":"'+g, 1)),
                 ('task or actor drift', twin.read_bytes()),
                 ('task or actor drift', (self.folder/(self.names[8]+'.jsonl')).read_bytes()),
                 ('task or actor drift', b''.join([lines[1], lines[0], *lines[2:]])),
                 ('incomplete batch', b''.join(lines[:-1])),
                 ('bad result', data.replace(b'"draw_kind":null', b'"draw_kind":"timeout"', 1)),
                 ('bad result', data.replace(b'"ticks":10800', b'"ticks":10799', 1)),
                 ('bad result', data.replace(b'"ticks":800', b'"ticks":0', 1))]
        for reason, bad in cases:
            with self.subTest(reason=reason), self.changed(path, bad):
                with self.assertRaisesRegex(ValueError, reason):
                    next(self.replay())
        # A receipt rewritten to agree with altered bytes still needs a valid allocation and rows.
        bad = data.replace(b'"outcome":"a"', b'"outcome":"b"', 1)
        with self.changed(path, bad), self.assertRaisesRegex(ValueError, 'receipt drift'):
            next(self.replay())
        # Limit of this module: bytes and receipt rewritten together are internally consistent.
        # Only the caller's externally pinned receipt digest can reject that.
        _, _, a, b, kw = next(f.batches())
        rows = [dict(r, outcome='b') if j == 0 else r for j, r in enumerate(games(a, b, kw))]
        forged = self.sealed(**{name: f.dc.p.teacher.receipt(bad, rows)})
        with self.changed(path, bad), self.changed(self.receipt, forged):
            self.assertEqual(next(self.replay())['score'], 0.)

    def test_late_batch_and_mutation(self):
        path = self.folder/(self.names[-1]+'.jsonl')
        data = path.read_bytes()
        with self.changed(path, data.replace(b'"ticks":800', b'"ticks":801', 1)):
            rows = self.replay()
            self.assertEqual(list(islice(rows, 383*248)), self.want[:383*248])
            with self.assertRaisesRegex(ValueError, 'receipt drift'):
                next(rows)
        rows = self.replay()
        head = list(islice(rows, 95_231))
        with self.changed(self.receipt, self.sealed()+b'\n'):
            self.assertEqual(next(rows), self.want[-1])
            with self.assertRaisesRegex(ValueError, 'receipt drift'):
                next(rows)
        self.assertEqual(len(head), 95_231)


if __name__ == '__main__':
    unittest.main()
