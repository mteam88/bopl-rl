"""FM01 generated tasks and synthetic outcomes only. No study, checkpoint or game reads."""
from collections import Counter
from contextlib import contextmanager
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mix_panel import fixture as f, score as sc
from mix_design.units import jobs, checkpoint
from response.run import canonical

SHA = '1e20e3b572df4f0c171471bee75373dcb9f33bed95f0abc48115bbaa23de6d66'


def inputs(values, late=1):
    ds = [dict(score=F(x, 100), late_as_draw=F(late, 100)) for x in values]
    rivals = {b:dict(score=F(1, 50), late_rate=F(1, 20), timeout_rate=F(1, 100)) for b in f.RIVALS}
    return ds, rivals


class Decision(unittest.TestCase):
    def test_sequence(self):
        result = sc.decision(inputs([1]*6), inputs([2]*6))
        self.assertTrue(result['review_mix'])  # no 2pp veto on the increment
        self.assertFalse(result['M-B']['descriptive_only'])
        self.assertFalse(result['absolute_upper_below_margin'])
        result = sc.decision(inputs([3]*6), inputs([1]*6))
        self.assertTrue(result['absolute_upper_below_margin'] and result['M-B']['passes_checks'])
        self.assertFalse(result['review_mix'])
        result = sc.decision(inputs([4]*4+[0, 0]), inputs([3]*6))
        self.assertTrue(result['M-B']['descriptive_only'])
        self.assertFalse(result['M-F']['checks']['signs'] or result['review_mix'])
        self.assertFalse(sc.decision(inputs([3]*6), inputs([4]*6, 0))['review_mix'])
        with self.assertRaises(ValueError):
            sc.decision(inputs([3]*5), inputs([3]*6))

    def test_exact_guards(self):
        good = inputs([1, 2, 3, 4, 5, 6])
        self.assertAlmostEqual(sc.decision(good, good)['M-F']['lower95'], .035-sc.T5*(.00035/6)**.5)
        self.assertFalse(sc.decision(inputs([0]*6), good)['M-F']['checks']['lower'])
        bad = inputs([4]*6)
        bad[1]['k2']['score'] = 0
        bad[1]['r2']['late_rate'] += F(1, 100000)
        bad[1]['k2']['timeout_rate'] += F(1, 100000)
        for which in ('M-F', 'M-B'):
            result = sc.decision(bad, good) if which == 'M-F' else sc.decision(good, bad)
            self.assertFalse(result['review_mix'])
            self.assertEqual({k for k,v in result[which]['checks'].items() if not v},
                             {'k2_positive', 'r2_late', 'k2_timeout'})

    def test_draws(self):
        self.assertEqual(jobs(True), [('F', 57135), ('M', 57135)])
        self.assertEqual(jobs()[::2], list(zip('FFMFMM', f.SEEDS)))
        self.assertEqual(Counter(jobs()), Counter((arm, s) for s in f.SEEDS for arm in 'FM'))
        for arm, steps in [('F', 491520000), ('M', 327680000)]:
            self.assertEqual(checkpoint(arm), f'checkpoints/policy-{steps:09d}.bin')
            self.assertEqual(checkpoint(arm, True), f'checkpoints/policy-{steps//100:09d}.bin')
        with patch.dict(f.PATHS, {'k2':f.PATHS['r2'], 'r2':f.PATHS['k2']}):
            self.assertNotEqual(f.fingerprint()['schedule_sha256'], SHA)
        with patch.dict(f.WRITERS, {'k2':112}), self.assertRaisesRegex(ValueError, 'writer'):
            f.fingerprint()
        self.assertEqual(f.workers()['initial_states'], 2688)
        self.assertEqual([s for _, _, s in f.pilots()], list(range(529000000,529038000,1000)))


def fake(a, b, kw, i):
    # B always loses, F draws, M wins in matched blocks and draws elsewhere. G always wins.
    outcome = 'b' if a == 'base' else 'a' if a.startswith('g') or (
        a.startswith('m') and i in (0,1,6,7)) else 'draw'
    for j, task in enumerate(f.schedule(a, b, kw)[0]):
        ticks = (600, 601, 6959, 6960)[j % 4]
        n = (ticks+3)//4
        yield dict(task, a=str(f.PATHS[a].absolute()), b=str(f.PATHS[b].absolute()),
                   seed_base=kw['seed_base'], ticks=ticks, outcome=outcome,
                   draw_kind='both-dead' if outcome == 'draw' else None,
                   behavior=dict(decisions=n, free_a=n, latched_a=0, free_b=n-1, latched_b=1))


class Panel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.path = Path(tmp.name)
        cls.panel = f.fingerprint()
        cls.plan = dict(spec=dict(panel=cls.panel), parity={}, pin='0'*64)
        (cls.path/'plan.json').write_bytes(canonical(cls.plan))
        blocks = {}
        for name, label, a, b, kw in f.batches():
            games = list(fake(a,b,kw,label['block']))
            data = ''.join(json.dumps(g)+'\n' for g in games).encode()
            (cls.path/(name+'.jsonl')).write_bytes(data)
            blocks[name] = f.dc.p.teacher.receipt(data, games)
        cls.head = cls.path/(next(iter(blocks))+'.jsonl')
        cls.proof = dict(allocation=f.dc.audit.checksum(cls.plan), blocks=blocks)
        cls.receipt = cls.path/'receipt.json'
        cls.receipt.write_bytes(canonical(cls.proof))
        cls.sha = sha256(cls.receipt.read_bytes()).hexdigest()

    def replay(self):
        return f.validated_records(self.path, self.plan, self.sha)

    def test_complete(self):
        self.assertEqual(self.panel['schedule_sha256'], SHA)
        self.assertEqual(self.panel['combined_streams']['streams'], 36957)
        report = sc.score(self.replay())
        self.assertTrue(canonical(report))
        self.assertEqual(report['games'], 119040)
        self.assertTrue(report['decision']['review_mix'])
        self.assertEqual(report['decision']['M-F']['mean'], 1/6)
        self.assertEqual(report['decision']['M-F']['late_as_draw'], 1/8)
        self.assertEqual(report['decision']['M-B']['mean'], 2/3)
        d = report['differences']
        self.assertEqual(d['matched']['M-G']['score'], 0)
        self.assertEqual(d['matched']['F-G']['score'], -.5)
        self.assertEqual(d['matched']['G-B']['score'], 1)
        self.assertEqual(d['seat1']['F-B']['late_as_draw'], .25)
        for s in f.SEEDS:
            unit = report['by_seed'][str(s)]
            self.assertEqual(unit['primary_through_600']['M'], dict(starts=5952, wins=496, losses=0, draws=992))
            self.assertEqual(unit['counts']['matched']['G']['wins'], 1984)
            self.assertEqual(unit['counts']['primary']['M']['wins'], 1984)
            self.assertNotIn('G', unit['counts']['primary'])

    @contextmanager
    def changed(self, path, data):
        old = path.read_bytes() if path.exists() else None
        try:
            path.write_bytes(data)
            yield
        finally:
            if old is None:
                path.unlink()
            else:
                path.write_bytes(old)

    def test_modified_after_consumption(self):
        stream = self.replay()
        for _ in range(300):
            next(stream)
        with self.changed(self.head, b''), self.assertRaisesRegex(ValueError, 'batch changed during replay'):
            for _ in stream:
                pass

    def test_assignment(self):
        with patch.object(f, 'fingerprint', return_value=self.panel):
            r = next(self.replay())
        for change in (dict(map=True), dict(seat=False), dict(fixture='f'*64), dict(seed=1),
                       dict(rival='r2'), dict(pilot='m66883'), dict(score=True), dict(ticks=6960),
                       dict(timeout=0), dict(sudden_death=True), dict(extra=1),
                       dict(ticks=10800, timeout=True, sudden_death=True)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'schema|assignment|result'):
                sc.score([dict(r, **change)])
        with self.assertRaisesRegex(ValueError, 'assignment'):
            sc.score([r,r])
        with self.assertRaisesRegex(ValueError, 'longer'):
            sc.score([r])

    def test_receipt(self):
        data = self.head.read_bytes()
        with patch.object(f, 'fingerprint', return_value=self.panel):
            for path, bad, error in [
                (self.path/'extra.jsonl', b'', 'allocation'),
                (self.path/'plan.json', b'{}', 'allocation'),
                (self.receipt, canonical(self.proof)+b' ', 'receipt digest'),
                (self.head, data.replace(b'"ticks": 600', b'"ticks": 601', 1), 'batch receipt'),
                (self.head, data.replace(b'"ticks": 600', b'"ticks": 601, "ticks": 600', 1), 'duplicate'),
                (self.head, data.replace(b'"side": 0', b'"side": false', 1), 'actor drift'),
                (self.head, data.replace(b'"a": "', b'"a": "wrong', 1), 'actor drift')]:
                with self.subTest(error=error), self.changed(path, bad), self.assertRaisesRegex(ValueError, error):
                    next(self.replay())
            # Consistent forgery: even with a new receipt seal, reject a bad clock.
            bad = data.replace(b'"free_a": 150', b'"free_a": 149', 1)
            name = self.head.stem
            block = self.proof['blocks'][name] | dict(sha256=sha256(bad).hexdigest())
            seal = canonical(self.proof | dict(blocks=self.proof['blocks'] | {name:block}))
            with self.changed(self.head, bad), self.changed(self.receipt, seal):
                with self.assertRaisesRegex(ValueError, 'receipt digest'):
                    next(self.replay())
                with self.assertRaisesRegex(ValueError, 'clock drift'):
                    next(f.validated_records(self.path, self.plan, sha256(seal).hexdigest()))


if __name__ == '__main__':
    unittest.main()
