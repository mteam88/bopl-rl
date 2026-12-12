"""No native game, scores or model data used."""
import unittest
from itertools import chain
from unittest.mock import patch
import fixture as f


def synth():
    for _, i, a, b, kw in f.batches():
        for task in f.h.schedule(kw):
            yield f.dc.p.compact(dict(block=i, pilot=a, rival=b),
                                 dict(task, ticks=300, outcome='draw', draw_kind='both-dead'))


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(synth())

    def test_bind(self):
        proof = f.fingerprint()
        self.assertEqual(proof['games'], len(self.rows))
        self.assertEqual(proof['schedule_sha256'], '2bd592aa80b4a2d4ebb940be8eda2809690373ce18e8c219bca45baec9375898')
        with patch.dict(f.WRITERS, {'r2':112}):
            self.assertNotEqual(proof['schedule_sha256'], f.fingerprint()['schedule_sha256'])

    def test_role(self):
        for i, opts in f.scenes():
            for rival, bits in [('k2',16), ('r2',48)]:
                rows, tasks = f.schedule('base', rival, opts)
                self.assertEqual(rows, f.dc.f.schedule(opts)[0])
                for pair, (x, y) in enumerate(zip(opts['a_kits'], opts['b_kits'], strict=True)):
                    if i >= 6:
                        self.assertNotEqual(sorted(x), sorted(y))
                    for side in (0, 1):
                        task = tasks[2*pair + side]
                        self.assertEqual(list(task.kits), y+x if side else x+y)
                        self.assertEqual(list(task.ablate), [bits,112] if side else [112,bits])
        with self.assertRaises(ValueError):
            f.schedule('base','k2',dict(opts, delay_b=9))

    def test_sign(self):
        zero = f.score(self.rows)
        self.assertFalse(zero['review_replication'])
        self.assertEqual(zero['differences']['all']['score'], 0)
        rows = self.rows.copy()
        rows[248] = dict(rows[248], score=1., ticks=6960, sudden_death=True)
        report = f.score(rows)
        self.assertTrue(report['review_replication'])
        self.assertEqual(report['differences']['all']['score'], .5/(2*5952))
        self.assertEqual(report['differences']['all']['late_as_draw'], 0)
        self.assertEqual(report['differences']['r2']['score'], 0)
        self.assertEqual(report['by_seed']['g12881']['score'], .5/5952)
        rows[0] = dict(rows[0],score=1.)
        self.assertFalse(f.score(rows)['review_replication'])

    def test_reject(self):
        for update in [dict(pilot='g12881'), dict(seat=True), dict(timeout=True), dict(ticks=10800,score=1),
                       dict(score=False),dict(fixture='0'*64),dict(sudden_death=True)]:
            with self.subTest(update=update), self.assertRaises(ValueError):
                f.score(chain([dict(self.rows[0], **update)], self.rows[1:]))
        for bad in [self.rows[:-1], chain(self.rows,[None]), chain([self.rows[0]], self.rows[:-1])]:
            with self.assertRaises(ValueError):
                f.score(bad)


if __name__ == '__main__':
    unittest.main()
