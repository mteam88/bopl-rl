"""No simulator or panel inputs; validate SC01 using invented worlds."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import run as r


class TestCompare(unittest.TestCase):
    def setUp(self):
        self.tasks = [dict(id=str(i), p1_seeds=list(range(4*i,4*i+4)), session=i+1, script='s'+str(i))
                      for i in range(2)]
        self.labels = [dict(id='0', winner='a', ticks=r.LATE), dict(id='1', winner='b', ticks=100)]
        self.rows = [dict(id=str(i//4), seed=i, ticks=12, flags=5, wins=[False,True], decisions=3, trace='a'*64)
                     for i in range(8)]
        self.rows[0]['wins'] = [True,False]
        self.rows[1]['wins'] = [False,False]
        self.rows[2].update(ticks=r.CAP, flags=7, wins=[True,False], decisions=r.CAP//4)
        self.rows[3].update(ticks=r.LATE, decisions=r.LATE//4)

    def test_pairing_and_draws(self):
        s = r.summarize(self.tasks, self.rows, self.labels)
        self.assertEqual(s['all']['worlds'], 2)
        self.assertEqual(s['script/s0'], s['session/1'])
        self.assertEqual(s['all']['counts']['bot'], dict(win=1, loss=5, draw=2, late=2, timeout=1))
        self.assertEqual(s['all']['counts']['human'], dict(win=1, loss=1, draw=0, late=1, timeout=0))
        self.assertEqual(s['all']['rates']['delta']['score'], -.25)
        self.assertEqual(s['all']['rates']['delta']['timeout'], .125)
        self.assertEqual(s['script/s0']['rates']['delta']['late_as_draw'], .125)
        self.assertEqual(s['all']['rates']['delta']['late_as_draw'], .0625)

    def test_missing_duplicate_or_reordered(self):
        for rows in (self.rows[1:], [self.rows[0]]*8, self.rows[::-1]):
            with self.assertRaises(AssertionError):
                r.validate(self.tasks, rows)
        with self.assertRaises(AssertionError):
            r.summarize(self.tasks, self.rows, self.labels[::-1])

    def test_bad_endpoint(self):
        for change in (dict(flags=7), dict(flags=4), dict(flags=13), dict(ticks=0), dict(decisions=4),
                       dict(wins=[True,True]), dict(wins=[1,0]), dict(seed=True), dict(trace='f'*63)):
            with self.assertRaises(AssertionError):
                r.validate(self.tasks, [dict(self.rows[0], **change), *self.rows[1:]])

    def test_closure(self):
        plan = dict(fixtures=r.digest(r.canonical(self.tasks)))
        pin = r.digest(r.canonical(plan))
        with tempfile.TemporaryDirectory(dir=r.HERE,prefix='.scratch') as d:
            folder = Path(d)
            raw = b''.join(map(r.canonical, self.rows))
            r.write(folder/'plan.json',r.canonical(plan))
            r.write(folder/'fixtures.json',r.canonical(self.tasks))
            r.write(folder/'raw.jsonl',raw)
            with self.assertRaises(FileNotFoundError):
                r.read_closed(folder, pin, plan, self.tasks)
            seal = r.receipt(pin, raw, self.tasks)
            r.write(folder/'closed.json',r.canonical(seal))
            self.assertEqual(r.read_closed(folder,pin,plan,self.tasks),(self.rows,seal))
            with self.assertRaises(AssertionError):
                r.read_closed(folder,'0'*64,plan,self.tasks)
            (folder/'raw.jsonl').write_bytes(raw.replace(b'aaaa',b'bbbb'))
            with self.assertRaises(AssertionError):
                r.read_closed(folder,pin,plan,self.tasks)
            with self.assertRaises(FileExistsError):
                r.write(folder/'raw.jsonl',raw)

    def test_pause(self):
        with tempfile.TemporaryDirectory(dir=r.HERE,prefix='.scratch') as d, patch.object(r,'OUT',Path(d)):
            r.guard()
            (Path(d)/'PAUSE').touch()
            with self.assertRaises(AssertionError):
                r.guard()

    def test_coordinator_writes_only_complete_batch(self):
        plan = dict(fixtures=r.digest(r.canonical(self.tasks)))
        pin = r.digest(r.canonical(plan))
        with tempfile.TemporaryDirectory(dir=r.HERE,prefix='.scratch') as d, \
                patch.object(r,'freeze',return_value=(pin,plan,self.tasks,None)), \
                patch.object(r,'worker',return_value=self.rows) as worker, patch.object(r,'OUT',Path(d)/'ok'):
            seal = r.run(pin,plan,self.tasks)
            self.assertEqual(r.read_closed(r.OUT,pin,plan,self.tasks), (self.rows,seal))
            with self.assertRaises(FileExistsError):
                r.run(pin,plan,self.tasks)
            worker.return_value = self.rows[:-1]
            with patch.object(r,'OUT',Path(d)/'bad'), self.assertRaises(AssertionError):
                r.run(pin,plan,self.tasks)
            self.assertFalse((Path(d)/'bad'/'raw.jsonl').exists())
            self.assertFalse((Path(d)/'bad'/'closed.json').exists())
