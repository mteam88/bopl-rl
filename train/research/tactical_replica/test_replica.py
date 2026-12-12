"""T02 input and isolation checks only: no games, smoke, weights or ledger."""
from argparse import Namespace
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import replica as r
from replica import t, x, score


class ReplicaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = np.random.default_rng([82461000,100])
        cls.prior = list(x.fixtures(x.DEV,32)) + list(x.fixtures(x.TEST,124)) + [
            dict(f,policy=int(old.integers(1,2**32))) for i in range(4)
            for f in x.fixtures(82461000+1000*i,124)]

    def test_schedule(self):
        rows = r.fixtures(self.prior)
        rng = np.random.default_rng([82561000,100])
        expected = [dict(f,policy=int(rng.integers(1,2**32)))
                    for b in (82561000,82564000,82568000,82583000) for f in x.fixtures(b,124)]
        self.assertEqual(rows,expected)
        self.assertEqual(Counter((f['track'],f['level']) for f in rows),
                         {(k,m):4 for m in range(124) for k in ('generalist','stress')})
        for key in (r.deal,lambda f:f['seed'],lambda f:f['policy']):
            new = set(map(key,rows))
            self.assertEqual(len(new),992)
            self.assertTrue(new.isdisjoint(map(key,self.prior)))
        for bad in (rows[0],dict(self.prior[0],seed=rows[0]['seed']),
                    dict(self.prior[0],policy=rows[0]['policy'])):
            with self.assertRaises(AssertionError):
                r.fixtures(self.prior+[bad])

    def test_fail_closed(self):
        with patch.object(r,'parent_plan',return_value={}):
            with self.assertRaisesRegex(AssertionError,'T01 input'):
                r.plan(None)
        for mode in ('run','verify'):
            with self.assertRaisesRegex(AssertionError,'T02 input'):
                r.execute(Namespace(mode=mode,pin='wrong'),{},0)
        with patch.object(r.os,'sched_getaffinity',return_value={8}):
            with self.assertRaises(AssertionError):
                r.guard()
        with TemporaryDirectory() as tmp, patch.object(r,'HERE',Path(tmp)), \
                patch.object(t.environment,'selected_game',return_value=t.Q32):
            (Path(tmp)/'PAUSE').touch()
            with self.assertRaisesRegex(AssertionError,'paused'):
                r.guard()

    def test_verify_namespace_and_receipt_first(self):
        with ExitStack() as ctx:
            folder = Path(ctx.enter_context(TemporaryDirectory()))
            ctx.enter_context(patch.object(r,'OUT',folder))
            ctx.enter_context(patch.multiple(t,OUT=t.OUT,guard=t.guard,plan=t.plan))
            ctx.enter_context(patch.object(score,'BASE',score.BASE))
            args = Namespace(mode='verify',pin=x.pin({}))
            with self.assertRaises(FileNotFoundError) as exc:
                r.execute(args,{},0)
            self.assertEqual(Path(exc.exception.filename),folder/'receipt.json')
            self.assertIs(t.plan,r.plan)
            self.assertIs(t.guard,r.guard)
            self.assertEqual(t.BASE,82461000)
            self.assertEqual(score.BASE,82561000)
            expected = np.random.default_rng([82561000,23,1,917]).integers(6,size=2700)
            np.testing.assert_array_equal(t.tape(23,1),expected)
            self.assertIs(t.analyze,score.analyze)
            self.assertIs(t.validate_group,score.validate_group)
            (folder/'receipt.json').write_text('{"pin":"wrong"}')
            with self.assertRaises(AssertionError):
                r.execute(args,{},0)
            with self.assertRaisesRegex(AssertionError,'already started'):
                r.execute(Namespace(mode='run',pin=args.pin),{},0)


if __name__ == '__main__':
    unittest.main()
