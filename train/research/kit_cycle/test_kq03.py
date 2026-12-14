"""CPU checks against the sealed KS04 endpoints and a synthetic dispatch."""
from contextlib import contextmanager
import unittest
from unittest.mock import patch

import kq03 as run
import check_kq03 as independent
import test_kq02 as original

q = run.q


class Fresh(unittest.TestCase):
    def test_assignment(self):
        def seeds(fixtures):
            return {row['seed'] for *_,rows in fixtures for row in rows}
        current = seeds(independent.fixtures())
        self.assertEqual(len(current),1984)
        self.assertFalse(current & seeds(independent.c.fixtures()))
        with run.bind():
            plan = q.freeze(run.T,q.TRAIN)
            independent.validate_plan(plan,q.digest(plan))
            print('verified',q.digest(plan))
            self.assertEqual(q.OUT,independent.ROOT)
            self.assertEqual(q.digest(plan['tasks']),run.SCHEDULE)
            with self.assertRaises(ValueError):
                q.freeze('wrong',q.TRAIN)
            plan['tasks'][0][-1] = 'a'*64
            with self.assertRaises(AssertionError):
                independent.validate_plan(plan,q.digest(plan))

    def test_dispatch(self):
        synthetic = original.synthetic

        @contextmanager
        def local():
            with synthetic() as old:
                self.assertFalse(q.OUT.is_relative_to(independent.c.ROOT))
                self.assertTrue(q.Path(old['paths']['joint']).is_relative_to(q.OUT.parent))
                with patch.multiple(run,OUT=q.OUT,T=old['ks']),run.bind():
                    plan = q.freeze(run.T,q.TRAIN)
                    self.assertEqual(q.digest(plan['tasks']),run.SCHEDULE)
                    self.assertTrue(q.Path(plan['paths']['joint']).is_relative_to(q.OUT.parent))
                    yield plan

        with patch.object(original,'synthetic',local):
            original.Dispatch('test_full_panel').test_full_panel()


if __name__=='__main__':
    unittest.main()
