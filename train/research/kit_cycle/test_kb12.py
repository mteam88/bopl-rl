"""KB12 cross-implementation and synthetic reservation tests."""
import unittest
from unittest.mock import patch

import check_kb12 as audit
import kb12 as study
import test_kb11 as parent_test
from test_kb12_metrics import panel


class Replication(unittest.TestCase):
    def test_assignment(self):
        tasks = study.design()
        self.assertEqual(tasks, list(audit.fixtures()))
        self.assertEqual(study.prior.BASE, 639000000)
        self.assertEqual(study.prior.OUT, study.A/'kb11')
        self.assertEqual(study.q.OUT, study.A/'kb10')
        self.assertEqual(len({t[0] for t in tasks}), 12)
        self.assertEqual(len({t[5] for t in tasks}), 12)
        seeds = {t[4]['seed_base']+i for t in tasks for i in range(124)}
        self.assertEqual(len(seeds), 744)
        self.assertTrue(all(640000000 <= s <= 640021123 for s in seeds))
        self.assertFalse(seeds.intersection(t[4]['seed_base']+i for t in study.prior.design() for i in range(124)))

    def test_estimators(self):
        audit.old.compare(study.metrics.score(panel()), audit.reconstruct(panel()))

    def test_dispatch(self):
        # The inherited synthetic 24-tape test covers launch, refusal to reuse
        # the directory, packet replay and the independent seal check.
        with patch.multiple(parent_test, study=study, audit=audit):
            parent_test.TestRelease('test_dispatch').test_dispatch()
        self.assertEqual(study.prior.OUT, study.A/'kb11')
        self.assertEqual(study.q.OUT, study.A/'kb10')
        self.assertEqual(audit.prior.ROOT, study.A/'kb11')
        self.assertEqual(study.digest(study.prior.spec()), study.PARENT)


if __name__ == '__main__':
    unittest.main()
