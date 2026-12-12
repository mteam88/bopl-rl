"""Run via bash train/research/archive_q32/run.sh test_audit.py."""
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import audit as a


class TestAudit(unittest.TestCase):
    def test_end_boundary(self):
        win = (True, False)
        self.assertEqual(a.endpoint(10, 10, 5, win, win), 'exact')
        self.assertEqual(a.endpoint(9, 10, 5, win, win), 'early')
        self.assertEqual(a.endpoint(10, 10, 4, win, win), 'open')
        self.assertEqual(a.endpoint(10, 10, 5, (True, True), win), 'wrong_winner')
        for flags in (2, 3, 8, 9):
            with self.assertRaises(AssertionError):
                a.endpoint(10, 10, flags, win, win)

    def test_eligibility(self):
        g = dict(session='a', round=3, players=[0, 1], failed=False, replay_sha256='test')
        rows = [dict(g, players=[0]), dict(g, failed=True), dict(g, session='b'), dict(g, round=4), g, g]
        rules = [dict(session='a', rounds=[4]), dict(session='b')]
        counts = Counter()
        self.assertEqual(list(a.select(rows, rules, counts)), [g])
        self.assertEqual(counts, dict(journal=6, not_duel=1, failed=1, excluded=2, eligible=1, duplicate=1))

    def test_wire(self):
        rows = map(json.loads, a.JOURNAL.read_text().splitlines())
        g = next(a.select(rows, json.loads(a.RULES.read_text()), Counter()))
        m, x = a.decode(a.ARCH/Path(g['replay']).name)
        a.validate(g, m, x)
        for field in ('sha256', 'source', 'catalog'):
            with self.assertRaises(AssertionError):
                a.validate(g, dict(m, **{field: 'bad'}), x)
        for field in ('angle', 'buttons', 'delay'):
            altered = x.copy()
            altered[field][239, 1] = 1
            with self.assertRaises(AssertionError):
                a.validate(g, m, altered)

    def test_initial_jump_sensitivity(self):
        import numpy as np
        x = np.zeros((a.WARMUP+5, 2), [('buttons', 'u2')])
        x['buttons'][-5:, 0] = [3, 9, 1, 6, 5]
        x['buttons'][-5:, 1] = 7
        y = a.clear_initial_jump(x)
        self.assertEqual(list(y['buttons'][-5:, 0]), [2, 8, 0, 6, 5])
        self.assertEqual(list(x['buttons'][-5:, 0]), [3, 9, 1, 6, 5])
        self.assertTrue(np.array_equal(x[:, 1], y[:, 1]))

    def test_preterminal(self):
        seen = {}
        left = SimpleNamespace(x=0, y=0, deaths=0)
        right = SimpleNamespace(x=1, y=0, deaths=0)
        a.compare(seen, [left, left], [left, right], 10)
        self.assertEqual(seen, {'xy':10})
        right.y, right.deaths = -(1<<32), 1
        a.compare(seen, [left, left], [left, right], 12)
        self.assertEqual(seen, dict(xy=10, one_unit=12, deaths=12))

    def test_pauses(self):
        with patch.object(Path, 'exists', lambda p: p == a.ART/'PAUSE'):
            with self.assertRaisesRegex(AssertionError, 'paused'):
                a.guard()


if __name__ == '__main__':
    unittest.main()
