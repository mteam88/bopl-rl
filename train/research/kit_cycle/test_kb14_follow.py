"""Invented activation, release and right-censoring cases."""
import unittest

import numpy as np

from kb14_follow import events, follow, summarize
from test_kb14_metrics import panel


class Follow(unittest.TestCase):
    def test_release(self):
        rows = []
        for slot in range(3):
            tape = np.zeros((48, 24), np.int32)
            tape[31:, 1] = 15
            tape[31, 12+slot] = 1
            tape[32, 22] = 65535
            rows.append((0, events(tape, slot)))
            rows.append((0, events(tape[:32], slot)))
            tape[32, 22] = 1
            tape[32, 1] ^= 2 << slot
            rows.append((1, events(tape, slot)))
            tape[32, 1] = 15
            tape[32, 22] = 1 << 15
            tape[46, 1] = 1
            rows.append((2, events(tape, slot)))
        result = summarize(rows)
        self.assertEqual(result['joint_maps'], 3)
        counts = result['counts']
        for key in ('both', 'keep_only', 'release_only', 'ended', 'censored', 'voluntary_keep'):
            self.assertEqual(counts[key], 3)
        self.assertEqual(counts['released'], 6)
        self.assertEqual([v['n'] for v in result['held'].values()], [6, 6, 6, 3])

    def test_populations(self):
        report = follow(panel())
        base, edited = [report[key]['all'] for key in ('natural', 'edited')]
        self.assertEqual(base['counts']['starts'], 72)
        self.assertEqual(base['counts']['without_press'], 48)
        self.assertIsNone(base['held']['2']['pct'])
        self.assertEqual(edited['counts']['joint'], 48)
        self.assertEqual(edited['counts']['failed'], 24)
        self.assertEqual(edited['counts']['ended'], 24)
        self.assertEqual(edited['counts']['released'], 24)


if __name__ == '__main__':
    unittest.main()
