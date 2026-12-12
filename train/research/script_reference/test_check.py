"""Synthetic packet and terminal tests. No archive or real policy rollout."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import check as c


class Script:
    def __init__(self):
        self.decisions = 0

    def tick(self, wire):
        if not isinstance(wire, bytes):
            return 1, (0, 0)
        self.decisions = wire[0] // 4 + 1
        # Wrong angle on the first four ticks, wrong buttons on the next four.
        return 0, [(7, 0), (0, 8), (0, 0)][self.decisions - 1]


class TestFactual(unittest.TestCase):
    def run_case(self, terminal, correct=True):
        seen = []
        rows = [dict(angle=(i, 0), buttons=(i, 0)) for i in range(9)]
        def state(h, e):
            return NS(e=e, header=NS(flags=int(e == terminal)),
                      players=[NS(flags=2 * correct), NS(flags=2 * (not correct))])
        game = dict(ticks=9, decisions=3, players=[dict(won_round=True), dict(won_round=False)])
        with patch.object(c, 'state', state), patch.object(c, 'state_bytes', lambda s: bytes([s.e])), \
             patch.object(c, 'step', lambda h, row: seen.append(row)):
            counts, first, _ = c.factual(None, Script(), game, [None]*c.WARMUP + rows)
        self.assertEqual(first, 0)
        self.assertEqual(seen, rows[:terminal])  # no P2 substitution despite mismatch
        self.assertFalse(counts['joint_exact_games'])
        return counts

    def test_exact_end_does_not_hide_misses(self):
        r = self.run_case(9)
        self.assertEqual((r['end_exact'], r['ticks'], r['wrong_ticks']), (1, 9, 8))
        self.assertEqual((r['decisions'], r['wrong_decisions'], r['wrong_angle'], r['wrong_buttons']), (3, 2, 1, 1))

    def test_missing_tail_not_silently_counted(self):
        r = self.run_case(5)
        self.assertEqual((r['end_early'], r['missing_ticks'], r['missing_decisions']), (1, 4, 1))
        self.assertEqual((r['wrong_ticks'], r['wrong_decisions']), (5, 2))

    def test_open_and_wrong_winner(self):
        self.assertEqual(self.run_case(None)['end_open'], 1)
        self.assertEqual(self.run_case(9, False)['end_wrong_winner'], 1)
