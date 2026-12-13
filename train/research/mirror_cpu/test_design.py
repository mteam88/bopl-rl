"""Synthetic tests of the isolated QM01 assignment and outcome reader."""
import copy
from hashlib import sha256
import itertools
import json
import math
import unittest
from unittest.mock import patch

if __package__:
    from . import design as d
else:
    import design as d


SEEDS = (27579, 30518, 38969, 30381, 38067, 38683)


def digest(rows):
    raw = json.dumps(rows, sort_keys=True, separators=(',', ':')) + '\n'
    return sha256(raw.encode('ascii')).hexdigest()


def game(i, won):
    return dict(ticks=100, sd_tick=None, timeout=False, won=won,
                trace=f'{i:064x}', overflow_lines=0, max_first_overflow=None)


def fixtures(wins):
    """Give G this many wins per unit; all remaining games drawn."""
    return [game(i, [j == row['seat'] and i % 248 < wins[i // 248] for j in (0, 1)])
            for i, row in enumerate(d.schedule())]


class Assignment(unittest.TestCase):
    def test_independent_pins(self):
        self.assertEqual(d.SEEDS, SEEDS)
        for smoke, pin, count in [
            (False, 'f65f21f747f54e051bcbdd285128a13392b4743f2f0fd2896f1658f098c723d4', 1488),
            (True, 'e9aa86ab7a5231e764c0d410cd20dd5186dfdc8fedd6ab7a363e28f76e077001', 12),
        ]:
            rows = d.schedule(smoke)
            self.assertEqual(len(rows), count)
            self.assertEqual(digest(rows), pin)
            self.assertEqual(d.checksum(rows), pin)
        self.assertEqual(d.schedule()[0], dict(seed=27579, level=0, kits=[[20,31,2],[20,31,2]],
                                               seat=0, world=706880385, sampler=529874505))

    def test_pairs_and_seeds(self):
        seen, maps_kits, support = {0, *SEEDS}, set(), set()
        repeated = False
        for smoke in (False, True):
            rows = d.schedule(smoke)
            ordered = list(enumerate(SEEDS)) if smoke else list(itertools.product(range(124), SEEDS))
            if not smoke:
                ordered.sort(key=lambda p: SEEDS.index(p[1]))
            self.assertEqual([(r['level'], r['seed']) for r in rows[::2]], ordered)
            for a, b in zip(rows[::2], rows[1::2], strict=True):
                self.assertEqual(a['seat'], 0)
                self.assertEqual(dict(a, seat=1), b)
                left, right = a['kits']
                self.assertEqual(left, right)
                self.assertEqual(len(left), 3)
                support.update(left)
                repeated |= len(set(left)) != 3
                key = (a['level'], *left)
                if smoke:
                    self.assertNotIn(key, maps_kits)
                maps_kits.add(key)
                w, s = a['world'], a['sampler']
                for x in (s, w, s*7, s*7+1):
                    self.assertNotIn(x % 2**31, seen)
                    seen.add(x % 2**31)
        self.assertTrue(repeated)
        self.assertEqual(support, set(range(2, 39)) - {12, 15})

    def test_no_aliasing(self):
        rows = d.schedule()
        rows[0]['kits'][0][0] = 99
        for r, role in [(rows[0], 1), (rows[1], 0), (d.schedule()[0], 0)]:
            self.assertEqual(r['kits'][role][0], 20)

    def test_drift_and_collision_refused(self):
        with self.assertRaises(ValueError):
            d.schedule(1)
        with patch.object(d, 'SMOKE_SHA256', '0'*64), self.assertRaises(RuntimeError):
            d.schedule()
        with patch.object(d, '_draw', return_value=1), self.assertRaisesRegex(RuntimeError, 'collision'):
            d.schedule()

    def test_high_tail_rejection(self):
        with patch.object(d, 'sha256') as h:
            h.return_value.digest.side_effect = [b'\xff'*32, (36).to_bytes(32, 'big')]
            self.assertEqual(d._draw('test', 35), 1)
            self.assertEqual([c.args[0] for c in h.call_args_list],
                             [b'QM01-q32-v1/test/0', b'QM01-q32-v1/test/1'])


class Scoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = d.schedule()
        cls.draws = fixtures([0]*6)

    def test_physical_seat_and_draws(self):
        games = [game(i, [True, False]) for i in range(1488)]
        games[0]['won'] = [False, False]
        games[1]['won'] = [True, True]
        games[2].update(ticks=10800, timeout=True, sd_tick=6962)
        result = d.summarize(self.rows, games)
        for bucket, expected in zip([result['pooled'], *result['seats']],
                                    [(742, 743, 3), (742, 0, 2), (0, 743, 1)], strict=True):
            self.assertEqual((bucket['wins'], bucket['losses'], bucket['draws']), expected)
            self.assertEqual(bucket['games'], sum(expected))
        self.assertEqual(result['pooled']['timeouts'], 1)
        self.assertEqual(result['pooled']['sd_games'], 1)
        self.assertEqual(result['pooled']['cutoff_games'], 1)
        self.assertFalse(result['positive_signal'])

    def test_early_per_start_and_paired_points(self):
        games = copy.deepcopy(self.draws)
        for i, v in enumerate([0,0, 1,0, 2,0, 1,2, 2,2]):
            games[i].update(ticks=600 if i < 8 else 601,
                            won=[v != 1 and int(j == i % 2) == v//2 for j in range(2)])
        r = d.summarize(self.rows, games)
        self.assertEqual(r['pair_counts'], [1,1,740,1,1])
        self.assertEqual(r['pooled']['through_600'], dict(starts=1488, wins=2, losses=4, draws=1480))

    def test_t5_on_equal_weight_units(self):
        result = d.summarize(self.rows, fixtures([0, 100, 100, 100, 100, 100]))
        self.assertEqual([u['seed'] for u in result['units']], list(SEEDS))
        self.assertEqual([u['games'] for u in result['units']], [248]*6)
        self.assertEqual([u['wins'] for u in result['units']], [0]+[100]*5)
        p = result['primary']
        self.assertEqual((p['df'], p['positive_units']), (5, 5))
        diff = 100/496
        self.assertAlmostEqual(p['unit_sd'], diff/math.sqrt(6))
        self.assertAlmostEqual(p['points'], .5 + diff*5/6)
        self.assertAlmostEqual(p['points'], result['pooled']['points'])
        self.assertAlmostEqual(p['lower95'], .5 + diff*(5-2.570581835636305)/6)
        self.assertAlmostEqual(p['upper95'], .5 + diff*(5+2.570581835636305)/6)
        self.assertTrue(result['positive_signal'])
        self.assertFalse(result['promotion'])
        self.assertEqual(json.loads(d.canonical(result)), result)

    def test_thresholds_independent(self):
        for wins, lower, five, signal in [([0]*6, False, False, False),
                                         ([248]*6, True, True, True),
                                         ([0,0,100,100,100,100], True, False, False),
                                         ([1,1,1,1,1,248], False, True, False)]:
            with self.subTest(wins=wins):
                result = d.summarize(self.rows, fixtures(wins))
                self.assertEqual(result['checks']['lower95_positive'], lower)
                self.assertEqual(result['checks']['five_positive'], five)
                self.assertEqual(result['positive_signal'], signal)

    def test_late_guards_distinct_inclusive(self):
        for ticks, sd, sd_ok, cutoff_ok in [(6960, None, True, False), (6959, 6959, False, True),
                                            (6962, 6962, False, False), (6959, None, True, True)]:
            with self.subTest(ticks=ticks, sd=sd):
                games = fixtures([248]*6)
                for g in games:
                    g.update(ticks=ticks, sd_tick=sd)
                result = d.summarize(self.rows, games)
                self.assertEqual(result['pooled']['sd_draw'], 1 if sd_ok else .5)
                self.assertEqual(result['pooled']['cutoff_draw'], 1 if cutoff_ok else .5)
                self.assertEqual(result['positive_signal'], sd_ok and cutoff_ok)

    def test_overflow_loss_counts_games_not_warnings(self):
        games = copy.deepcopy(self.draws)
        games[0].update(won=[True, False], overflow_lines=2, max_first_overflow=51)
        games[1].update(won=[True, False], overflow_lines=1, max_first_overflow=3)
        games[2].update(overflow_lines=1, max_first_overflow=0)
        result = d.summarize(self.rows, games)
        for bucket in (result['pooled'], result['units'][0]):
            self.assertEqual((bucket['overflow_games'], bucket['overflow_lines']), (3, 4))
            self.assertEqual(bucket['max_first_overflow'], 51)
            self.assertEqual(bucket['points'], .5)
            self.assertAlmostEqual(bucket['overflow_loss'], .5 - 1.5/bucket['games'])
        self.assertEqual(result['seats'][0]['overflow_games'], 2)
        self.assertIsNone(result['units'][1]['max_first_overflow'])
        games = fixtures([248]*6)
        for g in games:
            g.update(overflow_lines=1, max_first_overflow=50)
        result = d.summarize(self.rows, games)
        self.assertTrue(result['positive_signal'])  # descriptive bound, not a fifth gate
        self.assertEqual(result['pooled']['overflow_loss'], 0)

    def test_assignment_and_coverage_strict(self):
        rows = self.rows
        for bad in (rows[:-1], d.schedule(True), tuple(rows), rows[::-1], [rows[1], *rows[1:]],
                    [dict(rows[0], extra=0), *rows[1:]], [dict(rows[0], seat=False), *rows[1:]],
                    [dict(rows[0], kits=[(20,31,2), [20,31,2]]), *rows[1:]],
                    [dict(rows[0], kits=[[20.,31,2], [20,31,2]]), *rows[1:]]):
            with self.assertRaises(ValueError):
                d.summarize(bad, self.draws)
        for games in (self.draws[:-1], self.draws + self.draws[:1], tuple(self.draws)):
            with self.assertRaises(ValueError):
                d.summarize(rows, games)

    def test_game_fields_strict(self):
        original = self.draws[-1]
        bad = [None, {k:v for k,v in original.items() if k != 'overflow_lines'}]
        for key, values in dict(extra=[0], ticks=[True, 0, -1, 100.0, 10801, 10800],
                                timeout=[0, True], sd_tick=[False, -1, 101, 1.5],
                                won=[[0,1], (True,False), [], [True]*3, None],
                                trace=['F'*64, 'a'*63, 'z'*64, 'a'*64+'\n', None],
                                overflow_lines=[False, -1, 1.0, 1], max_first_overflow=[0, False]).items():
            bad.extend(dict(original, **{key:v}) for v in values)
        bad.extend(dict(original, overflow_lines=1, max_first_overflow=v) for v in (False, -1, .5))
        for g in bad:
            with self.subTest(game=g), self.assertRaisesRegex(ValueError, 'game 1487'):
                d.summarize(self.rows, [*self.draws[:-1], g])


if __name__ == '__main__':
    unittest.main()
