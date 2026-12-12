"""CPU-only invented outcomes. No game libraries, policy weights, or run outputs."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import score as s


def synthetic(mode, outcome=lambda *args: (.5, 6959)):
    if mode == 'gate':
        specs = (['gate'], [0], [0], range(16), ['base', 'r12881', 'r13137'])
    else:
        specs = (['target', 'broad'], range(41017, 43065, 256), [0, 1], range(4), ['w4', 's3', 'ordinary', 'base'])
    for p, seed, opp, b, arm, m, seat in product(*specs, range(124), [0, 1]):
        score, ticks = outcome(p, seed, opp, arm, m)
        yield dict(panel=p, seed=seed, opp=opp, block=b, arm=arm, map=m, seat=seat,
                   fixture=f'{p}:{seed}:{opp}:{b}:{m}', score=score, ticks=ticks,
                   sudden_death=ticks >= 6960, timeout=ticks == 10800)


class TestScore(unittest.TestCase):
    def test_gate_pools_before_map_interval(self):
        def gate(_, seed, opp, arm, m):
            win = arm == 'r13137' or (arm == 'r12881' and m < 62)
            return (1 if win else .5), 6959

        with TemporaryDirectory() as temp:
            path = Path(temp)/'synthetic.jsonl'
            data = b''.join(json.dumps(row).encode()+b'\n' for row in reversed(list(synthetic('gate', gate))))
            path.write_bytes(data)
            r = s.load('gate', path)
            self.assertEqual(r['sha256'], sha256(data).hexdigest())
            self.assertTrue(r['advance'])
            self.assertEqual(r['games'], 11904)
            z = r['contrasts']['responders_minus_base']['score']
            self.assertEqual(z['paired_deltas'], [.5]*62 + [.25]*62)
            self.assertAlmostEqual(z['lower95'], .375 - 1.6573363970*.125/(123**.5))
            path.write_text('{"arm":"base","arm":"base"}\n')
            with self.assertRaisesRegex(ValueError, 'duplicate JSON field'):
                s.load('gate', path)

    def test_gate_cannot_cherry_pick_or_win_only_late(self):
        def gate(_, seed, opp, arm, m):
            return (1, 6960) if arm == 'r13137' else (.5, 6959)

        r = s.score('gate', synthetic('gate', gate))
        self.assertFalse(r['advance'])
        self.assertEqual({k for k, v in r['checks'].items() if not v}, {'both_positive', 'late_as_draw_positive'})
        self.assertEqual(r['panels']['gate']['r13137']['late'], 3968)
        self.assertEqual(r['panels']['gate']['base']['late'], 0)

    def test_advances_with_seed_intervals(self):
        def pilot(p, seed, opp, arm, m):
            win = arm == 'w4' and p == 'target' and m < (62 if seed < 42041 else 31)
            return (1 if win else .5), 1000

        r = s.score('eval', synthetic('eval', pilot))
        self.assertTrue(r['advance'])
        self.assertEqual(r['games'], 126976)
        self.assertEqual(r['panels']['target']['w4']['wins'], 5952)
        self.assertEqual(r['panels']['broad']['s3']['draws'], 15872)
        for a in ('ordinary', 's3', 'base'):
            z = r['contrasts']['target_w4_minus_'+a]['score']
            self.assertEqual(z['paired_deltas'], [.25]*4 + [.125]*4)
            self.assertAlmostEqual(z['lower95'], .1875 - 1.8945786051*.0625/(7**.5))
            self.assertEqual(z['sign_flip_p'], 1/256)

    def test_stall_replication_and_base_veto(self):
        def pilot(p, seed, opp, arm, m):
            if arm == 'base':
                return (1 if p == 'broad' or opp == 0 else .5), 6000
            if arm == 'w4':
                if p == 'target':
                    return (1 if opp == 0 else .5), 6960
                if m < 3:
                    return .5, 10800
            return .5, 6959

        r = s.score('eval', synthetic('eval', pilot))
        self.assertFalse(r['advance'])
        expected = {'target_w4_minus_base_diagnostic', 'broad_w4_minus_base_diagnostic'}
        for a in ('ordinary', 's3'):
            expected.update('target_w4_minus_'+a+suffix for suffix in ('_late', '_late_as_draw_positive', '_both_positive'))
            expected.add('broad_w4_minus_'+a+'_timeout')
        self.assertEqual({k for k, v in r['checks'].items() if not v}, expected)
        self.assertEqual(r['panels']['broad']['w4']['timeouts'], 384)

    def test_seed_uncertainty_not_pooled_leg_precision(self):
        def pilot(p, seed, opp, arm, m):
            if arm == 'w4':
                if p == 'broad':
                    return int(seed < 42041), 5000
                if seed == 41017:
                    return 1, 5000
            return .5, 5000

        r = s.score('eval', synthetic('eval', pilot))
        self.assertFalse(r['advance'])
        self.assertTrue(r['checks']['target_w4_minus_s3_lift_3pp'])
        self.assertFalse(r['checks']['target_w4_minus_s3_positive_lower'])
        self.assertFalse(r['checks']['broad_w4_minus_ordinary_noninferior'])
        self.assertEqual(r['contrasts']['target_w4_minus_s3']['score']['sign_flip_p'], .5)

    def test_roundoff_cannot_turn_pooled_tie_positive(self):
        # Differences of separately rounded seed rates can average +2.8e-17.
        def pilot(p, seed, opp, arm, m):
            if arm == 'base' and p == 'target' and m < 16 and opp == 0:
                return int(seed >= 42041), 3000
            return .5, 3000

        r = s.score('eval', synthetic('eval', pilot))
        self.assertFalse(r['checks']['target_w4_minus_base_diagnostic'])
        self.assertEqual(r['contrasts']['target_w4_minus_base']['score']['delta'], 0)
        json.dumps(r, allow_nan=False)

    def test_fail_closed(self):
        rows = list(synthetic('gate'))
        bad = [rows[0], rows[0]]
        with self.assertRaisesRegex(ValueError, 'duplicate arm/seat'):
            s.score('gate', bad)
        with self.assertRaisesRegex(ValueError, 'incomplete panel'):
            s.score('gate', rows[:-1])
        with self.assertRaisesRegex(ValueError, 'fixture reused'):
            s.score('gate', [rows[0], dict(rows[0], block=1)])
        with self.assertRaisesRegex(ValueError, 'fixture mismatch'):
            s.score('gate', [dict(rows[0], fixture='not-paired'), *rows[1:]])
        for change in (dict(map=True), dict(seat=0.), dict(score=False), dict(score=.1), dict(extra=0),
                       dict(opp=1), dict(seed=41017), dict(fixture=''), dict(arm='w4'), dict(block=16),
                       dict(ticks=0), dict(ticks=10801), dict(ticks=6960), dict(timeout=0),
                       dict(timeout=True), dict(ticks=10800, sudden_death=True),
                       dict(ticks=10800, sudden_death=True, timeout=True, score=1)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'row 1'):
                s.score('gate', [dict(rows[0], **change)])


if __name__ == '__main__':
    unittest.main()
