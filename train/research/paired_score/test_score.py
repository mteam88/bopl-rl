"""Synthetic full-size panels only; never import or inspect run results."""
import json
import math
import unittest

if __package__:
    from . import score
else:
    import score

f = score.fixture


def synthetic(gain=lambda seed, opponent, track: 10):
    rows = {}
    for seed in f.SEEDS:
        for name, _, kw in f.cells(seed):
            opp, track = name.split('_', 1)
            tasks = f.schedule(kw)
            for arm in ('A', 'B'):
                wins = 100 + (gain(seed, opp, track) if arm == 'B' else 0)
                rows[arm, seed, name] = [dict(task, seed_base=kw['seed_base'], ticks=6959,
                    outcome='a' if i < wins else 'b', draw_kind=None, behavior={'engage_s': None})
                    for i, task in enumerate(tasks)]
    return rows


class TestScore(unittest.TestCase):
    def test_success_and_reversal(self):
        rows = synthetic(lambda s, o, t: 5 + f.SEEDS.index(s))
        report = score.analyze(rows)
        json.dumps(report, allow_nan=False)
        self.assertTrue(report['advance'])
        self.assertEqual(report['overall']['A']['games'], 17856)
        self.assertEqual(report['overall']['A']['wins'], 7200)
        self.assertIsNone(report['overall']['A']['mean_engage_s'])
        p = report['primary']
        self.assertEqual(p['seed_deltas'], {str(s): (5+i)/248 for i, s in enumerate(f.SEEDS)})
        self.assertEqual((p['df'], p['extreme'], p['permutations'], p['p_two_sided']), (5, 2, 64, 1/32))
        self.assertAlmostEqual(p['delta'], 7.5/248)
        for i, sign in enumerate((-1, 1)):
            self.assertAlmostEqual(p['ci95'][i], (7.5+sign*2.570581836*math.sqrt(3.5/6))/248)
        reverse = score.analyze({('A' if a == 'B' else 'B', s, t): r for (a,s,t), r in rows.items()})
        self.assertFalse(reverse['advance'])
        self.assertEqual(reverse['primary']['delta'], -p['delta'])
        self.assertEqual(reverse['primary']['p_two_sided'], p['p_two_sided'])

    def test_weights_and_draws(self):
        rows = synthetic()
        for (a, s, name), block in rows.items():
            track = name.split('_', 1)[1]
            for row in block:
                row['outcome'] = 'b'
                if a == 'B' and track == 'external_a':
                    row.update(outcome='a', behavior={'engage_s': 6})
                if a == 'B' and track == 'external_b':
                    row.update(outcome='draw', draw_kind='both-dead')
                if a == 'B' and track == 'iid':
                    row.update(behavior={'engage_s': 3})
        r = score.analyze(rows)
        b = r['overall']['B']
        self.assertEqual((b['wins'], b['losses'], b['draws']), (4464, 8928, 4464))
        self.assertEqual((b['engagement'], b['mean_engage_s']), (.5, 4.))
        self.assertEqual(r['by_track']['external']['delta'], .75)
        self.assertEqual(r['by_external_role']['external_b']['delta'], .5)
        self.assertEqual(r['primary']['ci95'], [.25, .25])  # not naive .375
        self.assertTrue(r['primary']['zero_variance'])

    def test_exact_sign_flips_and_small_effect(self):
        for gains, p, failed in [([0]*6, 1, 'interval'), ([4]*6, 2/64, 'effect'),
                                 ([0]+[12]*5, 4/64, 'sign_flip'),
                                 ([-1]+[12]*5, 4/64, 'sign_flip'),
                                 ([1]*5+[100], 2/64, 'interval')]:
            with self.subTest(gains=gains):
                r = score.analyze(synthetic(lambda s,o,t: gains[f.SEEDS.index(s)]))
                self.assertFalse(r['advance'])
                self.assertFalse(r['gates'][failed])
                self.assertEqual(r['primary']['p_two_sided'], p)

    def test_breadth_floors(self):
        for gate, gain in [('tracks', lambda s,o,t: -8 if t == 'same' else 20),
                           ('roles', lambda s,o,t: -8 if t == 'external_b' else 20),
                           ('opponents', lambda s,o,t: -8 if o == 'le1' else 20)]:
            r = score.analyze(synthetic(gain))
            self.assertEqual([k for k, ok in r['gates'].items() if not ok], [gate])
            self.assertFalse(r['advance'])

    def test_late_timeout_and_adjusted_separately(self):
        for gate in ('late', 'timeout', 'adjusted'):
            rows = synthetic()
            for (arm,s,name), block in rows.items():
                if gate == 'late' and arm == 'B':
                    for row in block[-13:]:
                        row['ticks'] = 6960
                elif gate == 'timeout':
                    for row in block[-3:]:
                        row.update(ticks=10800 if arm == 'B' else 10799, outcome='draw',
                                   draw_kind='timeout' if arm == 'B' else 'both-dead')
                elif gate == 'adjusted':
                    for row in (block[:12] if arm == 'B' else block[-12:]):
                        row['ticks'] = 6960
            r = score.analyze(rows)
            self.assertFalse(r['advance'])
            self.assertEqual([k for k, ok in r['gates'].items() if not ok], [gate])

    def test_fail_closed(self):
        rows = synthetic()
        key = next(iter(rows))
        block = rows.pop(key)
        with self.assertRaises(ValueError):
            score.analyze(rows)
        for invalid in (block[:-1], block+[block[-1]], [block[1]]+block[1:]):
            with self.assertRaises(ValueError):
                score.analyze({**rows, key: invalid})
        for change in (dict(ticks=0), dict(ticks=10800), dict(ticks=10801),
                       dict(outcome='draw', draw_kind='timeout'),
                       dict(ticks=10800, outcome='draw', draw_kind='both-dead'), dict(draw_kind='timeout'),
                       dict(outcome='unknown'), dict(behavior={'engage_s': float('nan')}),
                       dict(seed_base=1), dict(side=1), dict(map=999)):
            with self.assertRaises(ValueError):
                score.analyze({**rows, key: [dict(block[0], **change)]+block[1:]})


if __name__ == '__main__':
    unittest.main()
