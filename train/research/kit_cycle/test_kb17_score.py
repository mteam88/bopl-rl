"""KB17 synthetic full panels only. No models, simulator or study outcomes."""
from itertools import product
import random
import unittest

from check_kb04 import compare
import check_kb17_score as audit
import kb17_metrics as candidate


def panel():
    for b, m, side, pilot, condition in product(range(4), range(124), (0, 1),
                                                audit.PILOTS, audit.CONDITIONS):
        yield dict(block=b, map=m, side=side, pilot=pilot, condition=condition,
                   rival=('dc', 'r2')[b % 2], ticks=10800, outcome='draw')


class Score(unittest.TestCase):
    def crosscheck(self, rows):
        expected = audit.reconstruct(iter(rows))
        compare(candidate.score(reversed(rows)), expected)
        return expected

    def test_randomized(self):
        for seed in (7, 8, 17, 124):
            rng = random.Random(seed)
            rows = list(panel())
            for row in rows:
                row['ticks'] = rng.choice((1, 600, 601, 6959, 6960, 10799, 10800))
                if row['ticks'] < 10800:
                    row['outcome'] = rng.choice(('a', 'b', 'draw'))
            rng.shuffle(rows)
            self.crosscheck(rows)

    def test_boundaries_and_covariance(self):
        rows = list(panel())
        for row in rows:
            if row['pilot'].startswith('ordinary'):
                continue
            first = (row['map'] < 62) == (row['pilot'] == 'mixed7')
            if row['condition'] == 'supported':
                row.update(outcome='a', ticks=600 if first else 601)
            elif first:
                row.update(outcome='a', ticks=6959)
            else:
                row.update(outcome='b', ticks=6960)
        result = self.crosscheck(rows)
        self.assertTrue(result['prioritize'])
        g = result['groups']
        self.assertEqual(g['all']['starts'], 992)
        self.assertEqual(g['block1']['raw']['missing']['ordinary8'],
                         dict(wins=0, losses=0, draws=496, timeouts=496, score_pct=50))
        for cell in g.values():
            self.assertEqual(cell['change_pp']['ordinary8'], [0, 0])
            self.assertEqual(cell['change_pp']['mixed7'][0], -50)
            effects = cell['effects_pp']
            self.assertEqual(effects['mean'], dict(supported=[50, 0], missing=[0, 0],
                                                   interaction=[-50, 0], early=[-25, 0], late_draw=[-25, 0]))
            for pair in ('ks07', 'ks08'):
                self.assertAlmostEqual(effects[pair]['interaction'][1], 98/123**.5)

    def test_strict_signs_and_uncertainty(self):
        for key, value in [('pilot', 'mixed7'), ('rival', 'dc'), ('map', 0)]:
            rows = list(panel())
            for row in rows:
                if row[key] == value and row['pilot'].startswith('mixed') and row['condition'] == 'missing':
                    row.update(outcome='b', ticks=600)
            result = self.crosscheck(rows)
            self.assertFalse(result['prioritize'])
            x, w = result['groups']['all']['effects_pp']['mean']['interaction']
            self.assertLess(x, 0)
            self.assertEqual(x + w < 0, key != 'map')

    def test_rejection(self):
        rows = list(panel())
        for invalid in (rows[:-1], [rows[0], rows[0], *rows[2:]]):
            with self.assertRaises(AssertionError):
                audit.reconstruct(invalid)
            with self.assertRaises(ValueError):
                candidate.score(invalid)
        for change in (dict(map=124), dict(block=4), dict(rival='r2'), dict(side=2), dict(pilot='other'),
                       dict(ticks=0), dict(ticks=0.5), dict(side=True), dict(ticks=10801), dict(outcome='a'), dict(condition='bad'),
                       dict(ticks=1, outcome='bad')):
            invalid = [dict(rows[0], **change), *rows[1:]]
            with self.assertRaises(AssertionError):
                audit.reconstruct(invalid)
            with self.assertRaises((ValueError, KeyError)):
                candidate.score(invalid)


if __name__ == '__main__':
    unittest.main()
