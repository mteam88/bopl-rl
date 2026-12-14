"""Exercise KC14 exact thresholds, nomination and pairing on invented evidence."""
from copy import deepcopy
import unittest

import numpy as np

from check_kc09 import compare
import check_kc14_score as check
import kc14_score as s
from test_check_kc14_score import synthetic


def boundary():
    cells = {}
    def put(label, **values):
        raw = np.zeros((len(s.PILOTS), s.MAPS), dtype=np.int64)
        for name, value in values.items():
            raw[s.PILOTS.index(name)] = value
        cells[label] = raw, raw, 100
    for suffix in ('', '/dc', '/k2'):
        put('overall' + suffix, mixed=6, coverage=7, coverblend=1, pair=5, prior=5, student=5)
    put('roll/random', coverage=4)
    put('roll/counter', mixed=4, coverage=0)
    put('bow', mixed=4, coverage=0)
    put('roll')
    for family in ('other', 'brawl', 'brawl/all'):
        put(family, mixed=-4, coverage=-4)
    return cells


class Score(unittest.TestCase):
    def test_complete(self):
        result = s.score(synthetic())
        compare(result, check.reconstruct(synthetic()))
        self.assertEqual(result['nominee'], 'coverage')
        self.assertEqual(sum(r['games'] for k in ('overall', 'brawl/all')
                             for r in result['groups'][k].values()), 305536)

    def test_boundary(self):
        rivals = dict(dc=[1.,0.], k2=[1.,0.])
        cells = boundary()
        for name in rivals:
            bad = dict(rivals, **{name:[0., 0.]})
            self.assertEqual(s.gates(cells,bad)['nominee'], 'mixed')
        self.assertEqual(s.gates(cells,rivals), dict(rival_random_pp=rivals, allocation=True, passed=dict(mixed=True, coverage=True),
                                               nominee='coverage'))
        noisy = np.tile([90, -90], 62)
        for label, actor, value, allocation, mixed, coverage, nominee in [
            ('overall', 'blend', 1, True, False, True, 'coverage'),
            ('overall', 'coverblend', 2, True, True, False, 'mixed'),
            ('overall/k2', 'kc05', 7, True, False, False, None),
            ('overall/dc', 'ordinary', 6, True, False, True, 'coverage'),
            ('overall', 'pair', 7, True, False, False, None),
            ('overall', 'prior', 6, True, False, True, 'coverage'),
            ('roll', 'founder', 1, True, False, False, None),
            ('brawl/all', 'ordinary', 1, True, False, False, None),
            ('brawl', 'founder', 1, True, False, False, None),
            ('other', 'mixed', -5, True, False, True, 'coverage'),
            ('overall', 'ordinary', noisy, True, False, False, None),
            ('roll/random', 'mixed', noisy, False, True, True, 'mixed'),
            ('roll/random', 'coverage', 3, False, True, True, 'mixed'),
            ('roll/counter', 'mixed', 5, False, True, True, 'mixed'),
            ('bow', 'mixed', 5, False, True, True, 'mixed'),
            ('overall', 'mixed', 7, False, True, True, 'mixed')]:
            with self.subTest(label=label, actor=actor):
                copy = deepcopy(cells)
                copy[label][0][s.PILOTS.index(actor)] = value
                self.assertEqual(s.gates(copy,rivals), dict(rival_random_pp=rivals, allocation=allocation, nominee=nominee,
                                                      passed=dict(mixed=mixed, coverage=coverage)))

    def test_rival_sign(self):
        counts = np.tile([12,24], 62)
        delta = np.tile([24,-36], 62)
        self.assertEqual((50*delta/counts).mean(), 12.5)
        self.assertAlmostEqual(s.pooled(counts, delta)[0], -50/3)
        with self.assertRaisesRegex(ValueError,'support'):
            s.pooled(counts+1, delta)

    def test_invalid(self):
        original = s.previous.PILOTS
        batch = next(synthetic())
        for stream, message in [([batch], 'coverage'), ([batch, batch], 'duplicate')]:
            with self.assertRaisesRegex(ValueError, message):
                s.score(stream)
            self.assertIs(s.previous.PILOTS, original)


if __name__ == '__main__':
    unittest.main()
