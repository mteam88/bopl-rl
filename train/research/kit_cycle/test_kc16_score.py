"""KC16 exact score boundaries, corrupt assignments and full synthetic cross-check."""
from copy import deepcopy
import unittest

import numpy as np

from check_kc09 import compare
import check_kc16_score as check
import kc16_score as s
from test_check_kc16_score import synthetic


def boundary():
    cells = {}
    def put(label, **values):
        raw = np.zeros((len(s.PILOTS), s.MAPS), dtype=np.int64)
        for name, value in values.items():
            raw[s.PILOTS.index(name)] = value
        cells[label] = raw, raw, 100
    for suffix in ('', '/dc', '/k2'):
        put('overall' + suffix, mixed=6, standard=4, pair=5, prior=5, previous=5, student=5)
    for family in ('roll', 'bow'):
        put(family)
    for family in ('other', 'brawl', 'brawl/all'):
        put(family, mixed=-4)
    return cells


class Score(unittest.TestCase):
    def test_complete(self):
        result = s.score(synthetic())
        compare(result, check.reconstruct(synthetic()))
        self.assertEqual(result['nominee'], 'mixed')
        self.assertEqual(sum(r['games'] for k in ('overall', 'brawl/all')
                             for r in result['groups'][k].values()), 305536)

    def test_boundary(self):
        cells = boundary()
        self.assertEqual(s.gates(cells), dict(primary=True, passed=dict(mixed=True), nominee='mixed'))
        noisy = np.tile([90, -90], 62)
        for label, actor, value in [
            ('overall', 'standard', 5), ('overall', 'standard', noisy),
            ('overall/dc', 'standard', 6), ('overall/k2', 'standard', 6),
            ('overall', 'blend', 1), ('overall', 'ordinary', noisy), ('overall/k2', 'kc05', 6),
            ('overall/dc', 'ordinary', 6), ('overall', 'pair', 6), ('overall', 'prior', 6),
            ('overall', 'previous', 6), ('overall', 'student', 6), ('roll', 'founder', 1),
            ('bow', 'founder', 1), ('brawl/all', 'ordinary', 1), ('brawl', 'founder', 1),
            ('other', 'mixed', -5)]:
            with self.subTest(label=label, actor=actor):
                copy = deepcopy(cells)
                copy[label][0][s.PILOTS.index(actor)] = value
                self.assertEqual(s.gates(copy), dict(primary=actor!='standard',
                                                      passed=dict(mixed=False), nominee=None))

    def test_invalid(self):
        original = s.previous.PILOTS
        batch = next(synthetic())
        for stream, message in [([batch], 'coverage'), ([batch, batch], 'duplicate')]:
            with self.assertRaisesRegex(ValueError, message):
                s.score(stream)
            self.assertIs(s.previous.PILOTS, original)


if __name__ == '__main__':
    unittest.main()
