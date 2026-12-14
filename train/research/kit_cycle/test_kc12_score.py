"""Exercise KC12 exact thresholds, nomination and pairing on invented evidence."""
from copy import deepcopy
import unittest

import numpy as np

from check_kc09 import compare
import check_kc12_score as check
import kc12_score as s
from test_check_kc12_score import synthetic


def boundary():
    cells = {}
    def put(label, **values):
        raw = np.zeros((len(s.PILOTS), s.MAPS), dtype=np.int64)
        for name, value in values.items():
            raw[s.PILOTS.index(name)] = value
        cells[label] = raw, raw, 100
    for suffix in ('', '/dc', '/k2'):
        put('overall' + suffix, mixed=6, targeted=7, targetblend=1, pair=5, prior=5, student=5)
        put('bow' + suffix + '/last', targeted=4)
    put('roll', mixed=4, targeted=0)
    put('bow/first', mixed=4, targeted=0)
    put('bow')
    for family in ('other', 'brawl', 'brawl/all'):
        put(family, mixed=-4, targeted=-4)
    return cells


class Score(unittest.TestCase):
    def test_complete(self):
        result = s.score(synthetic())
        compare(result, check.reconstruct(synthetic()))
        self.assertEqual(result['nominee'], 'targeted')
        self.assertEqual(sum(r['games'] for k in ('overall', 'brawl/all')
                             for r in result['groups'][k].values()), 305536)

    def test_boundary(self):
        cells = boundary()
        self.assertEqual(s.gates(cells), dict(allocation=True, passed=dict(mixed=True, targeted=True),
                                               nominee='targeted'))
        noisy = np.tile([90, -90], 62)
        for label, actor, value, allocation, mixed, targeted, nominee in [
            ('overall', 'blend', 1, True, False, True, 'targeted'),
            ('overall', 'targetblend', 2, True, True, False, 'mixed'),
            ('overall/k2', 'kc05', 7, True, False, False, None),
            ('overall/dc', 'ordinary', 6, True, False, True, 'targeted'),
            ('overall', 'pair', 7, True, False, False, None),
            ('overall', 'prior', 6, True, False, True, 'targeted'),
            ('bow', 'founder', 1, True, False, False, None),
            ('brawl/all', 'ordinary', 1, True, False, False, None),
            ('brawl', 'founder', 1, True, False, False, None),
            ('other', 'mixed', -5, True, False, True, 'targeted'),
            ('overall', 'ordinary', noisy, True, False, False, None),
            ('bow/last', 'mixed', noisy, False, True, True, 'mixed'),
            ('bow/last', 'targeted', 3, False, True, True, 'mixed'),
            ('bow/k2/last', 'mixed', 4, False, True, True, 'mixed'),
            ('bow/dc/last', 'mixed', 5, False, True, True, 'mixed'),
            ('bow/first', 'mixed', 5, False, True, True, 'mixed'),
            ('roll', 'mixed', 5, False, True, True, 'mixed'),
            ('overall', 'mixed', 7, False, True, True, 'mixed')]:
            with self.subTest(label=label, actor=actor):
                copy = deepcopy(cells)
                copy[label][0][s.PILOTS.index(actor)] = value
                self.assertEqual(s.gates(copy), dict(allocation=allocation, nominee=nominee,
                                                      passed=dict(mixed=mixed, targeted=targeted)))

    def test_invalid(self):
        batch = next(synthetic())
        for stream, message in [([batch], 'coverage'), ([batch, batch], 'duplicate')]:
            with self.assertRaisesRegex(ValueError, message):
                s.score(stream)


if __name__ == '__main__':
    unittest.main()
