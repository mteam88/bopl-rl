"""Uneven rival counts, paired map covariance and official score reconciliation."""
from math import sqrt
import unittest
from unittest.mock import patch

import numpy as np

from kc16_transfer import summarize
from test_kc16_phases import score, synthetic


class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = score(synthetic())['groups']
        cls.results = summarize(synthetic(), cls.ref)

    def test_rival(self):
        for name in ('dc', 'k2'):
            group = self.results[name]
            self.assertEqual(group['counts']['roll/counter'], dict(starts=744, maps=62))
            self.assertEqual(group['counts']['roll/random'], dict(starts=2232, maps=124))
            # Half the maps win 24 and half lose 12 vs a drawing control.
            delta = group['effects_pp']['roll/random']['mixed-standard']
            np.testing.assert_allclose(delta, [50/3, 1.96*(400/9)/sqrt(123)])

    def test_map_pairing(self):
        e = self.results['all']['effects_pp']
        np.testing.assert_allclose(e['without_counters']['mixed-standard'], [50/9, 0], atol=1e-12)
        np.testing.assert_allclose(e['shift']['mixed-standard'], [50/36, 0], atol=1e-12)
        np.testing.assert_allclose(e['roll/gap']['mixed-prior'], [100/3, 0], atol=1e-12)
        self.assertEqual(e['targets/gap']['standard-stdblend'], [0, 0])

    def test_corrupt_reference(self):
        with patch.dict(self.ref['overall/dc']['mixed']['minus_pp'], standard=[0, 0]):
            with self.assertRaises(AssertionError):
                summarize(synthetic(), self.ref)


if __name__ == '__main__':
    unittest.main()
