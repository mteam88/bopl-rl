"""Cross-check the KC12 phase breakdown against known, artificial results."""
import unittest
from unittest.mock import patch

import kc12_phases as phases
import kc12_score
from test_check_kc12_score import synthetic


class PhaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.score = kc12_score.score(synthetic())
        cls.report = phases.summarize(synthetic(), cls.score)

    def test_boundaries(self):
        groups = self.report['phases_pp']
        self.assertEqual(groups['bow/last']['games'], 2976)
        self.assertEqual(groups['bow/last']['targeted_minus']['mixed']['from6960'][0], 18.75)
        self.assertEqual(groups['overall']['targeted_minus']['mixed']['total'][0], 3.125)
        self.assertEqual(groups['bow']['mixed_minus']['ordinary']['through600'], [25., 0.])
        self.assertEqual(groups['roll']['mixed_minus']['ordinary']['601to6959'], [50., 0.])
        for label, value in [('bow', 18.75), ('bow/dc', 25.), ('bow/k2', 12.5)]:
            row = self.report['interactions_pp'][label]
            self.assertEqual(row['prior']['601to6959'], [50., 0.])
            self.assertEqual(row['targeted']['from6960'][0], value)
            self.assertAlmostEqual(row['targeted']['from6960'][1], 1.96*value/123**.5)
            self.assertEqual(row['targeted']['through600'], [0., 0.])

    def test_score_disagreement(self):
        with patch.dict(self.score['interactions']['bow'], prior=[0., 0.]), self.assertRaises(AssertionError):
            phases.summarize(synthetic(), self.score)


if __name__ == '__main__':
    unittest.main()
