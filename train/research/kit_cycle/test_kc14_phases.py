"""KC14 synthetic phase attribution, both Roll interactions and all gate failures."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

import kc14_phases as phases
import kc14_score
from test_check_kc14_score import synthetic


class PhaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.score = kc14_score.score(synthetic())
        cls.report = phases.summarize(synthetic(), cls.score)

    def test_boundaries(self):
        groups = self.report['phases_pp']
        self.assertEqual(groups['roll/random']['games'], 4464)
        self.assertEqual(groups['roll/counter']['games'], 1488)
        self.assertEqual(groups['roll/order5']['games'], 992)
        self.assertEqual(groups['brawl/order0'], groups['brawl'])
        delta = groups['roll/random']['coverage_minus']['mixed']
        for k, v in [('through600', 100/3), ('601to6959', 0), ('from6960', -50/3), ('total', 50/3)]:
            np.testing.assert_allclose(delta[k], [v, 0], atol=1e-12)
        self.assertEqual(delta, self.report['interactions_pp']['coverage'])
        self.assertEqual(self.report['interactions_pp']['prior']['601to6959'], [50., 0.])
        for k in ('overall','overall/dc','overall/k2'):
            self.assertAlmostEqual(groups[k]['mixed_minus']['ordinary']['total'][0], 100/3)

    def test_all_failures(self):
        score = deepcopy(self.score)
        self.assertFalse(any(self.report['failures'].values()))
        score['groups']['overall']['mixed']['minus_pp']['ordinary'] = [3., 3.]
        score['groups']['other']['mixed']['minus_pp']['founder'] = [-2.1, 0.]
        score['passed']['mixed'] = score['allocation'] = False
        score['rival_random_pp']['k2'] = [0., 0.]
        failures = phases.failures(score)
        self.assertEqual([r['ref'] for r in failures['mixed']], ['ordinary', 'founder'])
        self.assertEqual([r['label'] for r in failures['allocation']], ['roll/random/k2'])

    def test_score_disagreement(self):
        with patch.dict(self.score['interactions'], prior=[0.,0.]), self.assertRaises(AssertionError):
            phases.summarize(synthetic(), self.score)
        row = self.score['groups']['roll/random']['coverage']
        with patch.dict(row, late_as_draw=0.), self.assertRaises(AssertionError):
            phases.summarize(synthetic(), self.score)


if __name__ == '__main__':
    unittest.main()
