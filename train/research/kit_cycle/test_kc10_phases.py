"""Invented scores only. Never read a reserved panel."""
from copy import deepcopy
import unittest

from test_check_kc10 import synthetic
from kc10_phases import summarize
import kc10_score


class PhaseTest(unittest.TestCase):
    def test_interaction(self):
        groups = kc10_score.score(synthetic())['groups']
        out = summarize(synthetic(),groups)
        roll = out['phase_contributions_pp']['roll']['mixed_minus']['joint']
        self.assertEqual(roll['through600'],roll['total'])
        self.assertEqual(roll['total'][0],25)
        d = out['mixed_rotation_minus_pp']['ordinary']
        self.assertEqual(d['total'],[-100,0])
        self.assertEqual(d['through600'],[-50,0])
        self.assertEqual(d['from6960'],[-50,0])
        self.assertEqual(d['601to6959'],[0,0])
        self.assertEqual(out['rotation_pp']['joint']['total'],[0,0])
        bad = deepcopy(groups)
        bad['bow']['founder']['early_draws'] -= 1
        with self.assertRaises(AssertionError):
            summarize(synthetic(),bad)


if __name__=='__main__':
    unittest.main()
