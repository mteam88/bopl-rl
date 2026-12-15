"""KC16 synthetic timing, paired map widths and primary plus direct failures."""
from copy import deepcopy
from math import sqrt
import unittest
from unittest.mock import patch

import numpy as np

import kc16_phases as phases
from kc16_score import score
from test_check_kc14_score import synthetic as original


def synthetic():
    # Reuse the unequal-rival and boundary-tick fixture with KC16 roles.
    roles = dict(mixed='standard', coverage='mixed', oldblend='previous', coverblend='stdblend')
    for family, actor, rival, rows in original():
        yield family, roles.get(actor, actor), rival, rows


class Phases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.score = score(synthetic())
        cls.report = phases.summarize(synthetic(), cls.score)

    def test_boundaries_and_weights(self):
        groups = self.report['phases_pp']
        self.assertEqual(len(groups), 28)
        for label, n in [('roll/random', 4464), ('roll/counter', 1488), ('bow/order5', 992),
                         ('overall', 15872), ('overall/dc', 7936), ('brawl/all', 11904)]:
            self.assertEqual(groups[label]['games'], n)
        self.assertEqual(groups['brawl/order0'], groups['brawl'])
        delta = groups['roll/random']['mixed_minus']['standard']
        for key, value in [('through600', 100/3), ('601to6959', 0), ('from6960', -50/3), ('total', 50/3)]:
            np.testing.assert_allclose(delta[key], [value, 0], atol=1e-12)
        for label in ('overall', 'overall/dc', 'overall/k2'):
            group = groups[label]
            self.assertAlmostEqual(group['mixed_minus']['standard']['total'][0], 50/12)
            self.assertAlmostEqual(group['standard_minus']['stdblend']['total'][0], 100/3)
        # Prior wins on half the maps at 601 and loses on half at 6959.
        for label, value in [('roll/random', -25), ('roll/counter', 25)]:
            x = groups[label]['standard_minus']['prior']
            np.testing.assert_allclose(x['601to6959'], [value, 1.96*25/sqrt(123)])
            self.assertEqual(x['total'], x['601to6959'])

    def test_primary_only_failure(self):
        changed = deepcopy(self.score)
        self.assertEqual(self.report['failures'], dict(primary=[], mixed=[]))
        changed.update(primary=False, passed=dict(mixed=False), nominee=None)
        changed['groups']['overall']['mixed']['minus_pp']['standard'] = [1., 1.]
        result = phases.failures(changed)
        self.assertEqual(result['mixed'], [])
        self.assertEqual([r['ref'] for r in result['primary']], ['standard'])

    def test_all_failures(self):
        changed = deepcopy(self.score)
        changed.update(primary=False, passed=dict(mixed=False), nominee=None)
        for group in changed['groups'].values():
            for ref in group['mixed']['minus_pp']:
                group['mixed']['minus_pp'][ref] = [-3., 0.]
        result = phases.failures(changed)
        self.assertEqual([r['label'] for r in result['primary']], ['overall', 'overall/dc', 'overall/k2'])
        self.assertEqual(len(result['mixed']), 21)
        self.assertEqual({r['ref'] for r in result['mixed']},
                         {'ordinary', 'kc05', 'blend', 'prior', 'previous', 'student', 'pair', 'founder'})
        with patch.dict(changed, nominee='standard'), self.assertRaises(AssertionError):
            phases.failures(changed)

    def test_thresholds_and_retention(self):
        changed = deepcopy(self.score)
        group = changed['groups']
        group['overall']['mixed']['minus_pp'].update(standard=[1., .9], ordinary=[3., 2.9], previous=[0., 0.])
        group['other']['mixed']['minus_pp']['founder'] = [-2., 3.]
        group['brawl/all']['mixed']['minus_pp']['ordinary'] = [-2.01, 1.]
        changed.update(passed=dict(mixed=False), nominee=None)
        result = phases.failures(changed)
        self.assertEqual(result['primary'], [])
        self.assertEqual([r['ref'] for r in result['mixed']], ['previous', 'ordinary'])

    def test_score_disagreement(self):
        row = self.score['groups']['roll/random']['standard']
        with patch.dict(row, late_as_draw=0.), self.assertRaises(AssertionError):
            phases.summarize(synthetic(), self.score)
        with patch.dict(row['late_minus_pp'], mixed=[0., 0.]), self.assertRaises(AssertionError):
            phases.summarize(synthetic(), self.score)


if __name__ == '__main__':
    unittest.main()
