"""Teacher assignment checks on synthetic KC11 worlds."""
import unittest
from unittest.mock import patch
import kc11_score
import kc11_teachers as t
from test_check_kc11_score import synthetic


def ordinary_wins_other():
    for family,pilot,rival,rows in synthetic():
        if pilot=='ordinary' and family=='other':
            rows = [dict(row,outcome='a',ticks=600) for row in rows]
        yield family,pilot,rival,rows


class Teachers(unittest.TestCase):
    def test_equal_weight_and_pairing(self):
        score = kc11_score.score(synthetic())
        report = t.summarize(synthetic(),score)
        self.assertEqual(report['qualified_assignment'],'roll_bow')
        for name,cases in report['groups'].items():
            self.assertEqual(len(cases),4)
            row = cases['roll_bow']
            self.assertEqual(row['games'],15872 if name=='all' else 7936)
            self.assertEqual(row['wins'],11904 if name=='all' else 5952)
            self.assertAlmostEqual(row['terminal']['score_pct'],250/3)
            value,width = row['terminal']['minus_pp']['mixed']
            self.assertAlmostEqual(value,50/3)
            self.assertAlmostEqual(width,0,places=12)
            self.assertAlmostEqual(row['late_as_draw']['minus_pp']['mixed'][0],25/3)
            self.assertGreater(row['late_as_draw']['minus_pp']['mixed'][1],0)
            self.assertEqual(cases['mixed_mixed']['terminal']['minus_pp']['mixed'],[0,0])

    def test_ordinary_contribution(self):
        score = kc11_score.score(ordinary_wins_other())
        cases = t.summarize(ordinary_wins_other(),score)['groups']['all']
        for case in cases.values():
            self.assertAlmostEqual(case['terminal']['vs_mixed_contributions_pp']['other'][0],50/3)
        self.assertAlmostEqual(cases['roll_bow']['terminal']['score_pct'],100)
        with patch.dict(score,teachers=dict(roll=False,bow=False)),self.assertRaises(AssertionError):
            t.summarize(ordinary_wins_other(),score)


if __name__=='__main__':
    unittest.main()
