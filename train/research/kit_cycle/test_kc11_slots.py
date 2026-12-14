"""Cross the official score with a synthetic independent world generator."""
import unittest
from unittest.mock import patch

import kc11_slots as slots
import kc11_score
from test_check_kc11_score import synthetic


class Effects(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.score = kc11_score.score(synthetic())
        cls.result = slots.summarize(synthetic(),cls.score)

    def test_primary(self):
        primary = self.result['primary_pp']
        self.assertEqual(primary['total'],[25,0])
        self.assertEqual(primary['through600'],[-25,0])
        self.assertEqual(primary['from6960'][0],12.5)
        self.assertEqual(primary['601to6959'][0],37.5)
        self.assertAlmostEqual(primary['from6960'][1],1.96*12.5/123**.5)
        overall = self.result['phases_pp']['overall']
        self.assertEqual(overall['games'],15872)
        self.assertAlmostEqual(overall['mixed_minus']['ordinary']['through600'][0],50/3)

    def test_slots(self):
        effects = self.result['brawl_pp']
        self.assertEqual(len(effects),10)
        for k in ('dash0_minus_dash2','dash1_minus_dash2'):
            self.assertEqual(effects[k]['games_each'],3968)
            self.assertEqual(effects[k]['change']['mixed']['total'],[-50,0])
            self.assertEqual(effects[k]['mixed_change_minus']['ordinary']['from6960'],[-25,0])
        self.assertEqual(effects['order2_minus_order0']['change']['mixed']['total'],[-100,0])
        self.assertEqual(effects['order5_minus_order4']['change']['mixed']['total'],[0,0])
        self.assertEqual(effects['order3_minus_order1']['change']['mixed']['total'],[0,0])
        self.assertEqual(effects['order3_minus_order0']['games_each'],1984)

    def test_disagree(self):
        with patch.dict(self.score,primary_pp=[0,0]),self.assertRaises(AssertionError):
            slots.summarize(synthetic(),self.score)


if __name__=='__main__':
    unittest.main()
