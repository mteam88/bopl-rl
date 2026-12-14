"""Scores on both sides of an ordered grid, with diagonal deliberately unbalanced."""
import unittest

import combo_roles


class Roles(unittest.TestCase):
    def test_both_roles(self):
        kits = list(range(16))
        games = {p:{} for p in ('student','ordinary')}
        for pilot,rows in games.items():
            for r in ('dc','k2'):
                for i in kits:
                    for j in kits:
                        for seat in range(2):
                            # First combo wins on either side. All other off-diagonal games draw.
                            pts = 2 if i==0 or i==j else 0 if j==0 else 1
                            rows[r,i,j,seat] = (i+j,pts,100)
        results = combo_roles.summarize(games,kits)
        self.assertEqual(results[0]['wld'],[240,0,0])
        self.assertEqual(results[0]['margin'],0)
        self.assertTrue(all(x==100 for x in results[0]['actors'].values()))
        self.assertTrue(all(x['wld']==[0,16,224] for x in results[1:]))
        del games['student']['dc',0,1,1]
        with self.assertRaises(AssertionError):
            combo_roles.summarize(games,kits)


if __name__=='__main__':
    unittest.main()
