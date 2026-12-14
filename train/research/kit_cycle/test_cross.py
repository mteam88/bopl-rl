import unittest
import cross as c


class TestCross(unittest.TestCase):
    def test_paired(self):
        groups = {}
        for _,track,model,rival,kw in c.scenarios():
            rows = c.h.schedule(kw)
            if track=='swap':
                for row in rows:
                    kit = row['a_kit']
                    self.assertNotIn(kit,[k[i:]+k[:i] for k in c.r.FILM+c.r.BRAWL for i in range(3)])
            win = model=='new' and track=='exact'
            groups[rival,track,model] = [dict(x,b=rival,outcome='a' if win else 'draw',ticks=4,
                    draw_kind=None if win else 'both-dead') for x in rows]
        score = c.score(groups)
        self.assertEqual(score['relative_swap_pp']['prior'],[-50.,0.])
        self.assertAlmostEqual(score['groups']['pooled']['blend']['student_minus_this_pp'][0],50/3)
        for key in ['exact_film','swap_film','exact_brawl','swap_brawl']:
            self.assertEqual(score['groups'][key]['new']['games'],248)
        groups['dc','swap','new'][0]['side'] = 9
        with self.assertRaises(ValueError):
            c.score(groups)


if __name__=='__main__':
    unittest.main()
