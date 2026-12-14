import unittest
import kq03_signal as s


class Signal(unittest.TestCase):
    def test_weights_and_correlated_maps(self):
        batches = []
        for _,family,arm,rival,rows in s.q.fixtures():
            rows = [dict(x) for x in rows]
            for x in rows:
                # Same map effect for ordinary across families. All
                # Roll specialist games win late, irrespective of order or seat.
                good = x['map']<62
                result = 'a' if arm=='roll' else ('a' if good else 'b') if arm=='ordinary' else 'draw'
                x.update(ticks=6960 if family=='roll' else 600,outcome=result)
            batches.append((family,arm,rival,rows))
        score = s.q.c.reconstruct(batches)
        score['nominations'] = dict(roll='specialist',bow=None)
        out = s.estimates(batches,score)
        self.assertEqual(out['routes'],dict(roll='specialist',bow='founder',other='founder'))
        for cell in out['groups'].values():
            self.assertAlmostEqual(cell['donor_pct'],200/3)
            self.assertAlmostEqual(cell['late_donor_pct'],50)
            self.assertAlmostEqual(cell['minus']['ordinary']['delta_pp'][1],98/123**.5)
            self.assertAlmostEqual(cell['minus']['ordinary']['late_delta_pp'][1],98/123**.5*2/3)
        score['nominations'] = dict(roll=None,bow=None)
        hold = s.estimates(batches,score)
        for cell in hold['groups'].values():
            self.assertEqual(cell['donor_pct'],50.)
            self.assertEqual(cell['minus']['founder']['delta_pp'],[0.,0.])
        with self.assertRaises(AssertionError):
            s.estimates(batches[1:],score)


if __name__=='__main__':
    unittest.main()
