import unittest

from test_kb05_metrics import panel,game
import kb05_follow as f


class Follow(unittest.TestCase):
    def test_intervals(self):
        g = game(ticks=600,outcome='ongoing')
        x = g['tape']
        x[0,12] = x[3,14] = 1
        x[1,22] = 65535
        x[1,1] = 2
        v = f.events(g,g,0)
        self.assertEqual((v['legal'],v['next_bow_request']),(1,1))
        self.assertEqual([v['sequence_'+str(t)] for t in f.HORIZONS],[0,1,1])
        x[0,14] = 1
        v = f.events(g,g,0)
        self.assertEqual((v['ambiguous_60'],v['sequence_60']),(1,0))
        x[1,22] = 0x3333
        with self.assertRaises(AssertionError):
            f.events(g,g,0)
        x[1,1] = 0
        self.assertEqual(f.events(g,g,0)['restricted'],1)
        x[1,6] = -1
        self.assertEqual(f.events(g,g,0)['changed_controller'],1)

    def test_order(self):
        report = f.analyze(panel())
        for group in report.values():
            n = group['starts']
            v = group['arms']
            self.assertEqual(v['earlier']['points'],0)
            self.assertEqual(v['later']['points'],0)
            self.assertEqual(v['base']['ended'],n//2)
            self.assertEqual(group['deltas_pp']['drill-bow']['points'][0],25)
            self.assertEqual(group['deltas_pp']['earlier-base']['points'],[0,0])


if __name__=='__main__':
    unittest.main()
