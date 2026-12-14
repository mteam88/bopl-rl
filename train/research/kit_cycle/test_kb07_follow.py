"""Synthetic KB07 partitions and release clock. Never opens a live run."""
import unittest

import numpy as np

import kb07_follow as f


def sample(order=0):
    kit = f.audit.c.ORDERS['bow'][order]
    b = kit.index(4)
    tape = np.zeros((156,24),np.int32)
    tape[:,6:9] = kit
    tape[148,12+b] = 1
    tape[148,1] = 2<<b
    tape[149,0] = 255
    tape[150,15] = 1
    x = dict(tape=tape,active=np.zeros(150,int),target=np.ones(150,int),outcome='b',ticks=621)
    y = dict(x,tape=tape[:155].copy(),outcome='a',ticks=620)
    y['tape'][149,0] = 1
    y['tape'][154,16] = 1
    return dict(base=x,add=y,root=149,kit=kit)


class TestRelease(unittest.TestCase):
    def test_wrap(self):
        for a,idx in [(0,3),(255,0),(32,0),(33,1),(64,1),(65,2),(129,2),(225,0)]:
            self.assertEqual(f.direction(a,1),f.ANGLE[idx])
        with self.assertRaises(AssertionError):
            f.direction(1,1)

    def test_prior(self):
        for order in range(6):
            x = sample(order)
            tape = x['base']['tape']
            d = x['kit'].index(26)
            tape[149,12+d] = 1
            self.assertEqual(f.classify(x)[1][0],'other_history')
            tape[147,12+d] = 1
            self.assertEqual(f.classify(x)[1][0],'earlier_drill')
            x['base']['active'][147] = -1
            self.assertEqual(f.classify(x)[1][0],'other_history')
            x['base']['target'][149] = 0
            self.assertEqual(f.classify(x),('unknown_direction',()))

    def test_window(self):
        row = sample()
        row['base']['tape'][155,16] = 1
        for key,score,hits in [('base',[-1,0],0),('add',[1,1],1)]:
            events,actual = f.outcomes(dict(row[key],root=149))
            self.assertEqual(actual.tolist(),score)
            self.assertEqual(events['hits'],hits)
            self.assertEqual(events['arrows_next'],1)
            self.assertEqual(events['arrows'],1)

    def test_all_starts(self):
        edited = sample(5)
        untouched = [sample(0),sample(5)]
        for x in untouched:
            x["base"]["target"][149] = 255
            x.update(add=x["base"],root=-1)
        rows = [dict(edited if m%2==0 and i>=6 else untouched[i//6],map=m)
                for m in range(124) for i in range(12)]
        result = f.summarize(rows)
        all_rows = result['groups']['all']
        self.assertEqual(all_rows['edits'],372)
        self.assertEqual(all_rows['terminal_pp'][0],25)
        self.assertEqual(all_rows['local_pp'][0],12.5)
        self.assertAlmostEqual(all_rows['terminal_pp'][1],1.96*25/123**.5)
        self.assertEqual(result['drill_earlier_minus_bow_earlier']['terminal_pp'][0],50)
        self.assertEqual(result['groups']['earlier_drill']['terminal_pp'],[0,0])


if __name__=='__main__':
    unittest.main()
