"""Synthetic, artifact-free checks for opening timing and matched effects."""
from itertools import product
import json
import unittest

import numpy as np

import kb04_metrics as m


def game(order=0,ticks=600,outcome='ongoing'):
    tape = np.zeros(((ticks+3)//4,17),np.int16)
    tape[:,6:9] = m.ORDERS[order]
    return dict(map=0,rival='dc',pilot='ordinary',side=0,seed=0,enemy=[4,2,30],
                kit=list(m.ORDERS[order]),order=order,ticks=ticks,outcome=outcome,tape=tape)


def panel():
    # Half the maps have a uniform actor effect. Mixed outcomes on the rest
    # give both references the same signed mean on those maps.
    for pilot,rival,order,side,level in product(m.PILOTS,m.RIVALS,range(6),range(2),range(124)):
        outcome = 'draw' if level>=62 else dict(ordinary='b',joint='a',student='ongoing')[pilot]
        x = game(order,600 if outcome=='ongoing' else 3,outcome)
        x.update(map=level,seed=level+124*m.RIVALS.index(rival),rival=rival,pilot=pilot,side=side)
        if pilot=='joint':
            x['tape'][0,12+x['kit'].index(4)] = 1
        if pilot=='student' and side==1:
            x['tape'][0,0:3] = [30,15,0]
            x['tape'][0,9:12] = [1,1,0]
            x['tape'][0,12] = 1
        yield x


class Opening(unittest.TestCase):
    def test_windows_and_terminal(self):
        for t in (1,120,121,300,301,600):
            x = game(5,t,'b')
            x['tape'][-1,12] = 1
            x['tape'][-1,15:17] = [3,2]
            c = m.events(x)
            self.assertEqual(c['losses'],1)
            for endpoint in m.TIMES:
                self.assertEqual(c[f'first_{endpoint}_drill'],int(t<=endpoint))
                self.assertEqual(c[f'first_{endpoint}_none'],int(t>endpoint))
            self.assertEqual([c[k] for k in ('fired','hit','arrows_fired','arrow_hits')],[1,1,3,2])
        x = game(ticks=7,outcome='a')
        x['tape'][:,1] = 15
        c = m.events(x)
        self.assertEqual(c['first_600_none'],1)
        self.assertEqual(c['first_multi'],0)

    def test_priorities_and_ties(self):
        x = game()
        row = x['tape'][0]
        row[1] = 15
        row[9:12] = [0,1,1]
        row[13] = 2
        x['tape'][1,12] = 1
        c = m.events(x)
        for k in ('first_slot1','first_600_mjolnir','first_contested_lowest','first_multi_lowest',
                  'first_contested','first_ready','first_pressed','first_known'):
            self.assertEqual(c[k],1,k)
        row[9] = 1
        self.assertEqual(m.events(x)['first_contested_lowest'],0)
        row[6] = -1
        c = m.events(x)
        self.assertEqual(c['first_120_unknown'],1)
        self.assertEqual(c['first_multi'],1)
        self.assertEqual(c['first_multi_ready'],0)
        row[12] = 1
        c = m.events(x)
        self.assertEqual(c['first_120_simultaneous'],1)
        self.assertEqual(c['first_slot0']+c['first_slot1'],0)
        row[6] = 4
        row[1] = 3  # Jump and the first ability are not two ability requests.
        c = m.events(x)
        self.assertEqual(c['first_pressed'],1)
        self.assertEqual(c['first_multi'],0)

    def test_bad_game(self):
        x = game()
        for change in (dict(ticks=599),dict(outcome='timeout'),dict(tape=x['tape'][:-1]),
                       dict(tape=x['tape'].astype(float)),dict(tape=x['tape'][:,:16])):
            with self.assertRaises(ValueError):
                m.events(dict(x,**change))
        for col,value in ((9,2),(12,-1),(1,16)):
            x['tape'][1,col] = value
            with self.assertRaisesRegex(ValueError,'telemetry'):
                m.events(x)
            x['tape'][1,col] = 0

    def test_pairing(self):
        records = list(panel())
        report = m.score(reversed(records))
        self.assertEqual(report,json.loads(json.dumps(report,allow_nan=False)))
        self.assertEqual(report['games'],8928)
        self.assertEqual(len(report['groups']),23)
        for label,group in report['groups'].items():
            n = group['games_per_pilot']
            self.assertEqual(n,2976 if label=='all' else 248 if '/' in label
                             else 496 if label.startswith('order') else 1488)
            self.assertEqual(group['pilots']['student']['ongoing'],n//2)
            self.assertEqual(group['pilots']['ordinary']['draws'],n//2)
            self.assertEqual(group['pilots']['joint']['first_600_bow'],n)
            self.assertEqual(group['pilots']['student']['first_contested_lowest'],
                             0 if label=='seat0' else n if label=='seat1' else n//2)
            d = group['deltas_pp']
            self.assertEqual(d['joint-ordinary']['first_600_bow'],[100.,0.])
            self.assertEqual(d['joint-ordinary']['early_pp'][0],50.)
            self.assertAlmostEqual(d['joint-ordinary']['early_pp'][1],98/123**.5)
            self.assertEqual(d['student-joint']['early_pp'][0],-25.)
            self.assertEqual(d['student-ordinary']['early_pp'][0],25.)
        with self.assertRaisesRegex(ValueError,'incomplete'):
            m.score(records[1:])
        for changed,reason in [({},'duplicate'),(dict(seed=900),'unmatched'),
                               (dict(enemy=[2,2,2]),'unmatched'),(dict(order=4),'kit')]:
            with self.assertRaisesRegex(ValueError,reason):
                m.score([records[0],dict(records[0],**changed)])


if __name__=='__main__':
    unittest.main()
