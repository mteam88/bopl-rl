"""Synthetic KB05 crossings only. No actors, simulator or recorded games."""
from itertools import product
import json
import unittest

import numpy as np

import kb05_metrics as m


def game(order=0,ticks=4,outcome='draw',active=()):
    kit = list(m.ORDERS[order])
    tape = np.zeros(((ticks+3)//4,24),np.int32)
    tape[:,6:9] = kit
    for ability in active:
        tape[-1,12+kit.index(ability)] = 1
    return dict(kit=kit,tape=tape,ticks=ticks,outcome=outcome)


def panel():
    for rival,o,s,level in product(m.RIVALS,range(6),range(2),range(124)):
        base = game(o)
        x = dict(rival=rival,order=o,side=s,map=level,kit=base['kit'],root=-1,base=base,bow=base,drill=base)
        # On half of maps, one seat has one win vs one loss. The other seat
        # leaves a draw vs ongoing game, a tie in signed early contribution.
        if level<62:
            x.update(root=0,drill=game(o,outcome='a',active=(26,)) if s else game(o,600,'ongoing'),
                     bow=game(o,outcome='b',active=(4,)) if s else base)
        yield x


class Paired(unittest.TestCase):
    def test_windows(self):
        def count(x,t):
            return dict(zip(m.FIELDS,m.measure(x,t),strict=True))
        x = game(3,300,'a',(26,4))
        x['tape'][-1,15:17] = [3,2]
        c = count(x,74)
        for key in ('first_300_simultaneous','first_600_simultaneous','root_simultaneous',
                    'any_drill_300','fired','hit'):
            self.assertEqual(c[key],1,key)
        self.assertEqual([c[k] for k in ('arrows_fired','arrow_hits')],[3,2])
        self.assertEqual(sum(c[k] for k in m.ROOT),1)
        later = game(3,301,'b',(26,))
        c = count(later,74)
        self.assertEqual(c['any_drill_300'],0)
        self.assertEqual(c['root_none'],1)
        self.assertEqual(c['first_300_none'],1)
        self.assertEqual(c['first_600_drill'],1)
        x = game(5,1,'b',(26,))
        x['tape'][0,6] = -1
        c = count(x,0)
        self.assertEqual((c['root_unknown'],c['any_drill_300']),(1,0))
        x = game(1,12,'a',(26,))
        x['tape'][0,12] = 1
        c = count(x,0)
        self.assertEqual((c['first_300_bow'],c['any_drill_300']),(1,1))
        with self.assertRaisesRegex(ValueError,'activation'):
            count(x,1)
        with self.assertRaisesRegex(ValueError,'unavailable'):
            count(x,3)

    def test_effect(self):
        report = m.score(reversed(list(panel())))
        self.assertEqual(json.loads(json.dumps(report,allow_nan=False)),report)
        self.assertEqual(len(report['groups']),13)
        self.assertEqual((report['starts'],report['triggered'],report['non_triggered']),(2976,1488,1488))
        for label,g in report['groups'].items():
            n = 2976 if label=='all' else 496 if label.startswith('order') else 1488
            self.assertEqual((g['starts'],g['triggered'],g['non_triggered']),(n,n//2,n//2))
            wins = 0 if label=='seat0' else n//2 if label=='seat1' else n//4
            d = g['arms']['drill']
            self.assertEqual(d['wins'],wins)
            self.assertEqual(d['ongoing'],n//2-wins)
            self.assertEqual(d['any_drill_300'],wins)
            self.assertEqual(d['root_none'],n//2-wins)
            self.assertEqual(d['first_600_none'],n-wins)
            self.assertEqual(d['early_pp'],50*wins/n)
            for key,sign in [('drill-bow',1),('drill-base',.5),('bow-base',-.5)]:
                changes = g['changes'][key]
                self.assertEqual(changes,dict(improves=wins if sign>0 else 0,
                                              regresses=wins if sign<0 else 0,ties=n//2-wins))
                point,width = g['deltas_pp'][key]['early_pp']
                self.assertEqual(point,100*wins*sign/n)
                self.assertAlmostEqual(width,1.96*abs(point)/123**.5)
            self.assertEqual(g['deltas_pp']['drill-bow']['root_drill'][0],100*wins/n)

    def test_no_trigger(self):
        report = m.score(dict(x,root=-1,bow=x['base'],drill=x['base']) for x in panel())
        g = report['groups']['all']
        self.assertEqual(g['triggered'],0)
        self.assertEqual(g['arms']['base']['root_none'],0)
        self.assertEqual(g['deltas_pp']['drill-bow']['early_pp'],[0.,0.])
        self.assertEqual(sum(g['changes']['drill-bow'].values()),0)

    def test_integrity(self):
        x = next(panel())
        with self.assertRaisesRegex(ValueError,'duplicate'):
            m.score([x,x])
        with self.assertRaisesRegex(ValueError,'incomplete'):
            m.score([x])
        for patch,reason in [(dict(root=75),'root'),(dict(root=False),'root'),(dict(map=124),'cell'),
                             (dict(root=-1),'non-trigger'),(dict(bow=game(2)),'arm kit')]:
            with self.assertRaisesRegex(ValueError,reason):
                m.score([dict(x,**patch)])
        x = dict(x,root=1,**{key:game(0,8) for key in m.ARMS})
        x['bow']['tape'][0,0] = 3
        with self.assertRaisesRegex(ValueError,'prefix'):
            m.score([x])


if __name__=='__main__':
    unittest.main()
