"""No study IO: synthetic contrasts, prefix and alignment failures."""
import copy
import unittest
from unittest.mock import patch

import fe01 as s


class Tests(unittest.TestCase):
    def test_paths(self):
        def paths(t,u):
            return s.paths({a:dict(losses=[[i,[-1,0,0,0],j] for i,j in enumerate(seq)])
                            for a,seq in zip('TU',(t,u))})
        self.assertEqual(paths([],[]),[])
        self.assertEqual(paths([1],[1]),[])
        self.assertEqual(paths([1],[2]),[])
        self.assertEqual(paths([0,2,1],[0,2,3]),['TU'])
        self.assertEqual(paths([1,1],[3]),['T'])
        self.assertEqual(paths([1],[3,3]),['U'])
        self.assertEqual(paths([1,1],[3,3]),['T','U'])
        for a,b in [([1],[]),([1],[1,1]),([2,0,3],[2,1])]:
            with self.assertRaises(AssertionError):
                paths(a,b)

    def test_prefix(self):
        step = [b'raw',3,b'state',b'rival',b'raw',b'history',b'inputs']
        left = [step.copy(),step.copy()]
        left[1][4] = b'alternative'
        right = [step.copy(),step.copy()]
        right[1][5] = b'changed'
        def proof(pair):
            return s.proof({},0,left,pair,1)
        self.assertEqual(len(proof(right)),64)
        for i in (0,1):
            for j in range(7):
                if i==1 and j==5:
                    continue
                bad = copy.deepcopy(right)
                bad[i][j] = 8 if j==1 else b'corrupt'
                with self.assertRaises(AssertionError):
                    proof(bad)
        with self.assertRaises(AssertionError):
            proof(right[:1])

    def test_once(self):
        choose = s.once()
        self.assertEqual(choose([-1]*4,'T',0),0)
        self.assertEqual(choose([-1,-1,1,0],'T',0),2)
        self.assertEqual(choose([-1,0,1,0],'T',0),0)
        self.assertEqual(s.once()([-1,-1,1,0],'U',0),1)

    def test_shared(self):
        f = dict(seed=1,level=0,policy=33,mine=[2,3,4],theirs=[2,4,14])
        tape = s.score.tape(33,0)
        root = [-1,0,0,0]
        original = [[i,root,s.score.pick(root,'T',tape[i])] for i in (0,1)]
        g = dict(R={},T=dict(losses=original),U=dict(losses=original))
        r = dict(seed=1,level=0,side=0,kits=[f['mine'],f['theirs']],players=[0,2],flags=5,ticks=8,
                 sd=0,decisions=2,overflow=0,history='0'*64,branches=8,fork_ticks=8,losses=[original[0],[1,root,0]])
        item = dict(root='2'*64,control='',missing=dict(TU=dict(row=r,second='1'*64)))
        out = s.expand(f,0,g,'',item)
        self.assertIs(out['T1'],out['U1'])
        for err in [original,[[0,root,0],[1,root,0]],[original[0],[1,[-1,1,1,1],0]]]:
            with self.assertRaises(AssertionError):
                r['losses'] = err
                s.expand(f,0,g,'',item)
        with self.assertRaises(AssertionError):
            s.expand(f,0,g,'',dict(item,missing={}))

    def test_paired(self):
        def leg(pts,side,ticks):
            return dict(players=[[0,2],[0,0],[2,0]][pts][::1-2*side],side=side,ticks=ticks,
                        flags=5,sd=0,overflow=0,losses=[[0,[-1,0,0,0],1]])
        fs = [dict(level=m,track=k) for m in s.MAPS for k in ('stress','generalist') for _ in range(4)]
        rows = {i:dict(R=leg(0,i%2,24),T=leg(2,i%2,6960),T1=leg(1,i%2,20),U=leg(1,i%2,32),
                       U1=leg(0,i%2,25)) for i in range(1280)}
        with patch.object(s,'DRAWS',100):
            report = s.analyze(fs,rows)
        e = report['effects']
        self.assertEqual(e['T-R']['score']['ci95'],[1.,1.])
        self.assertEqual(e['T-T1']['late_draw']['delta'],0.)
        self.assertEqual(e['T1-U1']['score']['delta'],.5)
        self.assertEqual(e['repeat_ranking']['score']['delta'],0.)
        self.assertEqual(e['first_minus_repeat_lift']['score']['delta'],0.)
        self.assertEqual(report['windows']['U1']['averted'],1280)  # postponement counts here
        rows[0]['R'],rows[0]['U1'] = rows[0]['U1'],rows[0]['R']
        self.assertEqual(s.windows(rows)['U1']['induced'],1)
