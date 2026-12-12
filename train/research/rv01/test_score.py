import unittest
import numpy as np
from score import metrics,positive,weights,validate,stagger,cells,clock,decompose,summarize


def outcome(w):
    return [80,w,1,0,320,0]


class TestScore(unittest.TestCase):
    def test_four_edges(self):
        self.assertEqual(metrics(list(map(outcome,[-1,-1,1,1]))).tolist(),[.5,.5,1,0,1,0,0,0,1,1])
        x=list(map(outcome,[-1,1,1,-1])); x[0][4]=6960
        self.assertEqual(metrics(x).tolist(),[1,.5,1,1,1,0,0,0,1,1])
        x=[outcome(-1),outcome(0),[127,0,0,0,508,0],[90,0,1,1,10800,0]]
        self.assertEqual(metrics(x).tolist(),[0,0,0,0,0,.25,.25,.25,.25,0])

    def test_eligibility(self):
        self.assertEqual([positive([n,-1]) for n in (15,16,96,97)],[False,True,True,False])
        self.assertFalse(positive([35,0]))
        r=dict(source=outcome(-1),total=stagger(0),fresh=[],age=0,audit=True,lane=0,block=0)
        with self.assertRaises(AssertionError): validate(r)
        r['fresh']=[outcome(1)]*4; validate(r)

    def test_exact_quota(self):
        pos=np.arange(56)[:,None]<np.array([0,4,8,10,56]); strata=np.zeros_like(pos,int)
        w,c=weights(pos,strata,np.ones((1,56)))
        self.assertTrue(np.allclose(c,8/56))
        self.assertTrue(np.allclose(w[0,0],[8/56,1,1,.8,8/56]))
        self.assertTrue(np.allclose(w[0,55],[8/56,4/52,0,0,8/56]))
        w,c=weights(pos,pos.astype(int),np.ones((1,56)))
        self.assertTrue(np.allclose(w,c))

    def test_duplicate_lane_bootstrap(self):
        rng=np.random.default_rng(6)
        pos=rng.random((56,20))<.15; strata=rng.integers(0,6,(56,20))
        counts=rng.multinomial(56,np.full(56,1/56),size=32)
        w,c=weights(pos,strata,counts)
        for g in range(6): self.assertTrue(np.allclose(((w-c)*(strata==g)).sum(axis=1),0))

    def test_clock(self):
        age=np.asarray([list(range(56)),[10]*55+[20],[2690]*50+[1]*6]).T
        p=clock(age)
        self.assertTrue(np.allclose(p.sum(0),8))
        self.assertTrue(np.array_equal(p[:,0],age[:,0]>=48))
        self.assertAlmostEqual(p[0,1],7/55)
        self.assertAlmostEqual(p[0,2],2/50)

    def test_phase_split(self):
        age=np.array([0,127,128,1612,1613,1739,1740])
        x=cells(age,np.zeros_like(age))
        self.assertEqual(x[0],x[1])
        self.assertEqual(len(set(x)),6)
        self.assertFalse(set(x)&set(cells(age,np.ones_like(age))))

    def test_decomposition(self):
        self.assertIsNone(decompose([0,0],[0,.5]))
        d=decompose([.2,.8],[.1,.4])
        self.assertAlmostEqual(d['joint_decisive'],.1)
        self.assertAlmostEqual(d['conditional_flip'],0)

    def test_complete_toy(self):
        rows=[]
        for l in range(56):
            for t in range(16):
                row=dict(lane=l,block=t,total=stagger(l)+128*t,age=0,seed=100*l+t,level=l,mixed=False,
                         source=outcome(int(l<8)),fresh=[outcome(1)]*4,audit=(l+t)%16==0)
                if l<8: row['fresh'][:2]=[outcome(-1)]*2
                rows.append(row)
        r=summarize(rows,0,56)
        self.assertAlmostEqual(r['delta_flip'],3/7)
        self.assertAlmostEqual(r['matched_tv'],6/7)
        self.assertEqual(r['support']['positive']['flip_roots'],128)
        self.assertGreater(r['flip_ci95'][0],0)
