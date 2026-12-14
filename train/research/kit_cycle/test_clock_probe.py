"""Synthetic inputs only. Includes a two-step check with the frozen models."""
import unittest

import numpy as np
import clock_probe as c
from clock_probe import k,torch


class Clock(unittest.TestCase):
    def test_substitute(self):
        x = torch.arange(40,dtype=torch.float32).view(2,20)
        obs = x.clone()
        y = c.substitute(obs,149,640)
        self.assertTrue(torch.equal(obs,x))
        self.assertEqual((y!=x).nonzero().tolist(),[[0,2],[0,13],[1,2],[1,13]])
        self.assertAlmostEqual(float(y[0,2]),596/640)
        self.assertAlmostEqual(float(y[0,13]),44/640)

    def test_masks(self):
        mask = np.ones((5,16),bool)
        mask[1,:15] = False
        mask[2,2] = False
        prior = np.array([0,15,2,3,-1])
        live = np.arange(5)!=4
        sets = c.eligible(5,live,mask,prior)
        self.assertEqual({k:np.flatnonzero(v).tolist() for k,v in sets.items()},
                         dict(live=[0,1,2,3],first=[],locked=[1],forced=[2],voluntary=[0,3],idle=[0]))
        self.assertFalse(c.eligible(0,live,mask,prior)['voluntary'].any())

    def test_signs(self):
        p = np.zeros((2,3,2,16))
        p[:,:,:,0] = 1
        p[0,0] = np.eye(16)[[14,1]]
        p[1,1] = np.eye(16)[[2,6]]
        result = c.measures(p)
        for key,x in [('gap_10800',[1,1]),('start_gap_10800',[1,0]),
                      ('start_gap_change_640',[-2,-1]),('multi_gap_change_640',[-1,-1]),
                      ('gap_change_2560',[-1,-1]),('student_tv_640',[1,1]),('joint_tv_640',[1,1])]:
            np.testing.assert_array_equal(result[key],x)

    def test_map_width(self):
        group = dict(rows=np.full(124,2),gap_640=np.arange(124)%2*2)
        empty = dict(rows=np.zeros(124))
        batch = dict(live=group,voluntary=group,first=empty,forced=empty,locked=empty,idle=empty)
        a = c.summarize([batch]*24)
        self.assertEqual(a['live']['rows'],5952)
        self.assertEqual(a['live']['gap_640'][0],50)
        self.assertAlmostEqual(a['live']['gap_640'][1],1.96*50/np.sqrt(123))
        self.assertEqual(a['idle'],dict(rows=0,maps=0))

    @torch.inference_mode()
    def test_recurrent(self):
        self.assertEqual(k.gpu.layout.V4_PREVIOUS_OFFSET,166)
        paths,_ = k.inputs()
        players = k.actors({x:paths[x] for x in c.NAMES})
        tape = np.zeros((2,248,24),np.int32)
        tape[1,0] = -1
        probe = c.Observe(players,tape,np.arange(248)//2)
        x = torch.zeros((248,4836))
        x[:,13] = 1
        m = torch.ones((248,277),dtype=torch.uint8)
        gen = torch.Generator().manual_seed(345)
        reference = torch.Generator().manual_seed(345)
        state = control = probe.init_state(248)
        for t in range(2):
            obs = c.substitute(x,t,10800)
            got,state = probe.act(obs,m,state,gen=gen)
            wanted,control = probe.acting.act(obs,m,control,gen=reference)
            self.assertTrue(torch.equal(got,wanted) and torch.equal(state,control))
        self.assertEqual(probe.data['idle']['rows'].sum(),247)
        self.assertEqual(probe.data['first']['rows'].sum(),248)
        self.assertGreater(probe.data['idle']['student_tv_640'].sum(),0)


if __name__=='__main__':
    unittest.main()
