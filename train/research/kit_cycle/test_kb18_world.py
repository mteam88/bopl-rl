"""Check grouping, all hybrid cells, nested path weights and paired reduction."""
from types import SimpleNamespace
import unittest

import numpy as np

import kb18_world as q
from kb18_world import L, torch
from test_kb18_readiness import observations


def scene(kit, side):
    x = np.zeros((8,4836), np.float32)
    x[:,:1116] = observations(kit,0)[0]
    x[:,[166,690,66,2,192,1116,3420,65,684+18*kit.index(28)+7]] = side
    return x


class World(unittest.TestCase):
    def test_partition(self):
        keep = np.arange(8) != 2
        for kit in q.study.metrics.ORDERS:
            x,y = (scene(kit,i) for i in range(2))
            tag, changed = q.partition(x,y,kit,keep)
            self.assertTrue(changed[keep].all())
            self.assertFalse(changed[~keep].any())
            self.assertEqual(tag[0,[0,65,66,166,192,491,492,684,1115,1116,3419,3420,4763,4764,4812]].tolist(),
                             [16,256,8,1,32,32,8,256,256,64,64,128,128,0,32])
            y[0,3420] = 0
            self.assertEqual(q.partition(x,y,kit,keep)[1][0].tolist(), [True,True,False,True])

    def test_query(self):
        kit = (16,28,14)
        keep = np.arange(8) != 2
        off = L.decoder_buttons_offset(4,1)

        def step(x,state):
            bits = [x[:,166],state[0,:,0],x[:,690],x[:,66],x[:,2],x[:,192],x[:,1116],x[:,3420],x[:,65],x[:,709]]
            n = sum((1<<j)*v for j,v in enumerate(bits))
            raw = torch.zeros(8,off+16)
            raw[:,off+4] = n/256
            return raw,state+n[None,:,None]

        frames = []
        for side in range(2):
            x = scene(kit,side)
            state = torch.full((1,8,1),float(side))
            frames.append((x,torch.ones(8,277),state,*step(torch.from_numpy(x),state)))
        p,changed = q.query(SimpleNamespace(step_raw=step,aim_fourier=4,aim_ar=1),frames,kit,keep)
        z = np.exp(np.arange(1024)/256)
        np.testing.assert_allclose(p[0,:,0],(7+z)/(15+z),atol=1e-7)
        np.testing.assert_allclose(p[0,:,1],(13+z)/(15+z),atol=1e-7)
        ref = p[:,[(i%32)+480*bool(i&32)+512*bool(i&64) for i in range(128)]]
        q.check(p,changed,keep,ref)
        changed[1,2] = False
        with self.assertRaises(AssertionError):
            q.check(p,changed,keep,ref)

    def test_paths(self):
        a,m,o,p,c,g,e,s,r,t = (np.arange(1024) >> np.arange(10)[:,None]) & 1
        x = np.stack((a*m*o*p*c*g*e*s*r*t,1-(1-a)*m*o*(1-p)*(1-c)*e),axis=1).astype(float)[None]
        parts = q.allocate(x)
        np.testing.assert_allclose(parts[0,:,0],[1/96]*4)
        np.testing.assert_allclose(parts[0,:,1],[0,-1/72,0,0])
        q.allocate(np.random.default_rng(11).random((20,1024,2)))

    def test_contrast(self):
        x = ((np.arange(1024)>>5)&1)*.5
        p = np.stack((x,.5-x,x),axis=0)[:,:,None].repeat(2,axis=2)
        g = q.summarize(np.array([1,1,123]),p,np.tile([1,0,0,0],(3,1)).astype(bool))
        self.assertEqual(g['changed'],dict(geometry=3,entities=0,slimes=0,remaining=0))
        for key in ('beam_pp','any_pp'):
            v = g[key]['geometry']
            np.testing.assert_allclose(v['signed'],[50/3,98*np.sqrt(124/123*2)*2/9])
            np.testing.assert_allclose(v['absolute'],[50,0],atol=1e-12)
            self.assertEqual(g[key]['entities']['geometry_minus'],v['signed'])


if __name__ == '__main__':
    unittest.main()
