"""Synthetic checks for the nested KB18 observation partition and allocation."""
from types import SimpleNamespace
import unittest

import numpy as np

import kb18_fields as q
from kb18_fields import L, torch
from test_kb18_readiness import observations


class Fields(unittest.TestCase):
    def test_blocks(self):
        keep = np.arange(8) != 2
        for kit in q.study.metrics.ORDERS:
            x = np.zeros((8, 4836), np.float32)
            x[:, :1116] = observations(kit, 0)[0]
            y = x.copy()
            beam = 684+kit.index(28)*18
            y[:,beam+7] = 1
            tags, changed = q.partition(x, y, kit, keep)
            self.assertFalse(changed.any())
            self.assertEqual(np.bincount(tags[0])[[0,1,4,8,16,32,64]].tolist(), [48,26,20,292,7,4439,4])
            self.assertEqual(tags[0,[0,1,2,10,11,12,13,63,64,65,66,165,166,191,192,491,492,683,4812]].tolist(),
                             [16]*7+[32]*3+[8,8,1,1,32,32,8,8,32])
            self.assertEqual(tags[0,beam:beam+18].tolist(),
                             [32,32,32,32,64,4,64,64,4,4,4,32,32,64,32,32,32,32])
            y[0,684:1116] = observations(kit,1)[0][0,684:]
            with self.assertRaises(AssertionError):
                q.partition(x, y, kit, keep)

    def test_query(self):
        keep = np.arange(8) != 2
        kit = (16,28,14)
        off = L.decoder_buttons_offset(4, 1)

        def step(x, state):
            terms = [x[:,166], state[0,:,0], x[:,690], x[:,66], x[:,2], x[:,4812], x[:,709]]
            bits = sum((1 << j)*v for j,v in enumerate(terms))
            raw = torch.zeros(8, off+16)
            raw[:,off+4] = bits/32
            return raw, state+bits[None,:,None]

        frames = []
        for side in range(2):
            x = np.zeros((8,4836), np.float32)
            x[:,:1116] = observations(kit,0)[0]
            x[:,[166,690,66,2,4812,709]] = side
            state = torch.full((1,8,1), float(side))
            frames.append((x, torch.ones(8,277), state, *step(torch.from_numpy(x),state)))
        p, changed = q.query(SimpleNamespace(step_raw=step, aim_fourier=4, aim_ar=1), frames, kit, keep)
        z = np.exp(np.arange(128)/32)
        np.testing.assert_allclose(p[0,:,0], (7+z)/(15+z), atol=1e-7)
        np.testing.assert_allclose(p[0,:,1], (13+z)/(15+z), atol=1e-7)
        self.assertTrue(changed[keep].all())
        ref = p[:,[0,1,2,3,60,61,62,63,64,65,66,67,124,125,126,127]]
        q.check(p, changed, keep, ref)
        changed[1,3] = False
        with self.assertRaises(AssertionError):
            q.check(p, changed, keep, ref)

    def test_nested_paths(self):
        a,m,o,p,c,w,t = (np.arange(128) >> np.arange(7)[:,None]) & 1
        x = np.stack((a*m*o*p*c*w*t, 1-(1-a)*m*o), axis=1).astype(float)[None]
        parts, interaction = q.allocate(x)
        np.testing.assert_allclose(parts[0,:,0], [1/24]*4)
        np.testing.assert_allclose(parts[0,:,1], [-1/6,0,0,0])
        np.testing.assert_allclose(interaction[0,:,0], [1/12]*4)
        np.testing.assert_allclose(interaction[0,:,1], 0)

    def test_reduction(self):
        x = (np.arange(128) >> 4) & 1
        p = np.stack((x,1-x,x), axis=0)[:,:,None].repeat(2,axis=2).astype(float)
        g = q.summarize(np.array([1,1,123]), p, np.tile([0,0,1,0], (3,1)).astype(bool))
        self.assertEqual(g['changed'], dict(own=0,players=0,clock=3,world=0))
        for key in ('beam_pp','any_pp'):
            v = g[key]['clock']
            np.testing.assert_allclose(v['signed'], [100/3,196*np.sqrt(124/123*2)*2/9])
            np.testing.assert_allclose(v['absolute'], [100,0], atol=1e-12)
            np.testing.assert_allclose(v['interaction'], [0,0])


if __name__ == '__main__':
    unittest.main()
