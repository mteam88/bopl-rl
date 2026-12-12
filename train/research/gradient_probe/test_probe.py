"""Small CPU checks; no recordings, game or GPU needed."""
import math
import unittest
import numpy as np
import torch
import probe as p


class ProbeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(78)

    def test_conditional_aim_and_masked_heads(self):
        raw = torch.randn(1,165,dtype=torch.double,requires_grad=True)
        mask = torch.zeros(1,277,dtype=torch.bool)
        mask[0,[0,1,256+2,256+5,272,275]] = True
        acts = torch.tensor([[1,5,3]])
        lp,penalty = p.actor(raw,mask,acts)
        # Conditional block 5, bin 1: cos=1, sin=0 for each harmonic.
        differences = torch.stack((raw[0,46:54:2].sum()/2-raw[0,45],
                                   raw[0,149]-raw[0,146],raw[0,163]-raw[0,160]))
        prob = differences.sigmoid()
        reg = .0005*((prob*prob.log()+(1-prob)*(1-prob).log())*prob.new_tensor([.015,1.2,.2])).sum()
        for actual,explicit in ((lp.sum(),prob.log().sum()),(penalty.sum(),reg)):
            torch.testing.assert_close(actual,explicit)
            a, = torch.autograd.grad(actual,raw,retain_graph=True)
            e, = torch.autograd.grad(explicit,raw,retain_graph=True)
            torch.testing.assert_close(a,e,atol=1e-13,rtol=1e-10)
        mask[0,275] = False
        with self.assertRaises(AssertionError):
            p.actor(raw,mask,acts)

    def test_hl_gauss(self):
        values = torch.tensor([-10.,-2.5,0.,2.5,10.],dtype=torch.double)
        q = p.target(values)
        torch.testing.assert_close(q.sum(1),torch.ones_like(values))
        torch.testing.assert_close(q,q.flip((0,1)))
        torch.testing.assert_close(q[0],q[1])
        self.assertTrue((q>0).all())
        self.assertEqual(q.argmax(1).tolist(),[0,0,10,20,20])
        expected = math.erf(.5/(.75*2**.5))
        self.assertAlmostEqual(q[2,10].item(),expected,places=5)

    def test_auxiliary_derivatives(self):
        def r(*shape):
            return torch.randn(*shape,dtype=torch.double)
        w = dict(critic_in=r(4,6),critic_b1=r(4,4),critic_b2=r(4,4),critic_out=r(21,4),
                 belief_b1=r(5,4),belief_b2=r(2,5))
        priv,ret = r(3,2),r(3)
        y = r(3,4).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(lambda x:p.aux(w,x,priv,ret), (y,)))
        w['belief_b2'].zero_()
        w['critic_out'].zero_()
        b,c,v = p.aux(w,y,priv,ret)
        torch.testing.assert_close(b,priv.square().mean(1)/4)
        torch.testing.assert_close(c,torch.full_like(c,.5*math.log(21)))
        torch.testing.assert_close(v,torch.zeros_like(v))

    def test_residual_projection(self):
        f = torch.rand(7,11,dtype=torch.double)
        w = torch.randn(8,11,dtype=torch.double,requires_grad=True)
        h = torch.randn(7,8,dtype=torch.double)
        actor = torch.randn(165,8,dtype=torch.double)
        raw = (h+f@w.T)@actor.T
        lp,_ = p.actor(raw,torch.ones(7,277,dtype=torch.bool),torch.tensor([[50,9,2]]*7))
        c = torch.randn(7,dtype=torch.double)
        g, = torch.autograd.grad(-lp.sum(),raw,retain_graph=True)
        direct, = torch.autograd.grad(-lp@c,w)
        torch.testing.assert_close(((g*c[:,None])@actor).T@f,direct)

    def test_paired_replay(self):
        a = np.random.default_rng(56).normal(size=(768,128))
        a[:,-1] = 0
        group = p.rm.pools(np.random.default_rng(78),False)[0]
        rng = np.random.default_rng(100)
        probs = p.rm.distribution(a[group])
        ix = rng.choice(192,96,replace=True,p=probs)
        rng.choice(192,96,replace=True)
        replay = np.random.default_rng(100)
        rows,coeff = p.draw(a,group,replay)
        self.assertEqual(rng.random(),replay.random())
        np.testing.assert_array_equal(rows, group[ix])
        for b in (.2,1.):
            self.assertTrue((coeff[b,'masked'].view(96,128)[:,-1]==0).all())
            x = a[group,:127]
            expected = (x[ix]-x.mean())/(x.std(ddof=1)+1e-8)/(96*127)/(192*probs[ix,None])**b
            np.testing.assert_allclose(coeff[b,'pool'].view(96,128)[:,:-1].numpy(),expected,rtol=1e-6)

    def test_muon_controls(self):
        old,base = torch.randn(2,12,12,dtype=torch.double)
        torch.testing.assert_close(p.muon(7*old),p.muon(old))
        x = p.muon_controls(base,old,7*old)
        np.testing.assert_allclose(x['total'],x['gain_only'])
        self.assertGreater(x['total'][2],.1)
        self.assertLess(x['direction_only'][2],1e-11)
        self.assertLess(x['residual_after_gain'][2],1e-11)
        x = p.muon_controls(base,old,-old)
        self.assertLess(x['gain_only'][2],1e-11)
        np.testing.assert_allclose(x['total'],x['direction_only'])


if __name__=='__main__':
    unittest.main()
