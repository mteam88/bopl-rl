import unittest
import numpy as np
from scipy.optimize import approx_fprime
from fit import BITS, CODES, effects, joint, loss, targets, timing, tv


class Projection(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(217)
        self.raw = self.rng.normal(size=(64,165))
        self.ready = (np.repeat(np.arange(8),8)[:,None] & (BITS//2))!=0
        release = 2*np.tile(np.arange(8),8)
        self.m = (release[:,None] & np.arange(16))==0
        self.p,self.dst,self.u,self.t = targets(self.raw,self.m,self.ready)

    def test_all_ready_release_combinations(self):
        for i in range(64):
            expect = np.zeros(8)
            for code in range(16):
                bits = [b for b in BITS if code & b]
                slot = next((b for b,ok in zip(BITS,self.ready[i]) if ok and b in bits),bits[0] if bits else 0)
                idx = list(CODES).index(slot+(code&1))
                self.assertEqual(idx,self.dst[i,code])
                expect[idx] += self.p[i,code]
            np.testing.assert_allclose(self.t[i],expect)
            for j in (0,1):
                v = self.u[i,2+j::2][self.m[i,BITS+j]]
                if len(v): self.assertEqual(v.min(),v.max())
        np.testing.assert_allclose(timing(self.t),timing(self.u))
        self.assertFalse(self.u[~self.m[:,CODES]].any())
        np.testing.assert_allclose(effects(self.t,self.ready).sum(1),1.)

    def test_masked_gradients(self):
        x = self.rng.normal(size=(64,4))
        transform = self.rng.normal(size=(4,4))
        base = np.where(self.m[:,CODES],self.raw[:,144+CODES],-np.inf)
        for tied,target,n in [(True,self.u,2),(False,self.t,6)]:
            fg = loss(x,base,target,transform,tied)
            v = self.rng.normal(size=n*4)
            np.testing.assert_allclose(fg(v)[1],approx_fprime(v,lambda w:fg(w)[0],1e-7),atol=3e-6,rtol=1e-5)

    def test_joint_marginal_and_aim(self):
        qs = dict(t=self.t,u=self.u)
        out = joint(self.raw,self.p,self.dst,qs,np.zeros((9,256)))
        np.testing.assert_allclose(out['t'],0,atol=1e-14)
        np.testing.assert_allclose(out['u'],tv(self.t,self.u),atol=1e-14)
        changed = joint(self.raw,self.p,self.dst,qs,self.rng.normal(size=(9,256)))
        self.assertGreater(changed['t'].mean(),.1)
        self.assertTrue((changed['u']>=out['u']-1e-12).all())


if __name__=='__main__': unittest.main()
