import unittest
import check as r
from check import np


class Shift(unittest.TestCase):
    def test_enumerate_joint(self):
        rng = np.random.default_rng(129)
        for release in range(0, 16, 2):
            for scale in (0., 1., 7.):
                b, h, aim = [rng.normal(size=s)*scale for s in (16,5,(16,256))]
                def p(x):
                    w = np.exp(x)
                    return w/w.sum(axis=-1,keepdims=True)
                # Independent enumeration; 16 different conditional angle laws.
                old = p(np.where(np.arange(16)&release,-np.inf,b))[:,None,None]*p(aim)[:,:,None]*p(h)
                new = p(b)[:,None,None]*p(aim)[:,:,None]*(np.arange(5)==0)
                repeat,longer,tv = r.shift(b,h,release)
                self.assertAlmostEqual(repeat,new[(np.arange(16)&release)>0].sum())
                self.assertAlmostEqual(longer,old[:,:,1:].sum())
                self.assertAlmostEqual(tv,.5*np.abs(old-new).sum())

    def test_tiny_duration(self):
        repeat,longer,tv = r.shift(np.zeros(16),[0,-60,-61,-62,-63],0)
        self.assertEqual(repeat,0)
        self.assertGreater(longer,0)
        self.assertEqual(longer,tv)

    def test_singleton_consumes_uniform(self):
        x = np.zeros(5,np.float32)
        a,b = r.uniforms(812),r.uniforms(812)
        self.assertEqual(r.draw(next(a),x,[1,0,0,0,0]),0)
        r.draw(next(b),x,[1]*5)
        self.assertEqual(next(a),next(b))


if __name__=='__main__':
    unittest.main()
