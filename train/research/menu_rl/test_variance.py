import unittest
import numpy as np
import selector as s
import variance as v
from replay_check import validate_rows


class Variance(unittest.TestCase):
    def test_controls(self):
        rng = np.random.default_rng(891)
        t = dict(gate=rng.normal(size=(7,s.K)), rank=rng.normal(size=(7,3,s.D-s.K)),
                 idx=rng.integers(4,size=7), n=np.arange(7)*100)
        c = v.controls(t,1)
        self.assertEqual(c.shape,(14,s.D))
        empty = {k:a[:0] for k,a in t.items()}
        np.testing.assert_array_equal(v.controls(empty,0),0)
        # Conditioning on a prefix, marginalizing the final choice adds zero.
        prefix = {k:a[:-1] for k,a in t.items()}
        mean = np.zeros_like(c)
        for i,p in enumerate([1-s.INITIAL]+[s.INITIAL/3]*3):
            t['idx'][-1] = i
            mean += p*v.controls(t,1)
        np.testing.assert_allclose(mean,v.controls(prefix,1),atol=1e-13)

    def test_regression(self):
        rng = np.random.default_rng(31)
        x = rng.normal(size=(36,4,5))
        beta = rng.normal(size=4)
        y = np.einsum('nkd,k->nd',x,beta)+rng.normal(size=5)
        np.testing.assert_allclose(v.fit(x,y,0),beta,atol=1e-12)
        x[:,0] = 0
        self.assertEqual(v.fit(x,y)[0],0.)

    def test_replay(self):
        obs, y = np.zeros((1,4836),'f'), np.zeros((1,512),'f')
        opts, lp = np.zeros((4,3),int),np.zeros((4,3),'f')
        gate, rank = s.features(obs[0],-.5,opts,lp)
        t = np.array([(1,gate,rank,opts,lp)], dtype=[('n',int),('gate',float,s.K),
                     ('rank',float,rank.shape),('menu',int,(4,3)),('logp','f',(4,3))])
        val = np.array([0.,-.5,1.])
        args = dict(decisions=2,reward=1),t,obs,y,val
        validate_rows(*args)
        for a,i in [(obs,(0,4764)),(y,(0,0)),(val,1),(val,2),(obs,(0,103))]:
            old = a[i]
            a[i] = np.nan if a is y else 2.
            with self.assertRaises(AssertionError):
                validate_rows(*args)
            a[i] = old


if __name__ == '__main__':
    unittest.main()
