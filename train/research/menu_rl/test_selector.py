import unittest
import numpy as np
import selector as s
from signal_check import estimate


class Selector(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(10)
        self.g = rng.normal(size=(11, s.K))
        self.r = rng.normal(size=(11, 3, s.D-s.K))
        self.w = rng.normal(size=s.D)
        self.i = np.arange(11)%4

    def test_score_and_fisher(self):
        grad, f, logp = s.scores(self.w, self.g, self.r, self.i)
        for j, d in enumerate(np.eye(s.D)*1e-5):
            def val(w):
                return s.distribution(w, self.g, self.r)[2][np.arange(11), self.i]
            np.testing.assert_allclose((val(self.w+d)-val(self.w-d))/2e-5, grad[:,j], atol=1e-8)
        allz = np.stack([s.scores(self.w,self.g,self.r,self.i*0+i)[0] for i in range(4)], 1)
        np.testing.assert_allclose(np.einsum('ij,ijk->ik', np.exp(logp), allz), 0, atol=1e-12)
        np.testing.assert_allclose(np.einsum('ij,ijk,ijl->kl',np.exp(logp),allz,allz), f, atol=1e-12)

    def test_step(self):
        new, kl = s.update(self.w, self.w, self.g, self.r, self.i)
        self.assertTrue(0 < kl <= .005 and (new-self.w) @ self.w > 0)
        np.testing.assert_equal(s.update(self.w, self.w*0, self.g, self.r, self.i)[0], self.w)

    def test_initial_and_sham(self):
        p,q,l = s.distribution(np.zeros(s.D), self.g, self.r)
        np.testing.assert_allclose(p, s.INITIAL)
        np.testing.assert_allclose(q, 1/3)
        np.testing.assert_allclose(np.exp(l).sum(1), 1)
        p,q,_ = s.distribution(self.w, self.g, self.r, sham=True)
        np.testing.assert_equal(p, s.distribution(self.w, self.g, self.r)[0])
        np.testing.assert_allclose(q, 1/3)
        self.assertEqual([s.choose(.5,q[0],[u,v]) for u,v in [(.5,0),(.1,.1),(.1,.5),(.1,.999)]], [0,1,2,3])

    def test_order_and_rows(self):
        obs = np.zeros(4836, np.float32)
        obs[684:702] = [1,1,0,0,0,0,0,1,1,0,0,0,0,.4,0,0,0,7]
        obs[155:157] = [0,1]
        menu = np.array([[0,0,0],[1,2,1],[7,9,0],[55,7,2]])
        g,r = s.features(obs,-.3,menu,self.r[:4,0,:3])
        self.assertEqual(r.shape, (3,s.D-s.K))
        self.assertEqual(r[0,s.RANK.index('slot_ready')],1)
        self.assertEqual(r[0,s.RANK.index('aim_to_rival')],1)
        obs[4764:4812] = np.nan
        order = [0,3,1,2]
        a,b = s.features(obs,-.3,menu[order],self.r[order,0,:3])
        np.testing.assert_equal(a,g)
        np.testing.assert_equal(b,r[[2,0,1]])

    def test_pairs(self):
        def row(n):
            return dict(gate=self.g[:n], rank=self.r[:n], idx=self.i[:n])
        games = [row(n) for n in [0,0,5,8]]
        a = estimate(games, np.array([0,0,1,-1]))
        np.testing.assert_allclose(a['twin'], 2*a['plain'])
        np.testing.assert_equal(estimate(games,np.ones(4))['twin'],0)
        self.assertGreater(np.linalg.norm(a['twin']),0)


if __name__ == '__main__':
    unittest.main()
