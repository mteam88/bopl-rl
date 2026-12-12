"""Tiny synthetic CPU fixtures only. No artifact reads."""
import itertools
import unittest

from train.research.bcv import check as c
from train.research.bcv.check import np,torch


class Bcv(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(811)

    def test_all_legal_actions_cancel_and_match_autograd(self):
        raw = self.r.normal(size=165)
        q = self.r.normal(size=17)
        legal = [[0,1,7,255],[2,4,15],[0,3]]
        actions = np.array(list(itertools.product(*legal)))
        n = len(actions)
        mask = np.zeros((n,277),bool)
        for off,choices in zip((0,256,272),legal):
            mask[:,np.array(choices)+off] = True
        raw = np.tile(raw,(n,1))
        s,p = c.score(raw,mask,actions)
        state,chord = c.corrections(s,p,np.tile(q,(n,1)),actions[:,1])
        x = torch.tensor(raw,requires_grad=True)
        lp,_ = c.gp.actor(x,torch.tensor(mask),torch.tensor(actions))
        prob = lp.detach().exp().numpy()
        self.assertAlmostEqual(prob.sum(),1.)
        btn = x[:,144:160].masked_fill(~torch.tensor(mask[:,256:272]),-torch.inf).softmax(1)
        aug = -lp*torch.tensor(q[1:][actions[:,1]]) + btn@torch.tensor(q[1:])
        for target,actual in ((lp,s),(aug,chord)):
            derivative, = torch.autograd.grad(target.sum(),x,retain_graph=True)
            np.testing.assert_allclose(actual,derivative.numpy(),atol=1e-14)
        for actual in (s,state,chord):
            np.testing.assert_allclose(prob@actual,0,atol=1e-14)
        const = np.full((n,17),2.)
        u,v = c.corrections(s,p,const,actions[:,1])
        np.testing.assert_allclose(u,v,atol=1e-14)
        actions[0,0] = 200
        with self.assertRaises(AssertionError):
            c.score(raw,mask,actions)

    def test_ridge_only_observed_and_bootstrap_omitted(self):
        y = np.ones((128,2,1)); a = self.r.normal(size=(128,2))
        act = np.zeros((128,2,3)); act[:,1,1] = 5
        d = dict(y=y,adv=a,actions=act,mask=np.ones((128,2,277),bool))
        w,_,counts = c.fit(d)
        for i in (0,127):
            d['mask'][i,1,261] = False
            with self.assertRaises(AssertionError):
                c.fit(d)
            d['mask'][i,1,261] = True
        self.assertEqual(counts[0],127); self.assertEqual(counts[5],127)
        np.testing.assert_allclose(w[:,0],a[:-1].sum()/(1+254*2))
        np.testing.assert_allclose(w[:,6],a[:-1,1].sum()/(1+127*2))
        np.testing.assert_equal(w[:,3],0.)
        np.testing.assert_allclose(c.features(np.array([[3.,4.]])),[[.6,.8,1.]])

    def test_game_and_ffn_aggregation(self):
        d = np.zeros((6,2)); d[[1,4]]=1
        self.assertEqual(c.games(d),[slice(0,2),slice(2,5)])
        d[0,0] = 1
        with self.assertRaises(AssertionError):
            c.games(d)
        g = self.r.normal(size=(4,3,2,165)); y = self.r.normal(size=(6,5))
        f = self.r.normal(size=(6,7)); w = self.r.normal(size=(165,5))
        head,ff = c.matrices(g,y,f,w)
        for k,delta in enumerate((0,g[2],g[3])):
            gg = (g[0]+delta).reshape(6,165)
            np.testing.assert_allclose(head[k],gg.T@y)
            np.testing.assert_allclose(ff[k],(gg@w).T@f,atol=1e-12)

    def test_game_meta_serializable(self):
        d = dict(done=np.array([[1,1],[1,1],[0,0]]), h=np.zeros((3,2,512),np.float32),
                 y=np.zeros((3,2,512),np.float32),raw=np.zeros((3,2,166),np.float32))
        w = dict(actor=torch.zeros(165,512),ffn_in=torch.zeros(1,512),ffn_out=torch.zeros(512,1))
        _,meta = c.game_grams(d,np.zeros((4,3,2,165)),w)
        self.assertEqual(c.json.loads(c.json.dumps(meta))['trailing_joint'],1)

    def test_gram_trace_and_resampling(self):
        x = self.r.normal(size=(3,9,13)); gram = x@x.transpose(0,2,1)
        ids = self.r.integers(9,size=(10,9)); counts = np.array([np.bincount(i,minlength=9) for i in ids])
        truth = np.array([np.var(x[:,i],axis=1,ddof=1).sum(1) for i in ids])
        np.testing.assert_allclose(c.traces(gram,counts),truth)
        g = np.stack([gram[0],gram[0]*.9,gram[0]*.8])
        result = c.summarize(g,counts)
        np.testing.assert_allclose(result['vs_state']['ci95'],8/9)
        self.assertTrue(all(c.gates(result,result,dict(vs_raw=.9)).values()))
        self.assertFalse(all(c.gates(result,result,dict(vs_raw=1.)).values()))
        with self.assertRaises(ValueError):
            c.summarize(g*0,counts)

    def test_replay_matches_explicit_repeat_and_full_inverse(self):
        a = self.r.normal(size=(4,5)); a[:,-1] = 0; a[2] *= 10
        ids = np.array([[2,1,2],[0,3,0]])
        s = self.r.normal(size=(4,5,6)); y = self.r.normal(size=(4,5,3))
        cv = self.r.normal(size=(2,4,5,6)); cv[:,:,-1] = 0
        terms = np.stack([a[:,:,None]*s,s,*cv]); sd = .7
        out = c.replay_pool(a,ids,sd,terms,y)
        p = c.rm.distribution(a)
        for j,idx in enumerate(ids):
            z = c.rm.normalized(a[idx],False)
            w = c.rm.coefficients(z,p,idx,.2,False)
            base = np.einsum('nt,ntd,nth->dh',w,s[idx],y[idx])
            np.testing.assert_allclose(out[0,j],base.ravel())
            for k in range(2):
                dx = np.einsum('n,ntd,nth->dh',1/(4*p[idx]),cv[k,idx],y[idx])/(3*5*sd)
                np.testing.assert_allclose(out[k+1,j],(base+dx).ravel())


if __name__=='__main__':
    unittest.main()
