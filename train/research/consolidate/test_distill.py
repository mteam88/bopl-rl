import unittest
import torch

import distill as d


class TestDistillation(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.basis = d.v4.fourier_aim_matrix(4)

    def test_joint(self):
        # Independent reference: enumerate the full joint using the native
        # decoder for every chord, including locked and release masks.
        t, s = torch.randn(2, 6, 166)
        m = torch.rand(6,277) > .25
        m[:,[0,256,272]] = True
        m[0,256:] = False
        m[0,[271,272]] = True
        decoder = d.v4.PolicyV4.__new__(d.v4.PolicyV4)
        decoder.aim_ar, decoder.aim_fourier, decoder.width = 1,4,165

        def reference(z):
            decoded = [decoder.game_logits(z, torch.full((6,),i))[0] for i in range(16)]
            aim = torch.stack(decoded,1)[:,:,:256].masked_fill(~m[:,None,:256], -1e30).softmax(-1)
            button, hold = decoded[0][:,256:].masked_fill(~m[:,256:], -1e30).split([16,5],-1)
            return aim[:,:,:,None]*button.softmax(-1)[:,:,None,None]*hold.softmax(-1)[:,None,None,:]

        a,b = reference(t), reference(s)
        expected = (a*(a.clamp_min(1e-35).log()-b.clamp_min(1e-35).log())).sum((1,2,3))
        actual = d.joint(t,s,m,self.basis)
        torch.testing.assert_close(expected, actual.sum(-1))
        self.assertEqual(actual[0,:2].sum(), 0)
        torch.testing.assert_close(d.joint(t,t,m,self.basis),torch.zeros_like(actual))

    def test_history(self):
        w = d.v4.init_weights(32, aim_ar=1, ffn_dim=32)
        policy = d.v4.PolicyV4(w,32,aim_ar=1,ffn_dim=32)
        x = torch.randn(19,3,policy.obs_size)
        state = policy.initial(3)
        raw = []
        for row in x:
            y,state = policy.trunk(row,state)
            raw.append(y @ policy.w['actor'].T)
        torch.testing.assert_close(d.labels(policy,x),torch.stack(raw),atol=2e-5,rtol=1e-4)

    def test_locked_aim(self):
        t = torch.zeros(1,165)
        s = t.clone().requires_grad_()
        m = torch.ones(1,277,dtype=torch.bool)
        m[:,256:] = False
        m[:,[258,272]] = True
        t[0,18] = 5.
        loss = d.joint(t,s,m,self.basis).sum()
        loss.backward()
        self.assertGreater(loss,0)
        self.assertGreater(s.grad[0,18].abs(),0)
        self.assertEqual(s.grad.count_nonzero() - s.grad[:,18:27].count_nonzero(),0)


if __name__ == '__main__':
    unittest.main()
