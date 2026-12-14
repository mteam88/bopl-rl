import unittest
import torch
import balance


class Balance(unittest.TestCase):
    def test_long_games_do_not_dominate(self):
        # Very different family lengths and some individual late games.
        lengths = [640]*64+[1]*64+list(range(1,121))
        active = torch.arange(640)[:,None]<torch.tensor(lengths)
        w,order = balance.balanced(active,torch.Generator().manual_seed(50))
        self.assertEqual(sorted(order.tolist()),list(range(248)))
        self.assertTrue(torch.equal(w>0,active))
        for cols in order.split(31):
            self.assertEqual([int((cols<64).sum()),int((cols>=128).sum())],[8,15])
            for subset,mass in zip(cols.split([8,8,15]),[1.,1.,2.],strict=True):
                self.assertAlmostEqual(float(w[:,subset].sum()),mass,places=5)
                self.assertEqual(len(torch.unique(w[:,subset][active[:,subset]])),1)
            # Actual gradient of one pass_once-style normalized objective.
            y = torch.zeros(3,requires_grad=True)
            costs = torch.repeat_interleave(y,torch.tensor([8,8,15]))
            loss = (w[:,cols]*costs).sum()/w[:,cols].sum().clamp_min(1)
            loss.backward()
            torch.testing.assert_close(y.grad,torch.tensor([.25,.25,.5]))
        self.assertEqual(balance.counts(lengths),dict(roll=dict(decisions=40960,from_2220=5440),
            bow=dict(decisions=64,from_2220=0),rehearsal=dict(decisions=7260,from_2220=0)))

    def test_changed_order_and_bad_masks(self):
        a = torch.ones(10,248,dtype=torch.bool)
        rng = torch.Generator().manual_seed(1)
        order = balance.balanced(a,rng)[1]
        self.assertFalse(torch.equal(balance.balanced(a,rng)[1],order))
        self.assertTrue(torch.equal(balance.balanced(a,torch.Generator().manual_seed(1))[1],order))
        for bad in [a.float(),a[:,:247],~a]:
            with self.assertRaises(ValueError):
                balance.balanced(bad,rng)
        a[2,0] = False
        with self.assertRaises(ValueError):
            balance.balanced(a,rng)


if __name__=='__main__':
    unittest.main()
