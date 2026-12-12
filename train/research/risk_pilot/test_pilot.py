import math
import unittest

import numpy as np
import torch

import extract as e
from student import Student, cutoff, credits


class Data(unittest.TestCase):
    def test_groups_and_thinning(self):
        self.assertEqual(set(e.SPLIT), set(range(124)))
        self.assertEqual([list(e.SPLIT.values()).count(k) for k in ('train','cal','test')], [80,20,24])
        ordinary = e.keep_mask(23, 10000, {}, 'train')
        expected = ordinary.copy()
        expected[[2, 99]] = True
        np.testing.assert_array_equal(e.keep_mask(23, 10000, [2, 99], 'train'), expected)
        self.assertTrue(0 < ordinary.sum() < 10000)
        for split in ('cal','test'):
            self.assertTrue(e.keep_mask(23, 10000, {}, split).all())

    def test_labels(self):
        kind, scores = e.targets([0,1,2], {1:([-1]*4,0), 2:([-1,0,-1,0],3)})
        np.testing.assert_array_equal(kind, [0,1,2])
        np.testing.assert_array_equal(scores[0], [-2]*4)
        with self.assertRaises(AssertionError):
            e.targets([0], {0:([-1,0,-1,1],1)})

    def test_no_truth(self):
        obs, y = np.zeros(4836), np.zeros(512)
        args = (obs, y, np.array([[i, 0, 1] for i in range(4)]), np.zeros((4,3)))
        self.assertEqual(e.encode(*args)[0].shape, (1028,))
        obs[4764] = 1
        with self.assertRaises(AssertionError):
            e.encode(*args)


class Policy(unittest.TestCase):
    def test_forward_and_loss(self):
        torch.manual_seed(0)
        ctx = torch.randn(3, 1028)
        menu = torch.tensor([[[255,15,4],[1,1,0],[2,3,1],[3,7,2]]]*3, dtype=torch.uint8)
        model = Student(ctx, e.THIN)
        _, z = model.gate(ctx, menu[:,0])
        pred = model.preference(z, menu[:,1:])
        torch.testing.assert_close(model.preference(z, menu[:,[2,3,1]]), pred[:,[1,2,0]])
        torch.testing.assert_close(model.risk(torch.zeros((1,3))), torch.tensor([1/66]))
        kind = torch.tensor([0,1,2], dtype=torch.int8)
        scores = torch.tensor([[-2]*4, [-1]*4, [-1,0,0,-1]], dtype=torch.int8)
        loss = model.loss(ctx, menu, kind, scores)
        scores[0] = 1  # ordinary rows have no ranking labels
        torch.testing.assert_close(model.loss(ctx, menu, kind, scores), loss)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertTrue(torch.isfinite(model.loss(ctx[:2],menu[:2],kind[:2],scores[:2])))
        scores[2,2] = -2
        with self.assertRaises(ValueError):
            model.loss(ctx, menu, kind, scores)

    def test_credits_and_abstention(self):
        a, u = credits(torch.tensor([0,2,2]), torch.tensor([[-2]*4,[-1,1,1,0],[-1,0,0,0]]),
                       torch.tensor([[1,1,0],[0,1,1],[1,0,1]]))
        torch.testing.assert_close(a, torch.tensor([0.,.5,1.]))
        torch.testing.assert_close(u, torch.tensor([0.,2/3,1.]))
        self.assertEqual(cutoff(torch.tensor([.5,.5]), torch.tensor([1.,0.])), math.inf)
        self.assertEqual(cutoff(torch.tensor([.25,.5,.75]), torch.tensor([1.,0.,1.])), .75)


if __name__ == '__main__':
    unittest.main()
