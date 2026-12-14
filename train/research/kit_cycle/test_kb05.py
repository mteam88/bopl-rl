"""KB05 eligibility, single-action edit, and invariants. Synthetic only."""
import unittest

import numpy as np
import kb05 as q
from kb05 import torch


def sample():
    tape = np.zeros((150,10,24),np.int32)
    tape[:,:,6:9] = [4,37,26]
    tape[:,:,9:12] = 1
    tape[:,:,22:] = 65535
    tape[2,:,1] = 15
    tape[2,:,0] = 93
    return tape


class Mock:
    def init_state(self,n):
        return 0

    def act(self,obs,mask,state,**kwargs):
        return obs,state+1


class Fork(unittest.TestCase):
    def test_eligibility(self):
        a = sample()
        a[1,1,12] = 1
        a[2,2,2] = 1
        a[2,3,22] ^= 1<<3
        a[2,4,22] ^= 1<<9
        a[2,5,11] = 0
        a[2,6,6] = -1
        a[2,7,1] = 3
        a[2,8:,1] = 0
        a[74,8,1] = a[75,9,1] = 10
        a[2,0,13] = 1  # current activation does not disqualify
        np.testing.assert_array_equal(q.roots(a,[4,37,26]),[2,-1,-1,-1,-1,-1,-1,-1,74,-1])

    def test_packet(self):
        a = sample()
        idx = np.full(10,-1)
        idx[0] = idx[3] = 2
        mask = torch.ones((10,277),dtype=torch.uint8)
        actor = q.Choose(Mock(),a,idx,8)
        state = actor.init_state(10)
        for t in range(6):
            original = torch.from_numpy(a[t,:,:3]).float()
            packet,state = actor.act(original,mask,state)
            expected = original.clone()
            if t==2:
                expected[[0,3],1] = 9
            self.assertTrue(torch.equal(packet,expected))
            self.assertTrue(np.array_equal(original.numpy(),a[t,:,:3]))
            self.assertEqual(state,t+1)
        actor.t = 2
        mask[0,265] = 0
        with self.assertRaisesRegex(ValueError,'legality'):
            actor.act(torch.from_numpy(a[2,:,:3]),mask,state)

    def test_pairing(self):
        a = sample()
        idx = np.full(10,-1)
        idx[1] = 2
        base = dict(tape=a,ticks=np.full(10,600),result=np.full(10,3))
        b = a.copy()
        b[2,1,1] = 3
        b[2,1,12:22] = 1
        b[3,1,4] = 5
        q.compare(base,dict(base,tape=b),idx,2)
        for i,j,col in [(1,1,0),(2,1,0),(2,1,1),(2,1,3),(2,1,4),(2,1,23),(7,6,1)]:
            bad = b.copy()
            bad[i,j,col] ^= 1
            with self.assertRaises(ValueError):
                q.compare(base,dict(base,tape=bad),idx,2)


if __name__=='__main__':
    unittest.main()
