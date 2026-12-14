import unittest
import threat as t
from threat import torch, gpu


class ReleaseTest(unittest.TestCase):
    def test_selector(self):
        obs = torch.zeros(12,4836)
        m = torch.ones(12,277)
        act = torch.tensor([[95,15,0]]*12)
        j = gpu.layout.V4_SLOT_OFFSET+18
        obs[:,j+1] = obs[:,j+8] = 1
        obs[:,j+17] = 28
        k = gpu.layout.V4_ENTITY_OFFSET
        obs[:,[k+2,k+8,k+18]] = 1
        obs[:,k+21] = 10/32
        obs[:,k+33] = 6.68/64
        obs[1,k+33] = 7.82/64
        obs[2,j+8] = 0
        obs[3,k+26] = 1
        obs[4,k+47] = 10
        obs[5,k+8] = 0
        obs[6,k+21] = 9/32
        obs[7,k+18] = 0
        obs[8,j+17] = 14
        act[9,1] = 11
        act[10,2] = 1
        m[11,256] = 0
        self.assertEqual(t.trigger(obs,m,act).tolist(),[True]+[False]*11)


if __name__=='__main__':
    unittest.main()
