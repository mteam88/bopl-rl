import unittest
import numpy as np
from check import choices, metrics, equal


class Test(unittest.TestCase):
    def test_legal(self):
        for disallowed in range(0,16,2):
            mask=(np.arange(16)&disallowed)==0
            for ready_bits in range(0,16,2):
                ready=[ready_bits&b for b in (2,4,8)]
                for code in range(2,16):
                    if not mask[code]: continue
                    slots,full,first=choices(code,ready,mask)
                    self.assertEqual(full,(14^disallowed)+(code&1))
                    self.assertTrue(all(mask[x] and x%2==code%2 for x in slots.values()))
                    self.assertEqual(first,next(b for b in (2,4,8) if b&(code&ready_bits or code))+(code&1))

    def test_skip_or_loss(self):
        a={0:(0,0,0),2:(1,0,0),4:(0,1,0),8:(0,0,0),12:(0,1,0),14:(1,1,0)}
        f=lambda c:metrics(c,(1,1,1),[True]*16,a.__getitem__)
        self.assertEqual(f(12)['skipped_lower_unpressed'],1)
        self.assertEqual(f(12)['priority_miss_active'],0)
        self.assertEqual(f(14)['no_match_active'],1)
        self.assertEqual(f(14)['priority_loses_all'],0)
        self.assertEqual(f(8)['any_single_creates'],1)
        a[0]=a[2]
        self.assertNotIn('choice',f(12))

    def test_bitwise(self):
        with self.assertRaises(AssertionError): equal(np.array([0.]),np.array([-0.]),'sign')


if __name__=='__main__': unittest.main()
