from collections import Counter
from itertools import permutations
import unittest
from unittest.mock import patch

import balanced_student as s
from balanced_student import torch


class Study(unittest.TestCase):
    def test_schedule(self):
        seeds = set()
        by_order = [Counter(),Counter()]
        for i in range(18):
            kw = s.batch(i)
            self.assertEqual(kw['max_ticks'],2560 if i%3==2 else 640)
            self.assertEqual((kw['delay_a'],kw['delay_b'],kw['use_bf16']),(0,0,False))
            rows = s.h.schedule(kw)
            self.assertEqual(len(rows),248)
            for j,(a,b) in enumerate(zip(rows[::2],rows[1::2],strict=True)):
                self.assertEqual((a['side'],b['side']),(0,1))
                self.assertEqual(a['kits'],b['kits'][3:]+b['kits'][:3])
                self.assertEqual(a['a_kit'],b['a_kit'])
                self.assertEqual(a['seed'],b['seed'])
                self.assertIn(a['map'],s.h.TRAIN)
                seeds.add(a['seed'])
                if j<64:
                    group = j//32
                    by_order[group][tuple(a['a_kit'])] += 1
                    if j%32<8:
                        self.assertEqual(a['kits'][3:],s.r.COUNTER[group])
                else:
                    self.assertNotIn(sorted(a['a_kit']),list(map(sorted,s.r.FILM)))
        self.assertEqual(len(seeds),18*124)
        for counts,kit in zip(by_order,s.r.FILM,strict=True):
            self.assertEqual(counts,Counter({x:96 for x in permutations(kit)}))

    def test_holdout_and_routes(self):
        with patch.object(s.oracle,'nominate',side_effect=['specialist','joint']):
            self.assertEqual(s.routes({}),dict(roll='roll',bow='joint',rehearsal='founder'))
        with patch.object(s.oracle,'nominate',side_effect=[None,'specialist']):
            self.assertEqual(s.routes({}),dict(roll='founder',bow='bow',rehearsal='founder'))
        with patch.object(s.oracle,'nominate',return_value=None),self.assertRaises(ValueError):
            s.routes({})

    def test_integration(self):
        # Exercise the actual recurrent labels and optimizer on a small CPU policy.
        torch.manual_seed(11)
        d = s.r.d
        def make(w):
            return d.v4.PolicyV4(w,32,aim_ar=1,ffn_dim=32)
        teachers = {k:make(d.v4.init_weights(32,aim_ar=1,ffn_dim=32)) for k in s.balance.GROUPS}
        initial = teachers['rehearsal']
        flat = torch.nn.Parameter(initial.flat.clone())
        opt = torch.optim.Adam([flat],lr=8e-6)
        obs = torch.randn(3,248,initial.obs_size)
        mask = torch.ones(3,248,277,dtype=torch.bool)
        active = torch.ones(3,248,dtype=torch.bool)
        active[-1,64:128] = False
        with patch.object(s.r,'SLICES',dict(s.balance.layout())):
            target = s.r.teach((obs,mask,active),teachers)
        for k,sl in s.balance.layout():
            torch.testing.assert_close(target[:,sl],d.labels(teachers[k],obs[:,sl]))
        weight,order = s.balance.balanced(active,torch.Generator().manual_seed(1))
        d.pass_once(make(flat),opt,(obs,mask,weight),target,order)
        self.assertTrue(torch.isfinite(flat).all())
        self.assertFalse(torch.equal(flat,initial.flat))


if __name__=='__main__':
    unittest.main()
