"""Exercise target geometry, causal boundaries and the whole synthetic dispatch."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import kb07 as q
import check_kb07 as audit
from test_check_kb06 import short_batch
from test_check_kb07 import sample


class TestRelease(unittest.TestCase):
    def test_bearings(self):
        # All 255 direction codes, both sides of the wrapping bin, unavailable.
        theta = 2*np.pi*np.arange(255)/255
        obs = q.torch.zeros((256,4836))
        for delta in (0,.49,-.49):
            angles = theta + delta*2*np.pi/255
            obs[:255,155] = q.torch.tensor(np.sin(angles))
            obs[:255,156] = q.torch.tensor(np.cos(angles))
            np.testing.assert_array_equal(q.bearing(obs),np.r_[1:256,0])
        obs[0,155:157] = .5
        with self.assertRaisesRegex(ValueError,'relation'):
            q.bearing(obs)

    def test_eligibility(self):
        for kit in audit.c.ORDERS['bow']:
            one = sample(kit)
            def root():
                data = {k:v[:,None] for k,v in one.items()}
                result = q.roots(data,kit)[0]
                self.assertEqual(result,audit.trigger(**one,kit=kit))
                return result
            self.assertEqual(root(),149)
            one['tape'][149,12:22] = 2
            self.assertEqual(root(),149)
            for name,index,value in [('target',149,0),('target',149,23),('active',148,-1),
                                     ('active',149,-1),('tape',(148,2),1),('tape',(149,6),-1),
                                     ('tape',(149,1),15),('tape',(0,12+kit.index(4)),1)]:
                old = one[name][index]
                one[name][index] = value
                self.assertEqual(root(),-1)
                one[name][index] = old

    def test_single_edit(self):
        class Actor:
            def act(self,obs,mask,state,**kwargs):
                return packet, state
        packet = q.torch.tensor([[55.,1,0],[75,8,0]]).repeat(124,1)
        obs = q.torch.zeros((248,4836))
        obs[:,156] = 1
        mask = q.torch.ones((248,277))
        base = dict(tape=packet.numpy()[None].copy(),target=np.ones((1,248),np.int32))
        indices = np.full(248,-1,int)
        indices[0] = 0
        def run():
            probe = q.Seat(actor=Actor(),base=base,indices=indices)
            return probe.act(obs,mask,'state')
        result,state = run()
        self.assertEqual(state,'state')
        self.assertEqual(result[0].tolist(),[1,1,0])
        self.assertTrue(q.torch.equal(result[1:],packet[1:]))
        self.assertEqual(packet[0,0].item(),55)
        for x,index in [(mask,(0,1)),(base['target'],(0,0)),(base['tape'],(0,0,0))]:
            old = float(x[index])
            x[index] = 0
            with self.assertRaisesRegex(ValueError,'release'):
                run()
            x[index] = old

    def test_pairs(self):
        a = {key:np.stack([v,v],1) for key,v in sample([4,37,26]).items()}
        a.update(result=np.array([1,0]),ticks=np.array([602,602]))
        y = deepcopy(a)
        y['tape'][149,0,0] = 255
        y['tape'][149,0,13] = 1
        y['tape'][150,0] = -1
        y['ticks'][0] = 600
        q.compare(a,y,[149,-1])
        for key,index in [('target',(149,0)),('active',(148,0)),('tape',(149,0,0)),
                          ('tape',(149,0,3)),('tape',(149,0,22)),('tape',(148,0,16)),
                          ('result',1),('ticks',1),('tape',(150,1,0))]:
            bad = deepcopy(y)
            bad[key][index] ^= 1
            with self.assertRaises(ValueError):
                q.compare(a,bad,[149,-1])

    def test_dispatch(self):
        def library(out):
            os.environ.update(q.k.r.environment(out),BOPL_GPU_EVAL_LIB=str(q.k.LIB))

        def invented(lib,kw,rival,players,base):
            kit = kw['a_kits'][0]
            b = kit.index(4)
            batch = short_batch(kit)
            batch['target'] = np.full((150,248),-1,np.int32)
            batch['target'][:3] = 0
            batch['target'][1,1] = 127
            tape = batch['tape']
            tape[:3,0,1:3] = 0
            tape[:3,0,22] = 65535
            tape[0,1,1] = 2<<b
            tape[0,1,12+b] = 1
            tape[1,1,22] = sum(1<<i for i in range(16) if not i&(2<<b))
            if base is not None:
                tape[1,1,0] = 127
                batch['result'][1] = 0
            return batch

        with TemporaryDirectory() as tmp,patch.dict(os.environ),redirect_stdout(io.StringIO()), \
                patch.object(q,'OUT',Path(tmp)/'mock'),patch.object(audit,'ROOT',q.OUT), \
                patch.object(q.k,'library',library),patch.object(q,'collect',invented), \
                patch.object(q.k,'actors',lambda paths:{k:dict(actor=None) for k in paths}):
            plan = q.spec()
            pin = q.digest(plan)
            audit.validate_plan(plan,pin)
            q.launch(plan,pin)
            seal = q.h.sha(q.OUT/'complete.json')
            summary = audit.verify(pin,seal)
            self.assertEqual(summary['all']['edits'],12)
            self.assertEqual(summary['all']['worse'],12)
            with self.assertRaises(FileExistsError):
                q.launch(plan,pin)
            with self.assertRaises(AssertionError):
                audit.verify(pin,'0'*64)


if __name__=='__main__':
    unittest.main()
