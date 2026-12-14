"""Synthetic capture to closure and independent replay. No simulator calls."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import kb04 as k
import check_kb04 as independently


def fake_play(lib,kw,rival,actors=None,replay=None):
    tape = np.zeros((150,248,24),np.int32)
    tape[:,:,6:9] = kw['a_kits'][0]
    tape[:,:,22:] = 65535
    tape[1:,:3] = -1
    ticks = np.full(248,600,np.int32)
    ticks[:3] = [1,2,4]
    result = np.full(248,3,np.int32)
    result[:3] = [0,1,2]
    return dict(tape=tape,ticks=ticks,result=result)


def fake_library(folder):
    os.environ.update(k.r.environment(folder),BOPL_GPU_EVAL_LIB=str(k.LIB))
    return object()


class Run(unittest.TestCase):
    def test_design(self):
        tasks = k.design()
        self.assertEqual(tasks,list(independently.fixtures()))
        self.assertEqual(len(tasks),36)
        seeds = set()
        counters = set()
        for _,_,_,_,kw,_ in tasks[::18]:
            fixtures = k.h.schedule(kw)[::2]
            here = {m['map'] for m in fixtures if kw['b_kits'][m['pair']]==k.r.COUNTER[1]}
            self.assertEqual(len(here),31)
            self.assertTrue(here.isdisjoint(counters))
            counters |= here
            seeds.update(x['seed'] for x in fixtures)
        self.assertEqual(len(seeds),248)

    def test_closure(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ), redirect_stdout(io.StringIO()):
            out = Path(tmp)/'mock'
            with patch.object(k,'OUT',out), patch.object(independently,'ROOT',out), \
                    patch.object(k,'library',fake_library), patch.object(k,'play',fake_play), \
                    patch.object(k,'actors',lambda paths:{x:dict(actor=x) for x in paths}):
                plan = k.spec()
                pin = k.digest(plan)
                parity = [dict(gate='strided-fp32-exact-v1',a=plan['models'][key],
                               b=plan['models']['ordinary'],device='cpu',steps_per_seat=64,
                               rows=31744,max_abs=0.,seed=k.BASE+500000+1000*i)
                          for i,key in enumerate(k.PILOTS+k.RIVALS)]
                with patch.object(k,'preflight',return_value=parity):
                    with self.assertRaisesRegex(ValueError,'drift'):
                        k.launch(plan,'bad')
                    self.assertFalse(out.exists())
                    k.launch(plan,pin)
                    with self.assertRaises(FileExistsError):
                        k.launch(plan,pin)
                seal = k.h.sha(out/'complete.json')
                k.verify(plan,pin,seal)
                self.assertEqual(independently.verify(pin,seal)['games'],8928)
                with self.assertRaisesRegex(ValueError,'seal'):
                    k.verify(plan,pin,'bad')
                with (out/'dc_0_ordinary.npz').open('ab') as stream:
                    stream.write(b'changed')
                with self.assertRaisesRegex(ValueError,'tape hash'):
                    k.verify(plan,pin,seal)
                with self.assertRaises(AssertionError):
                    independently.verify(pin,seal)


if __name__=='__main__':
    unittest.main()
