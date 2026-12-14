"""KB06 synthetic extraction, causal timing, lane identity and dispatch tests."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import kb06 as q
import check_kb06 as audit
from test_check_kb06 import sample


class TestIntervention(unittest.TestCase):
    def test_trigger(self):
        for kit in audit.c.ORDERS['bow']:
            tape,active = sample(kit)
            self.assertEqual(q.opportunity(tape,active,kit),('eligible',149))
            for col,value in [(9+kit.index(4),0),(1,15),(2,1),(22,32767)]:
                changed = tape.copy()
                changed[149,col] = value
                self.assertEqual(q.opportunity(changed,active,kit)[1],-1)
            active[75] = -1
            self.assertEqual(q.opportunity(tape,active,kit),('ambiguous',-1))
            active[75] = 0
            self.assertEqual(q.opportunity(tape,active,kit),('eligible',75))
            tape[75,2] = 2
            self.assertEqual(q.opportunity(tape,active,kit),('long_hold',-1))
            tape[75,2] = 0
            # No post-step information from the edited window can change eligibility.
            tape[75:,12:22] = 9
            self.assertEqual(q.opportunity(tape,active,kit),('eligible',75))
            tape[74,12+kit.index(4)] = 1
            self.assertEqual(q.opportunity(tape,active,kit)[1],-1)

    def test_flags(self):
        obs = np.zeros((248,4836),np.float32)
        slots = obs[:,q.gpu.layout.V4_SLOT_OFFSET:q.gpu.layout.V4_ENTITY_OFFSET].reshape(248,24,18)
        row = np.zeros((248,24),np.int32)
        kit = [37,4,26]
        row[:,6:9] = kit
        slots[:,:3,:2] = 1
        slots[:,:3,3] = [1,0,.5]
        slots[:,:3,17] = [26,37,4]
        slots[0,0,8] = 1
        row[2,22] = -1
        row[3,6] = 5
        slots[4,3,:2] = 1
        np.testing.assert_array_equal(q.drill_flags(obs,row,kit)[:5],[1,0,-1,-1,-1])
        slots[1,0,7] = 1
        with self.assertRaisesRegex(ValueError,'timer flags'):
            q.drill_flags(obs,row,kit)

    def test_add(self):
        t = 3
        tape = np.zeros((5,2,24),np.int32)
        tape[:,:,22:] = 65535
        tape[t,0,:6] = [19,11,0,157,12,0]
        base = dict(tape=tape,active=np.zeros((5,2),np.int8),ticks=np.array([20,20]),result=np.array([0,2]))
        indices = np.array([t,-1])
        packet = q.torch.from_numpy(tape[t,:,:3])
        mask = np.ones((2,277),np.uint8)
        result = q.intervene(packet,mask,base,indices,t,4)
        np.testing.assert_array_equal(result.numpy(),[[19,15,0],[0,0,0]])
        self.assertEqual(packet[0,1],11)
        add = deepcopy(base)
        add['tape'][t,:,:3] = result.numpy()
        add['tape'][t,0,13] = 1
        add['result'][0] = 1
        kit = [26,4,37]
        q.compare(base,add,indices,kit)
        mask[0,271] = 0
        with self.assertRaisesRegex(ValueError,'illegal edit'):
            q.intervene(packet,mask,base,indices,t,4)
        for j,lane,col in [(0,0,22),(t,0,3),(t,0,0),(t,0,1),(t,0,2),(t,0,11),(4,1,1)]:
            wrong = deepcopy(add)
            wrong['tape'][j,lane,col] ^= 1
            with self.assertRaises(ValueError):
                q.compare(base,wrong,indices,kit)

    def test_design(self):
        tasks = q.design()
        self.assertEqual(tasks,list(audit.fixtures()))
        self.assertEqual(q.digest(tasks),q.SCHEDULE)
        self.assertEqual(q.digest(q.k.design()),q.k.SCHEDULE)

    def test_order(self):
        from kb06_order import summarize
        from test_kb06_metrics import panel
        stream = (x if x['order']>=3 else dict(x,root=-1,add=x['base']) for x in panel())
        group = summarize(stream)['all']
        self.assertEqual(group['drill_earlier']['edits'],1116)
        self.assertEqual(group['bow_earlier']['edits'],0)
        diff = group['drill_earlier_minus_bow_earlier_pp']
        self.assertEqual(diff['edits'][0],75)
        self.assertEqual(diff['drill_first'],[0,0])
        self.assertEqual(diff['change'][0],12.5)
        self.assertAlmostEqual(diff['change'][1],1.96*12.5/123**.5)

    def test_dispatch(self):
        # All file writes go to a temporary tree. Exercise every raw hash,
        # both score implementations, and refusal of an existing reservation.
        def library(out):
            os.environ.update(q.k.r.environment(out),BOPL_GPU_EVAL_LIB=str(q.k.LIB))
            return None

        def invented(lib,kw,rival,players,base):
            kit = kw['a_kits'][0]
            bow,drill = kit.index(4),kit.index(26)
            tape = np.full((2700,248,24),-1,np.int32)
            tape[:2] = 0
            tape[:2,:,6:9] = kit
            tape[:2,:,9:12] = 1
            tape[:2,:,22:] = 65535
            tape[0,0,12+drill] = 1
            active = np.full((150,248),-1,np.int8)
            active[:2] = 0
            result = np.zeros(248,np.int32)
            if base is not None:
                tape[1,0,1] = 2<<bow
                tape[1,0,12+bow] = 1
                result[0] = 1
            return dict(tape=tape,ticks=np.full(248,8,np.int32),result=result,active=active)

        with TemporaryDirectory() as tmp,patch.dict(os.environ),redirect_stdout(io.StringIO()), \
                patch.object(q,'OUT',Path(tmp)/'mock'),patch.object(audit,'ROOT',q.OUT), \
                patch.object(q.k,'library',library),patch.object(q,'play',invented), \
                patch.object(q.k,'actors',lambda paths:{k:dict(actor=None) for k in paths}):
            plan = q.spec()
            pin = q.digest(plan)
            audit.validate_plan(plan,pin)
            q.launch(plan,pin)
            seal = q.h.sha(q.OUT/'complete.json')
            summary = audit.verify(pin,seal)
            self.assertEqual(summary['all']['edits'],12)
            self.assertEqual(summary['all']['better'],12)
            with self.assertRaises(FileExistsError):
                q.launch(plan,pin)
            with self.assertRaises(AssertionError):
                audit.verify(pin,'0'*64)


if __name__=='__main__':
    unittest.main()
