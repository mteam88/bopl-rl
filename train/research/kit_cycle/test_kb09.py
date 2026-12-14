"""Eligibility, action routing and mock dispatch on a read-only KB08 copy."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import kb09 as q
import check_kb09 as audit
from test_kb04 import fake_library
from test_kb05 import Mock


def example():
    tape = np.zeros((150,8,24),np.int32)
    tape[:,:,6:9] = [2,9,20]
    tape[:,:,9:12] = 1
    tape[:,:,22:] = 65535
    tape[1,:,1] = 15
    tape[1,1,10] = 0
    tape[0,2,12] = 1
    tape[1,3,2] = 1
    tape[1,4,22] ^= 1<<5
    tape[1,5,9] = 0
    tape[1,6:,1] = 0
    tape[74,6,1] = tape[75,7,1] = 10
    return tape


class Intervention(unittest.TestCase):
    def test_roots(self):
        x = example()
        idx,bits,alt = q.roots(x,[2,9,20])
        np.testing.assert_array_equal(idx,[1,1,-1,-1,-1,-1,74,-1])
        np.testing.assert_array_equal(alt,[9,20,0,0,0,0,20,0])
        np.testing.assert_array_equal(bits['other'][idx>=0],[4,8,8])
        for j in range(x.shape[1]):
            self.assertEqual(audit.trigger(x[:,j],[2,9,20]),(idx[j],alt[j] or None))

    def test_choose(self):
        x = example()
        idx,bits,_ = q.roots(x,[2,9,20])
        actor = q.Choose(Mock(),x,idx,bits['other'])
        mask = q.k.torch.ones((8,277),dtype=q.k.torch.uint8)
        state = actor.init_state(8)
        out = x.copy()
        for t in range(76):
            packet,state = actor.act(q.k.torch.from_numpy(x[t,:,:3]),mask,state)
            out[t,:,:3] = packet.numpy()
        self.assertEqual(state,76)
        self.assertEqual(out[1,:,1].tolist(),[5,9,15,15,15,15,0,0])
        self.assertEqual(out[74,6,1],8)
        base = dict(tape=x,ticks=np.full(8,600),result=np.full(8,3))
        q.compare(base,dict(base,tape=out),idx,bits['other'])
        out[1,1,1] = 5
        with self.assertRaises(ValueError):
            q.compare(base,dict(base,tape=out),idx,bits['other'])

    def test_dispatch(self):
        # No simulator or actor inference. Hold all post-action fields fixed.
        def play(lib,kw,rival,actors=None,replay=None):
            order = q.metrics.ORDERS.index(tuple(kw['a_kits'][0]))
            file = q.parent.OUT/f'{rival}_{order}_mixed.npz'
            with np.load(file,allow_pickle=False) as archive:
                data = dict(archive)
            if replay is not None:
                data['tape'] = replay
            elif isinstance(actors[0],q.Choose):
                actor = actors[0]
                for j,t in enumerate(actor.indices):
                    if t>=0:
                        data['tape'][t,j,1] = (data['tape'][t,j,1]&1)|actor.bit[j]
            return data
        with TemporaryDirectory() as tmp,patch.dict(os.environ),redirect_stdout(io.StringIO()), \
                patch.object(q,'OUT',Path(tmp)/'synthetic'),patch.object(audit,'ROOT',q.OUT), \
                patch.object(q.k,'library',fake_library),patch.object(q.k,'play',play), \
                patch.object(q,'actors',return_value=dict(mixed=Mock(),dc=Mock(),r2=Mock())):
            spec = q.plan()
            pin = q.digest(spec)
            with self.assertRaisesRegex(ValueError,'arguments'):
                q.main(['launch','bad'])
            self.assertFalse(q.OUT.exists())
            q.main(['launch',pin])
            for key in spec['env']:
                os.environ.pop(key)
            with self.assertRaises(FileExistsError):
                q.main(['launch',pin])
            seal = q.h.sha(q.OUT/'complete.json')
            q.main(['verify',pin,seal])
            self.assertEqual(audit.verify(pin,seal)['triggered'],1291)


if __name__=='__main__':
    unittest.main()
