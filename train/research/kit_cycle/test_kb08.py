"""Exercise the KB04 dispatcher with the relocated KB08 plan and synthetic tapes."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import kb08 as q
import check_kb08 as audit
from test_kb04 import fake_library, fake_play


class Dispatch(unittest.TestCase):
    def test_design(self):
        self.assertEqual(q.design(),list(audit.fixtures()))
        self.assertEqual(q.k.digest(q.k.design()),q.PARENT_SCHEDULE)

    def test_closure(self):
        with TemporaryDirectory() as tmp,patch.dict(os.environ),redirect_stdout(io.StringIO()), \
                patch.object(q,'OUT',Path(tmp)/'mock'),patch.object(audit,'ROOT',q.OUT), \
                patch.object(q.k,'library',fake_library),patch.object(q.k,'play',fake_play), \
                patch.object(q.k,'actors',lambda paths:{x:dict(actor=x) for x in paths}):
            plan = q.spec()
            pin = q.digest(plan)
            audit.validate_plan(plan,pin)
            parity = [dict(gate='strided-fp32-exact-v1',a=plan['models'][key],
                           b=plan['models']['ordinary'],device='cpu',steps_per_seat=64,
                           rows=31744,max_abs=0.,seed=q.BASE+500000+1000*i)
                      for i,key in enumerate(q.PILOTS+q.RIVALS)]
            with patch.object(q.k,'preflight',return_value=parity):
                with self.assertRaisesRegex(ValueError,'arguments'):
                    q.main(['launch','bad'])
                self.assertFalse(q.OUT.exists())
                q.main(['launch',pin])
            for key in plan['env']:
                os.environ.pop(key)
            with self.assertRaises(FileExistsError):
                q.main(['launch',pin])
            seal = q.h.sha(q.OUT/'complete.json')
            q.main(['verify',pin,seal])
            self.assertEqual(audit.verify(pin,seal)['games'],5952)
            self.assertEqual(q.k.OUT,q.PARENT)
            with (q.OUT/'r2_5_mixed.npz').open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaises(AssertionError):
                audit.verify(pin,seal)


if __name__=='__main__':
    unittest.main()
