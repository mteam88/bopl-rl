"""Exercise the KB04 dispatcher with the relocated KB13 plan and synthetic tapes."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import kb13 as q
import check_kb13 as audit
from test_kb04 import fake_library, fake_play


class Dispatch(unittest.TestCase):
    def test_design(self):
        self.assertEqual(q.design(),list(audit.fixtures()))
        self.assertEqual(q.k.digest(q.k.design()),q.k.SCHEDULE)

    def test_timing(self):
        kit = (16, 28, 14)
        tape = np.zeros((3, 24), np.int32)
        tape[:, 6:9] = kit
        tape[:, 9:12] = 1
        tape[:, 1] = [1, 6, 15]
        tape[2, 12] = 1
        flags = q.metrics.events(kit, tape)
        self.assertEqual(set(flags), {'request', 'request_multi', 'request_blank', 'roll',
                                      'roll_before_rival', 'multi_pressed', 'contested',
                                      'earliest', 'roll_contested', 'roll_won'})
        for when in (2, 1, 0):
            tape[when, 19] = 1
            self.assertNotIn('roll_before_rival', q.metrics.events(kit, tape))
        tape[2, 12] = 2
        self.assertIn('multiple', q.metrics.events(kit, tape))
        tape[2, 6] = -1
        self.assertIn('unknown', q.metrics.events(kit, tape))

    def test_paired_differences(self):
        def make():
            tape = np.zeros((1, 24), np.int32)
            for _, actor, rival, j, kw, _ in audit.fixtures():
                for i, m in enumerate(audit.old.maps(kw['seed_base'])):
                    enemy = kw['b_kits'][i]
                    counter = tuple(enemy) == q.metrics.COUNTER
                    # Both conditions have map variation but the paired interaction is constant.
                    y = 'draw'
                    if actor == 'mixed':
                        y = ('b', 'draw', 'a')[m % 2 + int(counter)]
                    for side in (0, 1):
                        yield dict(map=m, seed=kw['seed_base']+i, enemy=enemy, kit=kw['a_kits'][i],
                                   order=j, side=side, pilot=actor, rival=rival, tape=tape, ticks=4, outcome=y)
        games = list(make())
        result = q.metrics.score(games)
        audit.old.compare(result, audit.reconstruct(reversed(games)))
        for effects in result['interactions_pp'].values():
            self.assertEqual(effects['mixed-blend']['early_pp'], [50., 0.])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            q.metrics.score(games[:1]*2)
        with self.assertRaisesRegex(ValueError, 'world drift'):
            q.metrics.score([games[0], dict(games[1], seed=-1)])
        with self.assertRaisesRegex(ValueError, 'coverage'):
            q.metrics.score(games[:-1])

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
            with self.assertRaisesRegex(ValueError, 'reserved'):
                q.main(['launch',pin])
            seal = q.h.sha(q.OUT/'complete.json')
            q.main(['verify',pin,seal])
            self.assertEqual(audit.verify(pin,seal)['games'],17856)
            self.assertEqual(q.k.OUT,q.PARENT)
            with (q.OUT/'r2_counter_5_mixed.npz').open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaises(AssertionError):
                audit.verify(pin,seal)


if __name__=='__main__':
    unittest.main()
