import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import matthew16 as m


class Combos(unittest.TestCase):
    def test_grid(self):
        kits = m.combos()
        self.assertEqual([kits[i] for i in (1,8,9)],[[2,2,20],[26,14,7],[2,26,3]])
        tasks = m.design(kits)
        self.assertEqual(len(tasks),4)
        self.assertEqual(tasks[0][3:],tasks[1][3:])
        self.assertEqual(tasks[2][3:],tasks[3][3:])
        for name,a,b,kw,_ in tasks:
            rows = m.h.schedule(kw)
            self.assertEqual(len(rows),512)
            self.assertEqual({(tuple(x['kits'][:3]),tuple(x['kits'][3:])) for x in rows[::2]},
                             {(tuple(i),tuple(j)) for i in kits for j in kits})
            self.assertEqual(len({x['map'] for x in rows}),124)
            for x,y in zip(rows[::2],rows[1::2],strict=True):
                self.assertEqual((x['seed'],x['map'],x['a_kit']),(y['seed'],y['map'],y['a_kit']))
                self.assertEqual(y['kits'],x['kits'][3:]+x['kits'][:3])

    def test_reconstruct(self):
        with TemporaryDirectory() as d,patch.object(m,'OUT',Path(d)):
            plan = m.spec()
            pin = m.digest(plan)
            m.h.save(m.OUT/'plan.json',plan)
            for i,(name,a,b,kw,_) in enumerate(plan['tasks']):
                path = m.OUT/(name+'.jsonl')
                with path.open('w') as f:
                    for x in m.h.schedule(kw):
                        v = dict(decisions=1750,free_a=1750,free_b=1750,latched_a=0,latched_b=0)
                        row = dict(x,a=plan['paths'][a],b=plan['paths'][b],seed_base=kw['seed_base'],
                                   ticks=7000,draw_kind=None,behavior=v,
                                   outcome='a' if a=='student' or x['side'] else 'b')
                        print(json.dumps(row),file=f)
                parity = dict(a=plan['models'][a],b=plan['models'][b],seed=m.BASE+500000+i*1000,
                              device='cpu',gate=m.gate.VERSION,steps_per_seat=64,rows=31744,max_abs=0.)
                m.h.save(m.OUT/(name+'.json'),dict(pin=pin,parity=parity,record=m.batch(plan,i)[1]))
            hashes,score = m.reconstruct(plan,pin)
            self.assertEqual(len(hashes),4)
            self.assertEqual(score['focus']['n'],192)
            self.assertEqual(score['mirrors']['n'],64)
            for x in [score['all'],*score['combos']]:
                np.testing.assert_allclose(x['delta_pp'],[50,0])
                np.testing.assert_allclose(x['late_delta_pp'],[0,0])
            self.assertTrue(all(x['n']==64 for x in score['combos']))
            path.write_bytes(path.read_bytes().replace(b'"side": 0',b'"side": 1',1))
            with self.assertRaisesRegex(ValueError,'assignment'):
                m.reconstruct(plan,pin)


if __name__=='__main__':
    unittest.main()
