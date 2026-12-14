"""Cross-check the independent KM01 and KM02 reconstructions using made-up outcomes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import matthew16 as m
import check_matthew16 as c
import mirror16 as km


class Checker(unittest.TestCase):
    def test_round_robin(self):
        self.synthetic(False)

    def test_mirrors(self):
        with km.context():
            self.synthetic(True)

    def synthetic(self,mirrors):
        pin = c.MIRROR_PIN if mirrors else c.PIN
        plan_sha = c.MIRROR_PLAN if mirrors else c.PLAN
        plan = m.spec()
        self.assertEqual(m.digest(plan),pin)
        rng = np.random.default_rng(629)
        with TemporaryDirectory() as tmp,patch.object(m,'OUT',Path(tmp)/m.OUT.name),patch.object(c,'OUT',Path(tmp)/'km01'):
            m.OUT.mkdir()
            if mirrors:
                c.OUT.mkdir()
                for f in ('plan.json','complete.json'):
                    (c.OUT/f).write_bytes((m.A/'km01'/f).read_bytes())
            m.h.save(m.OUT/'plan.json',plan)
            self.assertEqual(m.h.sha(m.OUT/'plan.json'),plan_sha)
            for i,(name,a,b,kw,_) in enumerate(plan['tasks']):
                path = m.OUT/(name+'.jsonl')
                with path.open('w') as f:
                    for x in m.h.schedule(kw):
                        t = int(rng.integers(1,10800))
                        n = (t+3)//4
                        result = ('a','draw','b')[int(rng.integers(3))]
                        v = dict(decisions=n,free_a=n,free_b=n,latched_a=0,latched_b=0)
                        row = dict(x,a=plan['paths'][a],b=plan['paths'][b],seed_base=kw['seed_base'],
                                   ticks=t,draw_kind='both-dead' if result=='draw' else None,
                                   behavior=v,outcome=result)
                        print(json.dumps(row),file=f)
                parity = dict(a=plan['models'][a],b=plan['models'][b],seed=m.BASE+500000+i*1000,
                              device='cpu',gate=m.gate.VERSION,steps_per_seat=64,rows=31744,max_abs=0.)
                m.h.save(m.OUT/(name+'.json'),dict(pin=pin,parity=parity,record=m.batch(plan,i)[1]))
            # Redirect fixture I/O only. Keep the original log directory in the pinned spec.
            with patch.object(m,"spec",return_value=plan):
                receipts,score = m.reconstruct(plan,pin)
            m.h.save(m.OUT/'score.json',score)
            close = m.OUT/'complete.json'
            def seal():
                m.h.save(close,dict(pin=pin,receipts=receipts,score=m.h.sha(m.OUT/'score.json')))
                return m.h.sha(close)
            self.assertEqual(c.verify(seal(),mirrors=mirrors)['games'],2048)
            with self.assertRaises(AssertionError):
                c.verify('wrong',mirrors=mirrors)
            score['combos'][5]['delta_pp'][1] += .01
            m.h.save(m.OUT/'score.json',score)
            with self.assertRaises(AssertionError):
                c.verify(seal(),mirrors=mirrors)


if __name__=='__main__':
    unittest.main()
