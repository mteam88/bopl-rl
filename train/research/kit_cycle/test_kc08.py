"""CPU-only. Synthetic histories and already closed KS04 endpoints, no panel reads."""
from collections import Counter
from itertools import permutations
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import kc08 as k
from kc08 import h, r, torch


class Transfer(unittest.TestCase):
    def test_worlds(self):
        tasks = [k.batch(i) for i in range(19)]
        self.assertEqual(k.digest(tasks),'c459de35655a5f88f780341c37a48f2aadc7a02be6cc1cb8beb4591c9744d554')
        seeds = set()
        counts = [Counter(),Counter()]
        for i,kw in enumerate(tasks):
            rows = h.schedule(kw)
            self.assertEqual(len(rows),248)
            self.assertEqual(kw['delay_a'],kw['delay_b'])
            self.assertEqual(kw['delay_a'],0)
            self.assertFalse(kw['use_bf16'])
            self.assertEqual(kw['max_ticks'],2560 if i%3==2 or i==18 else 640)
            self.assertEqual({x['map'] for x in rows},set(h.TRAIN))
            for j,(a,b) in enumerate(zip(rows[::2],rows[1::2],strict=True)):
                self.assertEqual(a['seed'],626000000+1000*i+j)
                seeds.add(a['seed'])
                self.assertEqual(a['side'],0)
                self.assertEqual(dict(a,side=1,kits=a['kits'][3:]+a['kits'][:3]),b)
                if j>=64:
                    self.assertNotIn(sorted(a['a_kit']),list(map(sorted,r.FILM)))
                    continue
                family = j//32
                order = list(permutations(r.FILM[family])).index(tuple(a['a_kit']))
                counter = j%32<8
                if counter:
                    self.assertEqual(a['kits'][3:],r.COUNTER[family])
                if i<18:
                    counts[family][order,counter,i%3==2] += 1
        self.assertEqual(len(seeds),19*124)
        for family in counts:
            for order in range(6):
                self.assertEqual([family[order,c,l] for c in (True,False) for l in (True,False)],
                                 [8,16,24,48])

    def test_eligibility(self):
        for row in ({},dict(roll=None,bow=None),dict(roll='ordinary',bow='joint'),
                    dict(roll='specialist',bow='roll')):
            with self.assertRaises(ValueError):
                k.routes(row)
        for roll,bow,expected in [('specialist','specialist',('roll','bow')),
                                  ('tilted',None,('tilted','founder')),
                                  ('joint','joint',('joint','joint'))]:
            self.assertEqual(k.routes(dict(roll=roll,bow=bow)),
                             dict(roll=expected[0],bow=expected[1],rehearsal='founder'))

    def test_single_round(self):
        # Real recurrent labels, optimizer, exported sidecars, CPU reload, probe and verifier.
        routes = k.routes(dict(roll='joint',bow=None))
        paths = k.kq.q.paths(k.kq.T)
        plan = dict(ks04=k.kq.T,routes=routes,receipt='synthetic',tasks=[k.batch(0)],probe=k.batch(18),
                    teachers={name:h.identify(paths[name]) for name in set(routes.values())})
        models = k.actors(plan,'cpu')
        def collect(kw,a,b,path):
            tape = r.Capture(a['actor'])
            state = tape.init_state(248)
            obs = torch.zeros(248,4836)
            mask = torch.ones(248,277,dtype=torch.uint8)
            gen = torch.Generator().manual_seed(kw['seed_base'])
            counts = torch.zeros(248,4,dtype=torch.long)
            with torch.inference_mode():
                for _ in range(2):
                    action,state = tape.act(obs,mask,state,gen=gen)
                    bits = (action[:,1,None].long() & torch.tensor([1,2,4,8]))!=0
                    counts += bits
                    obs[:,169:173] = bits
            with path.open('x') as stream:
                for row,buttons in zip(h.schedule(kw),counts.tolist(),strict=True):
                    row.update(a=a['path'],b=b['path'],seed_base=kw['seed_base'],ticks=8,
                               behavior=dict(decisions=2,free_a=2,latched_a=0,buttons_a=buttons))
                    print(json.dumps(row),file=stream)
            return (torch.stack(tape.obs),torch.stack(tape.mask),torch.ones(2,248,dtype=torch.bool))
        with tempfile.TemporaryDirectory() as temp, patch.multiple(k,OUT=Path(temp),N=1), \
                patch.object(k,'actors',return_value=models),patch.object(k,'spec',return_value=plan), \
                patch.multiple(r,collect=collect,guard=lambda out:None,
                               load=lambda path:k.gate.load(k.gpu,path,device='cpu')):
            h.save(k.OUT/'plan.json',plan)
            k.run(plan)
            seal = h.sha(k.OUT/'complete.json')
            result = k.verify(plan,seal)
            self.assertEqual(result['rounds'][0]['steps'],496)
            self.assertNotEqual(result['blend'][0],result['rounds'][0]['weights'][0])
            self.assertEqual(result['probe']['stats']['bow']['voluntary'],64)
            with self.assertRaisesRegex(ValueError,'seal'):
                k.verify(plan,'wrong')
            sidecar = k.OUT/'round1.bin.json'
            meta = h.read(sidecar)
            meta['config']['learner_delay_ticks'] = 9
            h.save(sidecar,meta)
            with self.assertRaisesRegex(ValueError,'sidecar'):
                k.verify(plan,seal)


if __name__=='__main__':
    unittest.main()
