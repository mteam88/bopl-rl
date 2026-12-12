"""No simulator, study outcomes, real starts executed, or GPU required."""
from collections import Counter
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import study as s


def fake(start, pair):
    legs = []
    for i,tape in enumerate(pair):
        hashes = ['a'*64, 'b'*64]
        packets = hashes.copy(); decisions = hashes.copy()
        packets[i] = s.digest(tape[:2]*4 + tape[2:4]*2)
        decisions[i] = s.digest(tape[:2]+b'\0'+tape[2:4]+b'\0')
        legs.append(dict(choices=None, program_seat=i+1, policy_stream=start['policy']<<32|i<<6|33,
            seed=s.a.world_seed(start['reset']), flags=5, ticks=6, winners=[i==0,i==1], score=1,
            sudden=False, outcome='win', observation_overflow=0, replay='c'*64,
            counters=dict(decisions=2, forward_rows=4, searched=0, rollouts=0, steps=0),
            packets_sha256=packets, decisions_sha256=decisions))
    return legs


class Study(unittest.TestCase):
    def test_design(self):
        sp = s.design()
        self.assertEqual(s.dump(sp), s.dump(s.design()))
        used = set()
        held = set(json.loads(s.a.CAT.read_bytes())['heldout-13']) | {0}
        for g,n in zip(s.panels(), (6,12,24,60)):
            self.assertEqual(len(set(g)), n)
            self.assertFalse((used | held).intersection(g)); used.update(g)
        rows = sp['held']
        self.assertEqual(len(rows), 360)
        self.assertEqual(set(Counter((tuple(r['kit']),r['wait']) for r in rows).values()), {20})
        self.assertEqual(set(Counter(r['map'] for r in rows).values()), {6})
        for d in sp['dev']:
            self.assertEqual(len(set(tuple(r['kit']) for r in d)), 6)
            self.assertTrue(all((1<<31) <= r[k] < (3<<30) for k in ('reset','policy') for r in d))

    def test_tape(self):
        rng = random.Random(4)
        pop = s.breed(rng); kids = s.breed(rng, pop[:4])
        self.assertEqual((len(set(pop)),len(set(kids))), (24,16))
        self.assertEqual(kids[:4], pop[:4])
        self.assertTrue(all(set(p[0] for p in gene) == set(s.KIT) for gene in pop+kids))
        for wait in s.JITTER:
            std = None
            for kit in s.ORDERS:
                setup = dict(map=0, kit=list(kit), wait=wait)
                normal, shift, fixed = s.tapes(pop[0],setup)
                for tape, other in zip(normal,shift):
                    self.assertEqual(len(tape), 5400)
                    self.assertEqual(tape[:2*wait], bytes(2*wait))
                    self.assertEqual(tape[::2], other[::2])
                    self.assertEqual([b&1 for b in tape[1::2]], [b&1 for b in other[1::2]])
                    self.assertEqual(Counter(b&14 for b in tape[1::2]), Counter(b&14 for b in other[1::2]))
                    self.assertNotEqual(tape,other)
                def semantic(t):
                    return [(angle,b&1,kit[(b&14).bit_length()-2] if b&14 else 0) for angle,b in zip(t[::2],t[1::2])]
                current = list(map(semantic,normal+fixed))
                if std is None: std = current
                self.assertEqual(current,std)

    def test_gate(self):
        rows = []
        w = dict(score=1,ticks=100,sudden=False,outcome='win',observation_overflow=0)
        l = dict(w,score=-1,outcome='loss')
        for i in range(60):
            for k,kit in enumerate(s.ORDERS):
                start = dict(map=i%5,kit=list(kit),wait=s.JITTER[(i+k)%3])
                rows.append((start, [[dict(x, program_seat=p) for p in (1,2)] for x in (w,l,l)]))
        self.assertTrue(s.score(rows)['search_specific'])
        for _,block in rows: block[1] = copy.deepcopy(block[0])
        self.assertTrue(s.score(rows)['beats']); self.assertFalse(s.score(rows)['search_specific'])
        for start,block in rows:
            if start['wait'] == 0:
                block[0][0].update(ticks=6960); block[0][1].update(sudden=True)
        self.assertFalse(s.score(rows)['beats'])  # wins overall, timing veto
        self.assertEqual(s.score(rows)['arms']['chosen']['late'],240)
        self.assertEqual(s.win(dict(w, ticks=10800, score=None)),0)

    def test_receipt_checks(self):
        setup = dict(map=0, kit=list(s.KIT), reset=73, policy=74, wait=0)
        with self.assertRaises(RuntimeError): s.programs(s.BASE,setup)
        p = s.programs(s.BASE,s.public(setup))
        l = fake(setup,p)[0]
        s.check_leg(l,0,setup,p[0])
        for delta in [dict(program_seat=2),dict(outcome='loss'),dict(seed=9),dict(policy_stream=4),
                      dict(ticks=7),dict(flags=7),dict(packets_sha256=['0'*64]*2),dict(counters={})]:
            with self.assertRaises(RuntimeError): s.check_leg(dict(l,**delta),0,setup,p[0])

    def test_pipeline_synthetic(self):
        # Fake pair function, fake schedules and constant tapes. Exercise all
        # search, seal and verification code without executing a real start.
        one = dict(map=0, kit=list(s.KIT), wait=0)
        spec = dict(dev=[[dict(one,reset=i+1,policy=i+50) for i in range(n)] for n in (6,12,24)],
                    held=[dict(one,map=i%2) for i in range(360)])
        pair = s.programs(s.BASE,one)
        pin = s.digest(s.dump(spec))
        with tempfile.TemporaryDirectory(dir=s.a.HERE) as tmp, patch.object(s,'OUT',Path(tmp)), \
                patch.object(s,'design',return_value=spec), patch.object(s,'programs',return_value=pair), \
                patch.object(s.a,'engine',side_effect=lambda:nullcontext(fake)):
            dev = s.run(spec,'discover',pin)
            trace = Path(tmp)/'discover/pairs.jsonl'
            self.assertEqual(len(trace.read_bytes().splitlines()),432)
            with self.assertRaises(FileExistsError):s.run(spec,'discover',pin)
            with self.assertRaises(RuntimeError):s.verify(spec,'discover','0'*64)
            winner = s.verify(spec,'discover',dev)
            with self.assertRaises(RuntimeError):s.submit(spec,dict(winner,advance=False),dev)
            sealed = s.submit(spec,winner,dev)
            seal = s.write(Path(tmp)/'seal.json',sealed)
            with self.assertRaises(FileExistsError):s.write(Path(tmp)/'seal.json',sealed)
            bad = copy.deepcopy(sealed); bad['starts'][0]['policy'] = 5
            with self.assertRaises(RuntimeError):s.submit(spec,winner,dev,bad['starts'])
            locked = s.unseal(spec,seal)
            with self.assertRaises(RuntimeError):
                s.trial(spec,dict(locked,tapes='0'*64))
            result = s.run(spec,'confirm',seal,locked)
            self.assertTrue(s.verify(spec,'confirm',result,locked)['beats'])
            self.assertFalse(s.verify(spec,'confirm',result,locked)['search_specific'])
            trace.write_bytes(trace.read_bytes()+b'\n')
            with self.assertRaises(RuntimeError):s.unseal(spec,seal)


if __name__ == '__main__':
    unittest.main()
