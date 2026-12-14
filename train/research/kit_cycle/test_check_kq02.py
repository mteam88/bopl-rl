"""KQ02 synthetic panels only. No simulator, weights or study reads."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import unittest
from unittest.mock import patch

import check_kq02 as c


class Synthetic:
    """Build one raw batch at a time without reading or writing artifact files."""
    def __init__(self):
        self.plan = dict(tasks=[], paths={k:k for k in (*c.FIXED,*c.ARMS)})
        self.receipt = dict(games={})
        self.fixtures = {}
        for fixture in c.fixtures():
            name = fixture[0]
            self.plan['tasks'].append(c.task(*fixture))
            self.fixtures[name] = fixture
            self.receipt['games'][name] = None
        self.fault = {}

    def glob(self, pattern):
        assert pattern=='*.jsonl'
        return [c.Path(k+'.jsonl') for k in self.fixtures]

    def __truediv__(self, name):
        self.key = c.Path(name).stem
        return self

    def read_bytes(self):
        name,f,pilot,rival,rows = self.fixtures[self.key]
        lines,counts = [],Counter()
        for x in rows:
            # Every specialist beats a draw on all even maps. Bow's gains
            # come entirely after the cutoff, so it fails despite its lead.
            win = f==pilot and x['map']%2==0
            ticks = (600 if f=='roll' else 6960) if win else 10800
            n = (ticks+3)//4
            behavior = dict(decisions=n,free_a=n,latched_a=0,free_b=n,latched_b=0)
            result = dict(x, a=pilot,b=rival,outcome='a' if win else 'draw',ticks=ticks,
                          draw_kind=None if win else 'timeout',behavior=behavior)
            if len(lines)==0:
                result.update(self.fault)
            counts[result['outcome']] += 1
            lines.append(c.canonical(result))
        raw = b'\n'.join(lines)+b'\n'
        self.receipt['games'][name] = dict(games=248,pairs=124,delay_a=0,delay_b=0,
                                         wins=counts['a'],draws=counts['draw'],losses=counts['b'],
                                         sha256=sha256(raw).hexdigest())
        return raw

    def stream(self):
        return c.verify_batches(self,self.plan,self.receipt)


class Oracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = Synthetic()
        cls.result = c.reconstruct(cls.panel.stream())

    def test_fixtures(self):
        self.assertEqual(len(self.panel.fixtures),272)
        self.assertEqual(sha256(c.canonical(self.panel.plan['tasks'])).hexdigest(),
                         'c76ffdfc3bb652a1bd7a165e4d1d75a51c75695c22c7642734071e78b1a5a5ac')
        worlds = {}
        for _,family,pilot,rival,rows in self.panel.fixtures.values():
            if pilot!='founder':
                continue
            for x in rows[::2]:
                key = x['seed']
                value = (family,rival,x['map'],tuple(x['kits'][3:]))
                self.assertEqual(worlds.setdefault(key,value),value)
        self.assertEqual(len(worlds),1984)
        for f in c.KITS:
            fixed = Counter(m for family,rival,m,other in worlds.values()
                            if family==f and other==tuple(c.KITS[f][1]))
            self.assertEqual(fixed,Counter(range(124)))

    def test_data(self):
        groups = self.result['groups']
        self.assertEqual(self.result['nominations'],dict(roll='specialist',bow=None))
        self.assertEqual(groups['combined']['specialist']['games'],11904)
        self.assertEqual(groups['combined']['specialist']['early_wins'],2976)
        self.assertEqual(groups['combined']['specialist']['late_wins'],2976)
        self.assertEqual(groups['combined']['specialist']['timeouts'],5952)
        self.assertEqual(groups['roll/counter']['specialist']['games'],1488)
        self.assertEqual(groups['roll/random']['specialist']['games'],4464)
        self.assertEqual(groups['other']['founder']['games'],1984)
        # Reusing each map's result across orders and seats must not narrow its interval.
        for group in ('roll','roll/counter','roll/order2','roll/seat1','combined'):
            delta,half = groups[group]['specialist']['minus_pp']['joint']
            self.assertEqual(delta,25)
            self.assertAlmostEqual(half,1.96*25/(123**.5))

    def test_gates(self):
        groups = deepcopy(self.result['groups'])
        group = groups['roll']
        group['joint']['score'] = group['tilted']['score'] = group['specialist']['score']
        self.assertIsNone(c.nominate(groups,'roll'))  # Joint wins tie but fails its own gate.
        group['joint']['score'] -= .01
        self.assertIsNone(c.nominate(groups,'roll'))  # Tilted wins tie.
        group['tilted']['score'] -= .01
        group['specialist']['minus_pp']['ordinary'][0] = 3
        groups['roll/order0']['specialist']['minus_pp']['founder'][0] = -5
        self.assertEqual(c.nominate(groups,'roll'),'specialist')
        for key in ('dc','r2','seat0','seat1','random','order0'):
            delta = groups['roll/'+key]['specialist']['minus_pp']['founder']
            old = delta[0]
            delta[0] = -5.01 if key=='order0' else 0.
            self.assertIsNone(c.nominate(groups,'roll'))
            delta[0] = old

    def test_tampering(self):
        for field in ('minus_pp','late_minus_pp'):
            actual = deepcopy(self.result)
            actual['groups']['roll/dc']['joint'][field]['ordinary'][1] += .01
            with self.assertRaises(AssertionError):
                c.compare(actual,self.result)
        panel = Synthetic()
        for fault in [dict(a='wrong'),dict(ticks=4),dict(side=False),dict(seed=0),dict(draw_kind=None)]:
            panel.fault = fault
            with self.assertRaises(AssertionError):
                next(panel.stream())
        panel.fault = {}
        panel.plan['tasks'][0][-1] = '0'*64
        with self.assertRaises(AssertionError):
            next(panel.stream())

    def test_synthetic_closure(self):
        # Mock all reads with a dictionary. No actual checkpoint or reservation is needed.
        records, hashes = {}, {}
        root = c.ROOT/'ks04'
        ids = {name:[w,m] for name,(_,w,m) in c.FIXED.items()}
        paths = {name:str(c.ROOT/info[0]) for name,info in c.FIXED.items()}
        train = sha256(c.canonical({'study':'fake'})+b'\n').hexdigest()
        records[root/'plan.json'] = dict(spec={'study':'fake'},pin=train)
        hashes[root/'plan.json'] = c.ALLOCATION
        hashes[root/'complete.json'] = 'training-seal'
        receipts = {}
        for name in c.ARMS:
            steps = 122880000 if name in c.KITS else 245760000
            ids[name] = [name+'-weights',name+'-meta']
            paths[name] = str(root/name/'train/checkpoints'/f'policy-{steps*2:09d}.bin')
            file = root/name/'receipt.json'
            receipts[name] = hashes[file] = name+'-hash'
            records[file] = dict(pin=train,seed=127813,initial=dict(sha256=ids['founder'][0]),
                                 endpoint=dict(sha256=ids[name][0],metadata_sha256=ids[name][1]),
                                 path=paths[name],learner_steps=steps,updates=steps//24576,
                                 outputs={'counts.jsonl':name+'-output'})
            hashes[root/name/'counts.jsonl'] = name+'-output'
        for name, path in paths.items():
            meta = c.Path(path+'.json')
            hashes[c.Path(path)],hashes[meta] = ids[name]
            records[meta] = dict(weights_sha256=ids[name][0])
        records[root/'complete.json'] = dict(allocation=c.ALLOCATION,records=receipts)
        pilots = [[name,'founder',624500000+i*1000] for i,name in enumerate(paths)]
        parity = [dict(a=ids[a],b=ids[b],gate='strided-fp32-exact-v1',seed=seed,device='cuda',
                       steps_per_seat=64,rows=31744,max_abs=0.) for a,b,seed in pilots]
        hashes[c.HERE.parents[2]/'mock.py'] = 'source'
        plan = dict(ks='training-seal',kc=train,inputs={'mock.py':'source'},files={'mock.py':'source'},
                    models=ids,paths=paths,pilots=pilots,numpy=c.np.__version__)
        pin = sha256(c.canonical(plan)).hexdigest()
        receipt = dict(pin=pin,parity=parity)
        with patch.multiple(c,TRAIN=train,load=records.__getitem__,sha=hashes.__getitem__):
            c.verify_plan(plan,receipt,'training-seal',pin)
            for file in (c.Path(paths['tilted']+'.json'),root/'roll/counts.jsonl',
                         c.HERE.parents[2]/'mock.py',root/'joint/receipt.json'):
                with patch.dict(hashes,{file:'drift'}), self.assertRaises(AssertionError):
                    c.verify_plan(plan,receipt,'training-seal',pin)
            parity[1]['seed'] += 1
            with self.assertRaises(AssertionError):
                c.verify_plan(plan,receipt,'training-seal',pin)


if __name__=='__main__':
    unittest.main()
