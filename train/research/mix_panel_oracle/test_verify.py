"""Synthetic-only checks. No artifact access, project imports, subprocesses or evaluator."""
from copy import deepcopy
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import assignment as a
from assignment import canonical, sha
import scoring as sc
import verify as v


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = obj if isinstance(obj,bytes) else canonical(obj)
    path.write_bytes(data)
    return sha(data)


def sample(t=600, result='a'):
    n = (t+3)//4
    reason = ('timeout' if t == 10800 else 'both-dead') if result == 'draw' else None
    return dict(ticks=t, outcome=result, draw_kind=reason, behavior=dict(
        decisions=n, free_a=n, latched_a=0, free_b=n-1, latched_b=1))


class Rules(unittest.TestCase):
    def test_draws(self):
        stream = a.words(42)
        self.assertEqual(next(stream)+(next(stream)<<32), 14276969152011380360)
        self.assertEqual(a.shuffle(42,10), [5,6,0,7,3,2,4,9,1,8])
        self.assertEqual(a.SEEDS, [66883,48118,48985,51512,54837,50977])
        self.assertEqual(a.fingerprint()['combined_streams']['streams'], 36957)
        for table, new in [(a.WRITERS,112), (a.PATHS,a.PATHS['r2'])]:
            with patch.dict(table, k2=new), self.assertRaisesRegex(ValueError,'registration'):
                a.fingerprint()

    def test_parse(self):
        for data in (b'{"x":{"a":0,"a":1}}', b'{"x":Infinity}', b'{"x":1e400}', b'[]'):
            with self.assertRaises(ValueError):
                v.parse(data)

    def test_boundaries(self):
        for t in (1, 600, 601, 6959, 6960, 10799, 10800):
            self.assertEqual(sc.outcome(sample(t,'draw')), (0,t))
        for bad in (dict(ticks=True), dict(draw_kind='timeout'), dict(ticks=10800), dict(ticks=0),
                    dict(outcome='draw'), dict(outcome='other'), dict(ticks=10801)):
            with self.assertRaises(ValueError):
                sc.outcome(sample() | bad)
        for k in sample()['behavior']:
            row = sample()
            row['behavior'][k] = True if k == 'latched_b' else row['behavior'][k]+1
            with self.assertRaisesRegex(ValueError, 'clock'):
                sc.outcome(row)
        counts, rates = sc.report([(1,6959),(-1,6960),(0,10800)], 3)
        self.assertEqual(counts['timeouts'],1)
        self.assertEqual(rates,dict(score=Q(1,2),late_rate=Q(2,3),late_as_draw=Q(2,3),timeout_rate=Q(1,3)))

    def test_decisions(self):
        rivals = {b:dict(score=Q(1,50),late_rate=Q(1,20),timeout_rate=Q(1,100)) for b in a.RIVALS}
        def gate(values, late=Q(1,50)):
            return sc.gate([Q(x,100) for x in values],late,rivals)
        one, two = gate([1]*6), gate([2]*6)
        self.assertTrue(sc.decide(one,two)['review_mix'])
        self.assertFalse(sc.decide(two,one)['review_mix'])
        self.assertFalse(gate([2]*6,0)['passes_checks'])
        self.assertAlmostEqual(gate(range(1,7))['lower95'], .035-2.0150483733330233*(.00035/6)**.5)
        four = gate([1]*4+[0]*2)
        self.assertFalse(four['checks']['signs'])
        self.assertTrue(sc.decide(four,two)['M-B']['descriptive_only'])
        rivals['k2']['score'] = 0
        rivals['k2']['late_rate'] += Q(1,100000)
        rivals['r2']['timeout_rate'] += Q(1,100000)
        self.assertEqual({k for k,ok in gate([3]*6)['checks'].items() if not ok},
                         {'k2_positive','k2_late','r2_timeout'})


def make_seals(root):
    rl = root/'native/artifacts/rl'
    br = rl/'br01/panel'
    models = {}
    for key, path in a.PATHS.items():
        weight = write(root/path, key.encode())
        meta = write(root/(path+'.json'), dict(weights_sha256=weight))
        models[key] = [weight,meta]
    original = {k:models[k] for k in a.HISTORICAL}
    old_spec = dict(protocol='synthetic')
    old_pin = sha(canonical(old_spec))
    alloc = write(br/'plan.json', dict(spec=old_spec,pin=old_pin,models=original))
    receipt = write(br/'receipt.json', dict(allocation=alloc))
    summary = write(br/'summary.json', dict(pin=old_pin,decision=dict(review_mix=True),receipt_sha256=receipt))
    old = dict(training=sha(b'br'), panel=old_pin, summary=summary, closure=write(br.parent/'complete.json',{}))
    proof = dict(old, models=original, allocation=alloc, receipt=receipt)
    folder = rl/'fm01/panel'
    env = dict(BOPL_RL_FORM_BODY='1', BOPL_RL_ABILITY_SPAWNS='0', BOPL_RL_BACKEND='rust',
               BOPL_RL_LOG_DIR=str(folder/'logs'))
    spec = dict(protocol='FM01', gate=v.GATE, trainer='0'*64, panel=a.fingerprint(), upstream=old, environment=env)
    fit = dict(protocol='FM01', upstream=old, panel_design=sha(canonical(spec)))
    for short, jobs in ((True,a.CANARIES), (False,a.JOBS)):
        group = rl/('fm01-canary' if short else 'fm01')
        contracts = []
        for arm,s in jobs:
            name = f'{arm.lower()}_{s}'
            steps = a.STEPS[arm]//100 if short else a.STEPS[arm]
            path = group/name/'train/checkpoints'/f'policy-{steps:09d}.bin'
            contracts.append(dict(name=name, arm=arm, seed=s, endpoint=str(path), updates=100 if short else 10000))
        fit['canary' if short else 'trials'] = contracts
    trainer = spec['trainer'] = sha(canonical(fit))
    pins = dict(trainer=trainer, pin=sha(canonical(spec)))
    for key,stage in (('canary','canary'),('training','trials')):
        group = rl/('fm01-canary' if key=='canary' else 'fm01')
        allocation = write(group/'plan.json', dict(pin=trainer, spec=fit, upstream=proof))
        records = {}
        for job in fit[stage]:
            name = job['name']
            pair = models.get(name.replace('_',''), [sha(name.encode()),sha(b'short')])
            record = dict(job, path=job['endpoint'], contract_sha256=sha(canonical(job)),
                          endpoint=dict(sha256=pair[0], metadata_sha256=pair[1]))
            records[name] = write(group/name/'receipt.json', record)
        pins[key] = write(group/'complete.json',dict(allocation=allocation,records=records))
        proof[key] = pins[key]
    parity = {p+'/'+r:dict(gate=v.GATE, seed=s, a=models[p], b=models[r], device='cuda',
              steps_per_seat=64, rows=31744, max_abs=0.0) for p,r,s in a.PROBES}
    plan = dict(spec=spec, pin=pins['pin'], models=models, parity=parity)
    write(folder/'plan.json',plan)
    return pins, plan, old


def make_games(root):
    folder = root/'native/artifacts/rl/fm01/panel'
    blocks = {}
    for name,arm,label,kw,tasks in a.batches():
        result = {'B':'b','F':'draw','M':'a' if label['block'] in a.MATCHED else 'draw','G':'a'}[arm]
        lines = [canonical(dict(task, a=str(root/a.PATHS[label['pilot']]), b=str(root/a.PATHS[label['rival']]),
                 seed_base=kw['seed_base'], **sample((600,601,6959,6960)[j%4], result))) for j,task in enumerate(tasks)]
        digest = write(folder/(name+'.jsonl'), b''.join(lines))
        blocks[name] = dict(sha256=digest,games=248,pairs=124,wins=248*(result=='a'),losses=248*(result=='b'),
                            draws=248*(result=='draw'), delay_a=0, delay_b=0)
    return blocks


class Panel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name).resolve()
        cls.folder = cls.root/'native/artifacts/rl/fm01/panel'
        cls.pins, cls.plan, old = make_seals(cls.root)
        p = patch.object(v,'BR',old)
        p.start()
        cls.addClassCleanup(p.stop)
        cls.blocks = make_games(cls.root)
        cls.pins['receipt'] = write(cls.folder/'receipt.json', dict(allocation=sha(canonical(cls.plan)),blocks=cls.blocks))
        write(cls.folder/'summary.json',{})
        result = v.rebuild(cls.root, cls.folder,v.Evidence(),cls.blocks)
        cls.summary = dict(result,**{k:cls.pins[k] for k in ('pin','canary','training')},receipt_sha256=cls.pins['receipt'])
        cls.pins['summary'] = write(cls.folder/'summary.json',cls.summary)

    def test_complete(self):
        r = v.verify(self.root,**self.pins)
        self.assertEqual(r['games'],119040)
        self.assertTrue(r['decision']['review_mix'])
        self.assertEqual(r['decision']['M-F']['mean'],1/6)
        self.assertEqual(r['decision']['M-F']['late_as_draw'],1/8)
        self.assertEqual(r['decision']['M-B']['mean'],2/3)
        self.assertEqual(r['differences']['matched']['F-G']['score'],-.5)
        self.assertEqual(r['differences']['seat1']['F-B']['late_as_draw'],.25)
        for unit in r['by_seed'].values():
            self.assertEqual(unit['primary_through_600']['M'],dict(starts=5952,wins=496,losses=0,draws=992))
            self.assertEqual(unit['counts']['matched']['G']['wins'],1984)
            self.assertNotIn('G',unit['counts']['primary'])

    def test_summary_resealed(self):
        bad = deepcopy(self.summary)
        bad['decision']['review_mix'] = False
        path = self.folder/'summary.json'
        try:
            pin = write(path,bad)
            with self.assertRaisesRegex(ValueError,'summary reconstruction'):
                v.verify(self.root,**dict(self.pins,summary=pin))
        finally:
            write(path,self.summary)

    def test_missing_seals(self):
        for k in self.pins:
            with self.subTest(k=k), self.assertRaises(ValueError):
                v.verify(self.root, **dict(self.pins,**{k:'0'*64}))

    def test_participants_and_parity(self):
        ev = v.Evidence()
        plan = deepcopy(self.plan)
        models = self.plan['models']
        plan['models']['k2'],plan['models']['r2'] = plan['models']['r2'],plan['models']['k2']
        with self.assertRaisesRegex(ValueError,'roster'):
            v.validate(self.root,plan,models,ev)
        for key, value in [('rows',False),('seed',0),('max_abs',0),('steps_per_seat',1)]:
            plan = deepcopy(self.plan)
            plan['parity']['base/k2'][key] = value
            with self.assertRaisesRegex(ValueError,'parity'):
                v.validate(self.root,plan,models,ev)
        path = self.root/a.PATHS['f66883']
        raw = path.read_bytes()
        try:
            write(path,b'unrelated')
            with self.assertRaisesRegex(ValueError,'digest'):
                v.verify(self.root,**self.pins)
        finally:
            write(path,raw)

    def test_training_chain(self):
        rl = self.root/'native/artifacts/rl'
        for file in ('fm01/f_66883/receipt.json','fm01-canary/m_57135/receipt.json',
                     'fm01/plan.json','br01/panel/plan.json','br01/panel/summary.json'):
            path = rl/file
            raw = path.read_bytes()
            try:
                write(path,{})
                with self.subTest(file=file), self.assertRaisesRegex(ValueError,'digest'):
                    v.participants(rl, v.Evidence(), self.plan['spec'], self.pins['canary'], self.pins['training'])
            finally:
                write(path,raw)

    def test_batch_receipt(self):
        name = next(iter(self.blocks))
        with self.assertRaisesRegex(ValueError,'block receipt'):
            v.rebuild(self.root, self.folder, v.Evidence(), self.blocks | {name:dict(self.blocks[name], delay_b=False)})
        path = self.folder/(name+'.jsonl')
        data = path.read_bytes()
        try:
            edited = data.replace(b'"outcome":"b"', b'"outcome":"a"', 1)
            self.assertNotEqual(data, edited)
            h = write(path,edited)
            with self.assertRaisesRegex(ValueError,'digest'):
                v.rebuild(self.root,self.folder,v.Evidence(),self.blocks)
            with self.assertRaisesRegex(ValueError,'block receipt'):
                v.rebuild(self.root,self.folder,v.Evidence(),self.blocks | {name:dict(self.blocks[name],sha256=h)})
        finally:
            write(path,data)

    def test_inventory(self):
        for filename in ('foo.partial','extra.jsonl','PAUSE'):
            path = self.folder/filename
            try:
                path.touch()
                with self.assertRaises(ValueError):
                    v.verify(self.root,**self.pins)
            finally:
                path.unlink()
        name = next(iter(self.blocks))
        with self.assertRaisesRegex(ValueError,'batch inventory'):
            v.rebuild(self.root,self.folder,v.Evidence(),{k:d for k,d in self.blocks.items() if k!=name})

    def test_task_identity(self):
        name, _, label, kw, tasks = next(a.batches())
        raw = (self.folder/(name+'.jsonl')).read_bytes()
        head,tail = raw.split(b'\n',1)
        for bad in [dict(a='wrong'),dict(b='wrong'),dict(map=999),dict(seed=1),dict(side=False),dict(pair=1),
                    dict(kits=[1]*6),dict(a_kit=[1]*3),dict(seed_base=0)]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError,'participant'):
                sc.decode(self.root,canonical(v.parse(head)|bad)+tail,label,kw,tasks,sha256(),v.parse)
        for data in (tail,raw[:-1],raw+head+b'\n'):
            with self.assertRaises(ValueError):
                sc.decode(self.root,data,label,kw,tasks,sha256(),v.parse)

    def test_changed_after_consumption(self):
        name = next(iter(self.blocks))
        ev = v.Evidence()
        path = self.folder/(name+'.jsonl')
        data = ev.read(path,self.blocks[name]['sha256'])
        try:
            write(path,b'')
            with self.assertRaisesRegex(ValueError,'digest'):
                ev.recheck()
        finally:
            write(path,data)


if __name__ == '__main__':
    v.runtime()
    unittest.main()
