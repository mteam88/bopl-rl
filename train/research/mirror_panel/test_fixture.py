"""CPU contract tests. Real schedule and serialization; invented actors and outcomes."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mirror_panel import fixture as m, run as runner
from response.run import canonical


def key(kit):
    return tuple(sorted(kit))


class TestSchedule(unittest.TestCase):
    def test_physical_grid(self):
        worlds, streams, blocks = set(), set(), set()
        for label, rival, kw in m.scenarios():
            block = tuple(label.values())
            self.assertNotIn(block, blocks)
            blocks.add(block)
            self.assertEqual(kw['pairs']*2, kw['n_slots'])
            self.assertEqual(kw['temp_a'], kw['temp_b'])
            self.assertEqual(kw['temp_a'], [1.]*3)
            self.assertFalse(kw['use_bf16'] or kw['swap_kits'])
            rows, tasks = m.f.schedule(kw)
            base = kw['seed_base']
            streams.update((base*13+1, base*17+2))
            self.assertEqual(Counter(r['map'] for r in rows), dict.fromkeys(range(124), 2))
            for i,(r,t) in enumerate(zip(rows,tasks,strict=True)):
                p,side = divmod(i,2)
                x,y = kw['a_kits'][p],kw['b_kits'][p]
                self.assertEqual((r['pair'],r['side'],r['a_kit'],r['seed']), (p,side,x,base+p))
                self.assertEqual(r['kits'], y+x if side else x+y)
                self.assertTrue(set(r['kits']) <= set(m.t.POOL))
                self.assertEqual((t.side_a,t.map,t.seed,t.max_ticks,list(t.kits)),
                                 (side,r['map'],base+p,10800,r['kits']))
                for f in ('bot_kind','bot_level','delay','actflags'):
                    self.assertEqual(list(getattr(t, f)), [0,0])
                self.assertEqual(list(t.ablate), [112,112])
                worlds.add(t.seed)
        self.assertEqual((len(blocks),len(worlds),len(streams)), (32,3968,64))
        self.assertEqual(m.fingerprint()['games'],23808)

    def test_kit_coverage(self):
        authored = {key(k) for k in m.f.lineups(m.p.MIX)}
        ext = {key(k) for k in m.f.KITS}
        self.assertTrue(ext.isdisjoint(authored))
        roles, pressure, orders = defaultdict(list), defaultdict(list), defaultdict(Counter)
        for label,rival,kw in m.scenarios():
            cell = label['cell']
            counts = Counter()
            for row in m.f.schedule(kw)[0][::2]:
                x,y = tuple(row['kits'][:3]),tuple(row['kits'][3:])
                if cell == 'same':
                    self.assertEqual(rival,'base')
                    self.assertEqual(key(x),key(y))
                    self.assertNotEqual(x,y)
                    counts[key(x)] += 1
                elif cell == 'external':
                    self.assertEqual(rival,'s2')
                    self.assertNotEqual(key(x),key(y))
                    roles[label['seed'],row['map']].append((x,y))
                    orders[key(x),key(y)][x,y] += 1
                    counts[key(x)] += 1
                elif cell == 'stress':
                    self.assertEqual(rival, ('close-brawl','magnet-pull')[label['block']%2])
                    pressure[rival,row['map']].append(y)
                    counts[y] += 1
                else:
                    self.assertEqual((cell,rival),('iid','base'))
            if cell == 'same':
                self.assertEqual(set(counts), authored)
                self.assertEqual(set(counts.values()), {5,6})
            if cell in ('external','stress'):
                self.assertEqual(sorted(counts.values()), [31]*4)
        self.assertEqual((len(roles),len(pressure),len(orders)),(248,248,12))
        for pairs in roles.values():
            self.assertEqual({key(x) for x,y in pairs}, ext)
            self.assertEqual(set(pairs), {(y,x) for x,y in pairs})
        for (rival,_),kits in pressure.items():
            self.assertEqual(set(kits),set(map(tuple,m.t.KITS[rival])))
        for c in orders.values():
            self.assertIn(sum(c.values()),(82,83))
            self.assertEqual(len(c),36)
            self.assertEqual(set(c.values()),{2,3})


def simulate(folder):
    models, ledger = {}, {}
    for name,label,actor,rival,kw in m.batches():
        a,b = (m.f.ROOT/models.setdefault(k,dict(path=f'test/{k}.bin'))['path'] for k in (actor,rival))
        batch = m.f.schedule(kw)[0]
        for i,row in enumerate(batch):
            death = dict(self=0,opponent=0,environment=0,other=0)
            row.update(a=str(a.resolve()),b=str(b.resolve()),seed_base=kw['seed_base'],ticks=900,
                       outcome='a' if label['arm']=='mirror' else 'b',draw_kind=None,
                       deaths=[dict(death,environment=1),death],behavior={'engage_s':None if i%2 else 1.4})
        batch[-1].update(outcome='draw',draw_kind='timeout',ticks=10800)
        data = b''.join(map(canonical,batch))
        (folder/f'{name}.jsonl').write_bytes(data)
        ledger[name] = m.t.receipt(data,batch)
    allocation = dict(models=models,pin='synthetic')
    m.audit.save(folder/'plan.json', allocation)
    m.audit.save(folder/'receipt.json', dict(allocation=m.audit.checksum(allocation),blocks=ledger))
    return allocation


class TestLedger(unittest.TestCase):
    def test_reconstruct(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            plan = simulate(folder)
            report = m.reconstruct(folder,plan)
            self.assertEqual(report['eligible'],dict(ordinary=False,mirror=True))
            self.assertEqual(report['arms']['mirror']['timeouts'],32)
            for group in report['telemetry'].values():
                self.assertEqual((group['games'],group['a_deaths_environment'],group['never_close'],
                                  group['contact_centiseconds_sum']),(1984,1984,992,992*140))
            with self.assertRaisesRegex(ValueError,'allocation drift'):
                m.reconstruct(folder,dict(plan,pin='different'))
            name,_,_,_,_ = next(m.batches())
            path = folder/f'{name}.jsonl'
            original = path.read_bytes()
            first,rest = original.split(b'\n',1)
            row = json.loads(first)
            for bad,reason in [(dict(side=1),'actor drift'), (dict(a='other'),'actor drift'),
                               (dict(kits=[2]*6),'actor drift'),(dict(draw_kind='timeout'),'bad result'),
                               (dict(behavior={'engage_s':-1}),'contact time'),
                               (dict(deaths=[dict(row['deaths'][0],other=True),row['deaths'][1]]),'death count')]:
                path.write_bytes(canonical(dict(row,**bad))+rest)
                with self.assertRaisesRegex(ValueError,reason):
                    m.reconstruct(folder,plan)
            path.write_bytes(rest)
            with self.assertRaisesRegex(ValueError,'incomplete batch'):
                m.reconstruct(folder,plan)
            path.write_bytes(first+b' \n'+rest)
            with self.assertRaisesRegex(ValueError,'batch receipt mismatch'):
                m.reconstruct(folder,plan)
            path.write_bytes(original)
            (folder/'extra.jsonl').touch()
            with self.assertRaisesRegex(ValueError,'extra raw files'):
                m.reconstruct(folder,plan)

    def test_nonfinite_and_preflight(self):
        for v in (float('inf'),float('nan'),True,7):
            with self.assertRaisesRegex(ValueError,'contact time'):
                m._telemetry(Counter(),dict(ticks=120,deaths=[dict(self=0,opponent=0,environment=0,other=0)]*2,
                                            behavior={'engage_s':v}))
        models = {k:dict(sha256=k,metadata_sha256=k+'-m') for k in [*m.OPP,'fake']}
        receipts = {a:dict(a=[a,a+'-m'],b=[b,b+'-m'],seed=s,device='cuda',rows=992,max_abs=0.)
                    for a,b,s in runner.pilots(models)}
        runner.check_parity(models,receipts)
        for change in (dict(a=['bad','bad']),dict(device='cpu'),dict(rows=0),dict(max_abs=float('nan'))):
            with self.assertRaises(ValueError):
                runner.check_parity(models,dict(receipts,fake=dict(receipts['fake'],**change)))


if __name__ == '__main__':
    unittest.main()
