from collections import Counter
from itertools import islice
from io import BytesIO
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mix_design import design as d, deals

MAPS = json.loads((d.r.ROOT/'native/data/map-sets.json').read_bytes())['training-111']
SEED = 73413  # synthetic, not a study assignment


class Design(unittest.TestCase):
    def test_config(self):
        commands = [d.command(k, SEED, d.HERE) for k in ('F','M')]
        diff = [(commands[0][i-1], f, m) for i,(f,m) in enumerate(zip(*commands,strict=True)) if f != m]
        self.assertEqual(diff, [('--workers','192','128'), ('--historical-every','1','2')])
        for arm, physical, padded, frozen in [('F',491520000,737280000,245760000), ('M',327680000,409600000,81920000)]:
            a = d.ARMS[arm]
            self.assertEqual(a.clocks(10000),dict(game_steps=physical, learner_steps=245760000, padded=padded,
                             opponent_game_decisions=frozen, self_play_learner=245760000-frozen))
            self.assertRaises(ValueError,a.clocks,10001)
            cfg = d.expected(arm,SEED)
            self.assertEqual(cfg['training_maps'],MAPS)
            self.assertEqual(tuple(cfg['loadouts']['pool']),deals.IDS)
            env = cfg['native']['env']
            self.assertEqual((env['learner_delay'],env['action_repeat'],env['loadout_no_dup'],env['mirror_share_ppm']), (0,4,0,0))
            self.assertNotIn('loadout_learner_first',env)
            self.assertEqual(cfg['native']['train']['minibatch_size'],12288)

    def test_parser(self):
        output = subprocess.check_output([sys.executable, '-B',d.HERE/'resolve.py'], timeout=90,
                                         env=dict(os.environ,PYTHONPATH=str(d.r.fp32.PRIVATE)),text=True)
        self.assertEqual(output.splitlines(),[f"{k} {c['learner_steps']} {d.dc.design.pin(c)}"
                         for k in ('F','M') for short in (True,False) for c in [d.expected(k,SEED,short=short)]])

    def test_permutation(self):
        sys.path.insert(0,str(d.r.ROOT/'train'))
        from native_vector import NativeVector
        for a in d.ARMS.values():
            with patch('native_vector.C.CDLL',return_value=MagicMock()), patch('native_vector.counters.bind'):
                v = NativeVector(d,a.workers,4,2,a.every)
            self.assertEqual((v.learner_rows,v.primary_rows,v.total_agents,v.historical_per_bank),(192,48,a.padded,a.historical//2))
            before = np.zeros((a.workers,22),dtype=np.int32)
            before[:,[0,1,2,3,5]] = v.expected_layout()
            self.assertEqual(v.permutation(before).tolist(), [x for i in range(a.workers) for x in a.slots(i)])

    def test_paired_worlds_not_roles(self):
        for i in range(128):
            f,m = (deals.stream(SEED,i,MAPS,a.bank(i)!=-1) for a in d.ARMS.values())
            pairs = [(next(f), next(m)) for _ in range(32)]
            self.assertTrue(all(a[:2]+a[3:] == b[:2]+b[3:] for a,b in pairs))
            self.assertEqual({b[2] for _,b in pairs},{0,1} if i%2 else {0})
            self.assertEqual(all(a[2] == b[2] for a,b in pairs),bool(i%2))

    def test_header_oracle(self):
        with TemporaryDirectory() as tmp:
            exe = Path(tmp)/'oracle'
            subprocess.run(['cc','-O2','-Itrain','-Isim/abi',d.HERE/'draw.c','-lm','-o',exe],
                           cwd=d.r.ROOT,check=True,timeout=30)
            n = 128
            for seed in (SEED,SEED+256):
                for arm,a in d.ARMS.items():
                    env = d.expected(arm,seed)['native']['env']
                    args = [seed,a.workers,a.every,n,env['loadout_pool'],env['loadout_pool_hi'],
                            *(env['training_map_mask'+suffix] for suffix in ('','_hi','_2','_3'))]
                    raw = subprocess.check_output([exe],input=' '.join(map(str,args)).encode(),timeout=15)
                    expect = (row for i in range(a.workers) for row in islice(deals.stream(seed,i,MAPS,a.bank(i)!=-1),n))
                    for c,py in zip(struct.iter_unpack('=9I',raw),expect,strict=True):
                        self.assertEqual(c,py)


def frames(a):
    maps = Counter()
    groups = Counter()
    roles = {key:Counter() for key in ('self','frozen','historical_learner')}
    for n in range(4):
        layout, kits, pins = [], [], []
        for i in range(a.workers):
            bank = a.bank(i)
            gap = 1 + i%3
            ordinal = (2,2,2+gap,3+gap)[n]
            draws = list(islice(deals.stream(SEED,i,MAPS,bank!=-1),ordinal))
            _,m,s,*ids = draws[-1]
            slots = a.slots(i)
            layout.append([len(slots),2,2 if bank!=-1 else 0,bank+1,s,bank,ordinal,n*128,*slots,*([-1]*(14-len(slots)))])
            kits.append(ids)
            pins.append([m,0,0,0])
            if n<2:
                continue
            for _,arena,seat,*pair in draws[1 if n==2 else ordinal-2:-1]:
                maps[str(arena)] += 1
                groups[bank] += 1
                for p in range(2):
                    key = 'self' if bank==-1 else 'historical_learner' if p==seat else 'frozen'
                    roles[key].update(map(str,pair[p*3:p*3+3]))
        counts = dict(learner_steps=24576*n,game_steps=n*256*a.workers,opponent_game_decisions=n*128*a.historical,
                      matches=maps.total(),learner_terminals=maps.total()+groups[-1],map_matches=dict(maps),delays=[1,1],flags=[1,1],writers=[0,0])
        yield layout,kits,pins,counts,groups.copy(),roles


class Trace(unittest.TestCase):
    def test_ledgers(self):
        for arm,a in d.ARMS.items():
            audit = deals.Audit(arm,SEED,MAPS,3)
            for layout,kits,pins,counts,groups,roles in frames(a):
                self.assertRaises(ValueError,audit.finish,[],0)
                audit.observe(*(np.asarray(v,dtype='<i4') for v in (layout,kits,pins)),counts)
            self.assertRaises(ValueError,audit.finish,[groups[0],groups[1]+1],sum(groups[b] for b in (0,1)))
            self.assertRaises(ValueError,audit.finish,iter([float(groups[0]),groups[1]]),groups[0]+groups[1])
            result = audit.finish([groups[0],groups[1]],groups[0]+groups[1])
            self.assertEqual(result['matches'],groups.total())
            for role,c in roles.items():
                self.assertEqual(result['slots_by_ability'][role],{str(k):c[str(k)] for k in deals.IDS})
            for bank,route in enumerate(('self','bank0','bank1'),start=-1):
                g = Counter(result['by_route'][route])
                self.assertEqual(g['games'],groups[bank])
                self.assertEqual(g['boundary_witnessed'],2*sum(a.bank(i)==bank for i in range(a.workers)))
                self.assertEqual(g['reconstruction_only'],groups[bank]-g['boundary_witnessed'])
            self.assertRaises(ValueError,audit.observe,layout,kits,pins,counts)
            self.assertRaisesRegex(ValueError,"incomplete trace",audit.finish,[groups[0],groups[1]],groups[0]+groups[1])

    def test_recorder_to_replay(self):
        for arm,a in d.ARMS.items():
            audit = deals.Audit(arm,SEED,MAPS,3)
            trace, counters = BytesIO(), BytesIO()
            for layout,kits,pins,counts,groups,_ in frames(a):
                live = [counts.pop(k) for k in ('delays','flags','writers')]
                counts['telemetry'] = [0.0]*16
                counts['telemetry'][12] = float(counts.pop('learner_terminals'))
                audit.record(layout,kits,pins,counts,live,trace,counters)
            banks = [groups[0],groups[1]]
            valid = audit.finish(banks,sum(banks))
            def check(binary=trace.getvalue(), lines=counters.getvalue(), games=sum(banks)):
                return deals.replay(arm,SEED,MAPS,3,BytesIO(binary),BytesIO(lines),banks,games)
            self.assertEqual(valid,check())
            if arm == 'M':
                self.assertRaisesRegex(ValueError,'historical ledger',check,games=groups.total())
            self.assertRaisesRegex(ValueError,'short boundary',check,binary=trace.getvalue()[:-1])
            self.assertRaisesRegex(ValueError,'extra boundary',check,lines=counters.getvalue()+b'X')
            lines = counters.getvalue().splitlines(keepends=True)
            for key, value in [('learner_terminals',groups.total()+1),('matches',0),('delays',[1,0]),
                               ('map_matches',{}),('game_steps',0),('extra',0)]:
                wrong = dict(json.loads(lines[-1]), **{key:value})
                with self.subTest(arm=arm,key=key):
                    self.assertRaises(ValueError,check,lines=b''.join(lines[:-1])+deals.canonical(wrong))
            for bad in (True,-1,1.1,float('nan'),float('inf')):
                counts['telemetry'][12] = bad
                self.assertRaises(ValueError,deals.enriched,counts,live)

    def test_no_reset_at_limit(self):
        for arm,a in d.ARMS.items():
            layout,kits,pins,counts,*_ = next(frames(a))
            audit = deals.Audit(arm,SEED,MAPS,22)
            def observe(n):
                for row in layout:
                    row[7] = 128*n
                audit.observe(layout,kits,pins,dict(counts, **a.clocks(n)))
            for n in range(22):
                observe(n)  # through 2,688 decisions
            self.assertRaisesRegex(ValueError,'reset gap',observe,22)
            self.assertRaisesRegex(ValueError,'invalidated',observe,22)

    def test_drift(self):
        a = d.ARMS['M']
        start = next(frames(a))[:4]
        def reject():
            audit = deals.Audit('M',SEED,MAPS,1)
            self.assertRaises(ValueError,audit.observe,*start)
            self.assertRaises(ValueError,audit.observe,*start)
        for rows in start[:3]:
            for i in (0,1,3):
                for col in range(len(rows[i])):
                    rows[i][col] += 1
                    reject()
                    rows[i][col] -= 1
            saved = rows.pop()
            reject()
            rows.append(saved)
        counts = start[-1]
        for key in counts:
            saved = counts[key]
            counts[key] = {'0':1} if key=='map_matches' else [0,1] if isinstance(saved,list) else 1
            reject()
            counts[key] = saved


if __name__ == '__main__':
    unittest.main()
