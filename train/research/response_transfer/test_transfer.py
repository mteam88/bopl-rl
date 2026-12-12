"""CPU fixtures and mock outcomes only. Never load an actor or start a game."""
from collections import Counter
import os
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import transfer as t


class Transfer(unittest.TestCase):
    def test_pairing(self):
        p = t.p
        forbidden = {tuple(sorted(r[3:])) for seed in p.rsp.SEEDS for r in p.rsp.lineups(p.FAMILY,seed)}
        worlds = set()
        for track, _, _, _, kw in p.scenarios():
            worlds.update(range(kw['seed_base'], kw['seed_base'] + 124))
            if track != 'broad':
                forbidden.update(tuple(sorted(r)) for r in kw['b_kits' if track == 'gate' else 'a_kits'])
        draws, counts = {}, Counter()
        for name, kit, turn, rival, pilot, kw in t.blocks():
            counts[kit,turn,rival,pilot] += 1
            rows, native = t.schedule(kw, rival)
            self.assertEqual(sorted(r['map'] for r in rows[::2]), list(range(124)))
            self.assertEqual(kw['n_slots'], len(native))
            self.assertFalse(kw['use_bf16'] or kw['swap_kits'])
            original = p.teacher.KITS[p.FAMILY][kit]
            for i, (r, task) in enumerate(zip(rows, native, strict=True)):
                pair, side = divmod(i, 2)
                self.assertEqual(list(task.delay), [0,0])
                self.assertEqual(list(task.actflags), [0,0])
                self.assertEqual((task.ablate[side],task.ablate[1-side]), (112,16 if rival=='k2' else 112))
                self.assertEqual((task.seed,task.map,task.side_a), (r['seed'],r['map'],side))
                self.assertNotIn(task.seed, worlds)
                a, b = list(task.kits)[3*side:3*side+3], list(task.kits)[3*(1-side):3*(1-side)+3]
                self.assertEqual(a, original[turn:] + original[:turn])
                self.assertEqual(a, r['a_kit'])
                self.assertNotIn(tuple(sorted(b)), forbidden)
                info = (pair, task.seed, b)
                self.assertEqual(draws.setdefault((kit,task.map),info),info)
        self.assertEqual((len(counts), set(counts.values())),(72,{1}))
        self.assertEqual(len({seed for _,seed,_ in draws.values()}), 496)
        self.assertEqual(len({tuple(sorted(x)) for _,_,x in draws.values()}),496)
        self.assertEqual(Counter(len(set(x)) for _,_,x in draws.values()), {3:463, 2:33})

    def synthetic(self, choose):
        folder = Path(self.enterContext(TemporaryDirectory()))
        records = {}
        for name, kit, turn, rival, pilot, kw in t.blocks():
            rows = []
            a, b = t.p.endpoint(pilot,0), t.RIVALS[rival]
            for r in t.schedule(kw,rival)[0]:
                win, ticks = choose(kit,turn,rival,pilot,r['map'],r['side'])
                rows.append(dict(r, a=str(a.resolve()), b=str(b.resolve()), seed_base=kw['seed_base'],
                                 outcome='draw' if ticks==10800 else 'a' if win else 'b', ticks=ticks,
                                 draw_kind='timeout' if ticks==10800 else None))
            path = folder/f'{name}.jsonl'
            data = b''.join(map(t.canonical, rows))
            path.write_bytes(data)
            records[name] = t.d.check_batch(name,a,b,kw,t.p.teacher.receipt(data,rows),path)
        t.d.save(folder/'receipt.json', dict(pin='pin',upstream={},blocks=records))
        return folder, t.report(folder,'pin',{})

    def test_only_novel_counts(self):
        folder, report = self.synthetic(lambda k,o,r,a,m,i: ((a!='base') == bool(o),100))
        self.assertEqual(report['games'],17856)
        self.assertTrue(report['transfer'])
        self.assertEqual(report['panels']['original']['pooled']['score']['delta'],-1)
        self.assertEqual(report['panels']['novel']['pilots']['base']['games'],3968)
        self.assertEqual(report['panels']['novel']['pooled']['score']['paired_deltas'],[1.]*124)
        with self.assertRaisesRegex(ValueError, 'receipt drift'):
            t.report(folder,'wrong',{})
        first = next(folder.glob('*.jsonl'))
        first.write_bytes(first.read_bytes().replace(b'"side":0',b'"side":1',1))
        with self.assertRaisesRegex(ValueError,'task or actor'):
            t.report(folder,'pin',{})

    def test_only_one_response_and_rival(self):
        _, report = self.synthetic(lambda k,o,r,a,m,i: (r=='k2' and a=='r12881',100))
        self.assertFalse(report['transfer'])
        self.assertEqual({k for k,v in report['checks'].items() if not v}, {'r13137','s2'})
        self.assertEqual(report['panels']['novel']['pooled']['score']['delta'],.25)

    def test_paired_map_uncertainty(self):
        _, report = self.synthetic(lambda k,o,r,a,m,i: (m<6 if a!='base' else 6<=m<8,100))
        self.assertFalse(report['transfer'])
        self.assertEqual({k for k,v in report['checks'].items() if not v}, {'lower_positive'})
        self.assertAlmostEqual(report['panels']['novel']['pooled']['score']['delta'],4/124)

    def test_late_and_timeout_veto(self):
        def choose(k,o,r,a,m,i):
            if a=='base':
                return m<80, 100
            return True, 6960 if m<120 else 10800
        _, report = self.synthetic(choose)
        self.assertFalse(report['transfer'])
        self.assertEqual({k for k,v in report['checks'].items() if not v},
                         {'late_as_draw_positive','late_guard','timeout_guard'})

    def test_mock_runner_rejects_delay_before_receipt(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(t.p,'A',root))
        self.enterContext(patch.object(t,'OUT',root/'tx'))
        self.enterContext(patch.dict(os.environ, {'BOPL_BAD_ENV':'old'}))
        self.enterContext(patch.object(t.rsp,'preflight'))
        self.enterContext(patch.object(t.signal,'alarm'))
        torch = self.enterContext(patch.object(t.gpu,'torch'))
        torch.cuda.device_count.return_value = 1
        torch.backends.cuda.matmul.allow_tf32 = False

        def load(path, device, use_bf16):
            k2 = path == str(t.RIVALS['k2'])
            actor = SimpleNamespace(hidden=256 if k2 else 512, aim_ar=int(not k2), use_bf16=use_bf16)
            return dict(path=str(Path(path).resolve()), ablate=16 if k2 else 112, actflags=0, actor=actor)

        def mock_match(a, b, pa_loaded, pb_loaded, games_out, **kw):
            self.assertNotIn('BOPL_BAD_ENV', os.environ)
            self.assertEqual((pa_loaded['ablate'],pb_loaded['ablate']), (112,16))
            self.assertEqual((kw['delay_a'],kw['delay_b']), (0,0))
            rows = [dict(row, a=str(Path(a).resolve()), b=str(Path(b).resolve()), seed_base=kw['seed_base'],
                         ticks=10, outcome='a', draw_kind=None) for row in t.schedule(kw,'k2')[0]]
            data = b''.join(map(t.canonical, rows))
            games_out.write_bytes(data)
            return dict(t.p.teacher.receipt(data,rows),delay_b=9)

        self.enterContext(patch.object(t.gpu,'parse_participant',side_effect=load))
        match = self.enterContext(patch.object(t.gpu,'evaluate_matchup',side_effect=mock_match))
        with self.assertRaisesRegex(ValueError,'delay_b'):
            t.run('pin', {})
        match.assert_called_once()
        self.assertFalse((t.OUT/'receipt.json').exists())
        with self.assertRaises(FileExistsError):
            t.run('pin', {})

    def test_gate_required(self):
        with TemporaryDirectory() as root, patch.object(t.p,'D',Path(root)), patch.object(t.d,'OUT',Path(root)), \
             patch.object(t.d,'dependencies',return_value={}), patch.object(t.d,'identities',return_value={}), \
             patch.object(t.p,'results',return_value={'advance':False}):
            t.d.save(Path(root)/'plan.json',dict(spec={},pin=t.D01,upstream={}))
            t.d.save(Path(root)/'summary.json',dict(advance=False))
            with self.assertRaisesRegex(ValueError,'no verified D01 pass'):
                t.upstream({},{})


if __name__ == '__main__':
    unittest.main()
