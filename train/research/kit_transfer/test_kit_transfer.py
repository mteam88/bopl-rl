"""KX01 CPU tests. No real results, inference, games or CUDA calls."""
from collections import Counter
import fcntl
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import kit_transfer as t


class KitTransfer(unittest.TestCase):
    def tmp(self):
        return Path(self.enterContext(TemporaryDirectory(dir=t.HERE)))

    def test_native_pairing_and_exclusions(self):
        p = t.p
        forbidden = {tuple(sorted(row[3:])) for seed in t.rsp.SEEDS
                     for row in t.rsp.lineups('close-brawl', seed)}
        worlds = set()
        for panel, _, _, _, kw in p.scenarios():
            worlds.update(range(kw['seed_base'], kw['seed_base']+124))
            if panel != 'broad':
                forbidden.update(map(t.unordered, kw['b_kits' if panel == 'gate' else 'a_kits']))
        for _, _, _, _, _, kw in t.tx.blocks():
            worlds.update(range(kw['seed_base'], kw['seed_base']+124))
            forbidden.update(map(t.unordered, kw['b_kits']))
        self.assertEqual(len(forbidden),6807)
        draws, attacks, names = {}, {}, set()
        for name, k, track, rival, pilot, kw in t.blocks():
            names.add(name)
            self.assertFalse(kw['swap_kits'] or kw['use_bf16'])
            self.assertEqual((kw['temp_a'],kw['temp_b']),([1.]*3,[1.]*3))
            rows, tasks = p.schedule(kw)
            self.assertEqual(sorted(r['map'] for r in rows[::2]),list(range(124)))
            self.assertEqual(kw['n_slots'],len(tasks))
            for i, (row, task) in enumerate(zip(rows,tasks,strict=True)):
                pair, side = divmod(i,2)
                self.assertEqual((row['side'],row['pair'],row['seed'],row['map']),
                                 (task.side_a,pair,task.seed,task.map))
                self.assertEqual((task.side_a,task.seed,task.max_ticks),(side,487000000+1000*k+pair,10800))
                self.assertEqual((list(task.delay),list(task.actflags),list(task.ablate)),([0,0],[0,0],[112,112]))
                self.assertNotIn(task.seed,worlds)
                self.assertEqual(list(task.kits),row['kits'])
                a, b = list(task.kits)[3*side:3*side+3], list(task.kits)[3*(1-side):3*(1-side)+3]
                self.assertEqual(row['a_kit'],a)
                self.assertNotIn(t.unordered(b),forbidden)
                info = pair, task.seed, b
                self.assertEqual(draws.setdefault((k,task.map),info),info)
                self.assertEqual(attacks.setdefault((k,track,task.map),a),a)
        self.assertEqual((len(names),len(draws),len(attacks)),(72,496,1488))
        self.assertEqual(len({t.unordered(x) for _,_,x in draws.values()}),496)
        self.assertEqual(len({seed for _,seed,_ in draws.values()}),496)

    def test_attack_draws(self):
        rng = random.Random('KX01:attacks:random')
        new = set(range(2,39)) - {12,15,2,6,9,11,20,37}
        counts = Counter()
        for k, track, kw in t.fixtures():
            actual = kw['a_kits']
            original = t.p.teacher.KITS['close-brawl'][k]
            if track == 'original':
                self.assertEqual(actual,[original]*124)
            elif track == 'replace':
                per_slot = [Counter() for _ in range(3)]
                for kit in actual:
                    slot, = [i for i in range(3) if kit[i] != original[i]]
                    per_slot[slot][kit[slot]] += 1
                    counts[kit[slot]] += 1
                for slot, c in enumerate(per_slot):
                    self.assertEqual(sum(c.values()),41 + int(slot == k%3))
                    self.assertEqual(set(c),new)
                    self.assertEqual(set(c.values()),{1,2})
            else:
                self.assertEqual(actual,[rng.choices(t.rsp.IDS,k=3) for _ in range(124)])
        self.assertEqual(set(counts.values()),{17,18})
        self.assertEqual(t.audit(),dict(worlds=496, unique_ordered=489, unique_unordered=473,
                         original_ordered=0, max_shared_ids={0:268,1:207,2:21},
                         unordered_training_defender=27, defender_distinct_ids={1:1,2:34,3:461}))

    def synthetic(self, choose):
        root, records = self.tmp(), {}
        for name, k, track, rival, pilot, kw in t.blocks():
            rows = []
            a, b = t.p.endpoint(pilot,0), t.RIVALS[rival]
            for r in t.p.schedule(kw)[0]:
                win, ticks = choose(track, rival, pilot, r['map'])
                rows.append(dict(r, a=str(a.resolve()), b=str(b.resolve()), seed_base=kw['seed_base'],
                                 outcome='draw' if ticks==10800 else 'a' if win else 'b', ticks=ticks,
                                 draw_kind='timeout' if ticks==10800 else None))
            path = root/f'{name}.jsonl'
            data = b''.join(map(t.canonical,rows))
            path.write_bytes(data)
            records[name] = t.d.check_batch(name,a,b,kw,t.p.teacher.receipt(data,rows),path)
        t.d.save(root/'receipt.json',dict(pin='pin',upstream={},blocks=records))
        return root, t.report(root,'pin',{})

    def test_primary_only_and_receipts(self):
        root, report = self.synthetic(lambda tr,r,a,m: ((a!='base') == (tr=='random'),100))
        self.assertEqual(report['games'],17856)
        self.assertTrue(report['transfer'])
        for tr in ('original','replace','random'):
            panel = report['panels'][tr]
            self.assertEqual(panel['pilots']['base']['games'],1984)
            self.assertEqual(panel['pooled']['score']['paired_deltas'],[1. if tr=='random' else -1.]*124)
        self.assertEqual(report['panels']['random']['splits']['shared_0']['base']['games'],268*4)
        desc = report['descriptive']
        self.assertEqual(desc['random_minus_original_score_lift']['paired_deltas'], [2.]*124)
        self.assertEqual(desc['disjoint_random'], dict(worlds=268, games_per_pilot=1072, score_lift=1.))
        with self.assertRaisesRegex(ValueError,'receipt drift'):
            t.report(root,'pin',{'wrong':True})
        first = root/'k0_original_70b_r12881.jsonl'
        data = first.read_bytes()
        first.write_bytes(data.replace(b'"side":0',b'"side":1',1))
        with self.assertRaisesRegex(ValueError,'task or actor'):
            t.report(root,'pin',{})
        first.write_bytes(data.split(b'\n',1)[1])
        with self.assertRaisesRegex(ValueError,'incomplete batch'):
            t.report(root,'pin',{})

    def test_signs_not_hidden_by_pooling(self):
        _, report = self.synthetic(lambda tr,r,a,m: (r=='70b' and a=='r12881',100))
        self.assertFalse(report['transfer'])
        self.assertEqual({k for k,v in report['checks'].items() if not v},{'r13137','s2'})
        self.assertEqual(report['panels']['random']['pooled']['score']['delta'],.25)

    def test_map_uncertainty(self):
        _, report = self.synthetic(lambda tr,r,a,m: (m<6 if a!='base' else 6<=m<8,100))
        self.assertFalse(report['transfer'])
        self.assertEqual({k for k,v in report['checks'].items() if not v},{'lower_positive'})
        self.assertAlmostEqual(report['panels']['random']['pooled']['score']['delta'],4/124)

        # Same varying map effects on random and original cancel exactly.
        diff = report['descriptive']['random_minus_original_score_lift']
        self.assertEqual((diff['delta'],diff['sd']),(0.,0.))

    def test_minimum_effect(self):
        _, report = self.synthetic(lambda tr,r,a,m: (a!='base' and m<2,100))
        self.assertFalse(report['transfer'])
        self.assertFalse(report['checks']['lift_2pp'])
        self.assertTrue(report['checks']['late_as_draw_positive'])

    def test_cutoff_and_stall_veto(self):
        def choose(tr,r,a,m):
            if a=='base':
                return m<80,6959
            return True,6960 if m<120 else 10800
        _, report = self.synthetic(choose)
        self.assertFalse(report['transfer'])
        self.assertEqual({k for k,v in report['checks'].items() if not v},
                         {'late_as_draw_positive','late_guard','timeout_guard'})

    def test_gate_must_be_complete_pinned_and_positive(self):
        root = self.tmp()
        self.enterContext(patch.object(t.p,'D',root))
        self.enterContext(patch.object(t.d,'OUT',root))
        self.enterContext(patch.object(t.d,'dependencies',return_value={}))
        self.enterContext(patch.object(t.d,'identities',return_value={}))
        result = self.enterContext(patch.object(t.p,'results',return_value={'advance':False}))
        self.enterContext(patch.object(t.d,'checksum',return_value=t.D01))
        with self.assertRaisesRegex(ValueError,'no completed'):
            t.upstream({},{})
        result.assert_not_called()
        t.d.save(root/'plan.json',dict(spec={},pin=t.D01,upstream={}))
        t.d.save(root/'summary.json',dict(advance=False))
        with patch.object(t.tx,'D01','drift'), self.assertRaisesRegex(ValueError,'wrong D01 pin'):
            t.upstream({},{})
        result.assert_not_called()
        with self.assertRaisesRegex(ValueError,'no verified D01 pass'):
            t.upstream({},{})
        result.return_value = {'advance':True}
        with self.assertRaisesRegex(ValueError,'no verified D01 pass'):
            t.upstream({},{})
        (root/'summary.json').write_bytes(t.canonical(result.return_value))
        self.assertEqual(t.upstream({},{}),dict(pilots={},gate_sha256=t.digest(root/'summary.json')))

    def mock_runner(self, delay=0):
        root = self.tmp()
        self.enterContext(patch.object(t.p,'A',root))
        self.enterContext(patch.object(t,'OUT',root/'mock'))
        self.enterContext(patch.dict(os.environ,{'BOPL_BAD_ENV':'old'}))
        self.enterContext(patch.object(t.d,'OUT',root/'gate'))
        self.enterContext(patch.object(t.rsp,'guard'))
        self.enterContext(patch.object(t.rsp,'preflight'))
        self.enterContext(patch.object(t,'freeze',return_value=({},'spec','plan')))
        self.enterContext(patch.object(t,'upstream',return_value={}))
        self.enterContext(patch.object(t.signal,'alarm'))
        torch = self.enterContext(patch.object(t.p.gpu,'torch'))
        torch.cuda.device_count.return_value = 1
        torch.backends.cuda.matmul.allow_tf32 = False

        def load(path,device,use_bf16):
            actor = SimpleNamespace(hidden=512,aim_ar=1,use_bf16=use_bf16)
            return dict(path=str(Path(path).resolve()),ablate=112,actflags=0,actor=actor)

        def mock(a,b,pa_loaded,pb_loaded,games_out,**kw):
            self.assertNotIn('BOPL_BAD_ENV',os.environ)
            self.assertEqual((kw['delay_a'],kw['delay_b']),(0,0))
            rows = [dict(row,a=str(Path(a).resolve()),b=str(Path(b).resolve()),seed_base=kw['seed_base'],
                         ticks=10,outcome='a',draw_kind=None) for row in t.p.schedule(kw)[0]]
            data = b''.join(map(t.canonical,rows))
            games_out.write_bytes(data)
            return dict(t.p.teacher.receipt(data,rows),delay_b=delay)

        self.enterContext(patch.object(t.p.gpu,'parse_participant',side_effect=load))
        match = self.enterContext(patch.object(t.p.gpu,'evaluate_matchup',side_effect=mock))
        return t.d.checksum({}), match

    def test_mock_runner_precommit(self):
        pin, match = self.mock_runner()
        with self.assertRaisesRegex(ValueError,'KX01 input drift'):
            t.run('wrong',{})
        t.upstream.assert_not_called()

        def changed(spec, plan):
            self.assertEqual((spec,plan),('spec','plan'))
            with (t.p.A/'research-gpu.lock').open('a') as other:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return {'new':'provenance'}

        t.upstream.side_effect = changed
        with self.assertRaisesRegex(ValueError,'D01 provenance drift'):
            t.run(pin,{})
        t.upstream.side_effect = ValueError('no verified D01 pass')
        with self.assertRaisesRegex(ValueError,'no verified D01 pass'):
            t.run(pin,{})
        self.assertFalse(t.OUT.exists())
        t.rsp.preflight.assert_not_called()
        t.p.gpu.torch.cuda.device_count.assert_not_called()
        match.assert_not_called()

    def test_mock_runner_pause(self):
        pin, match = self.mock_runner()
        for folder in (t.d.OUT, t.p.A/'horizon01/panel', t.OUT):
            folder.mkdir(parents=True)
            (folder/'PAUSE').touch()
            with self.assertRaisesRegex(ValueError,'paused:'):
                t.run(pin,{})
            (folder/'PAUSE').unlink()
        t.freeze.assert_not_called()
        match.assert_not_called()

    def test_mock_runner_pause_before_publication(self):
        pin, match = self.mock_runner()
        self.enterContext(patch.object(t, 'blocks', return_value=[next(t.blocks())]))
        def pause(folder, pin, provenance):
            (folder/'PAUSE').touch()
            return {}
        self.enterContext(patch.object(t, 'report', side_effect=pause))
        with self.assertRaisesRegex(ValueError,'paused:'):
            t.run(pin,{})
        match.assert_called_once()
        self.assertEqual(t.upstream.call_count, 2)
        self.assertTrue((t.OUT/'receipt.json').exists())
        self.assertFalse((t.OUT/'summary.json').exists())

    def test_mock_runner_delay_drift(self):
        pin, match = self.mock_runner(delay=9)
        with self.assertRaisesRegex(ValueError,'delay_b'):
            t.run(pin,{})
        match.assert_called_once()
        self.assertFalse((t.OUT/'receipt.json').exists())
        with self.assertRaises(FileExistsError):
            t.run(pin,{})


if __name__ == '__main__':
    unittest.main()
