"""Pure synthetic schedules and games. Never open an experiment directory."""
from collections import Counter
import math
from pathlib import Path
import random
import unittest
from unittest.mock import patch

from . import audit as a


def training():
    seen = set()
    for seed in (12881,13137):
        rng = random.Random(f'response01-{seed}')
        until = len(seen)+256
        while len(seen)<until:
            seen.add(tuple(sorted(rng.choices(a.POOL,k=3))))
    return seen


def synthetic(protocol):
    paths = {p:Path('/synthetic')/p for p in (*a.ARMS,*a.RIVALS[protocol])}
    grid = list(a.fixtures(protocol,training()))
    records,raw = {},{}
    for name,k,track,rival,pilot,kw,tasks in a.batches(protocol,grid):
        data = bytearray()
        wins = draws = 0
        for task in tasks:
            m = task['map']
            # Original lift: 1/2 on maps 0..61. Random: 1/2 on 0..92. TX turn 2: no lift.
            draw = pilot=='base' or m >= {'original':62,'random':93,'t0':62,'t1':124}.get(track,0)
            wins += not draw
            draws += draw
            timeout = track=='replace' and task['side']==1
            t = 10800 if timeout else 6960 if track=='replace' else 6959
            row = dict(task,a=str(paths[pilot]),b=str(paths[rival]),seed_base=kw['seed_base'],
                       ticks=t,outcome='draw' if draw else 'a',
                       draw_kind=('timeout' if timeout else 'both-dead') if draw else None)
            data.extend(a.canonical(row))
        raw[name] = bytes(data)
        records[name] = dict(sha256=a.digest(data),games=248,pairs=124,delay_a=0,delay_b=0,
                             wins=wins,draws=draws,losses=0)
    return grid,paths,records,raw


class Audit(unittest.TestCase):
    def test_no_read_before_closure(self):
        for protocol in a.FOLDERS:
            with patch.object(Path,'read_bytes',return_value=a.canonical(dict(protocol=protocol,pin='x',games=0))) as read:
                with self.assertRaisesRegex(ValueError,'not closed'):
                    a.audit(protocol,'x',Path('/synthetic'))
                read.assert_called_once()
            with patch.object(Path,'read_bytes',side_effect=FileNotFoundError) as read:
                with self.assertRaises(FileNotFoundError):
                    a.audit(protocol,'x',Path('/synthetic'))
                read.assert_called_once()

    def test_kx(self):
        grid,paths,records,raw = synthetic('KX01')
        report,details,interaction = a.summarize('KX01',grid,paths,records,raw.__getitem__)
        self.assertEqual(a.draw_stats(grid,training()),dict(worlds=496,unique_ordered=489,unique_unordered=473,
            original_ordered=0,max_shared_ids={0:268,1:207,2:21},unordered_training_defender=27,
            defender_distinct_ids={1:1,2:34,3:461}))
        self.assertEqual(report['games'],17856)
        self.assertTrue(report['transfer'])
        self.assertEqual(details['random']['games_per_pilot'],1984)
        self.assertEqual(details['random']['splits']['shared_0']['games_per_pilot'],1072)
        self.assertEqual(details['random']['splits']['70b']['lift'],.375)
        self.assertEqual(details['replace']['splits']['slot_0']['games_per_pilot'],166*4)
        self.assertEqual(report['panels']['replace']['pilots']['base']['timeout_rate'],.5)
        self.assertEqual(report['panels']['replace']['pilots']['base']['late_rate'],1.)
        self.assertEqual(interaction['paired_deltas'],[0.]*62+[.5]*31+[0.]*31)
        self.assertEqual(interaction['delta'],.125)
        self.assertAlmostEqual(interaction['sd'],math.sqrt((93*.125**2+31*.375**2)/123))
        self.assertEqual(report['descriptive']['random_minus_original_score_lift'],interaction)

    def test_tx(self):
        grid,paths,records,raw = synthetic('TX01')
        report,details,interaction = a.summarize('TX01',grid,paths,records,raw.__getitem__)
        self.assertEqual(Counter(len(set(kit)) for _,tag,kw,_ in grid if tag=='t0' for kit in kw['b_kits']),
                         {3:463,2:33})
        self.assertEqual(details['novel']['games_per_pilot'],3968)
        self.assertEqual(details['novel']['effects']['score']['delta'],.25)
        self.assertEqual(interaction['delta'],0.)
        self.assertEqual([k for k,v in report['checks'].items() if not v],['rotation_2'])
        self.assertFalse(report['transfer'])
        for seat,expected in enumerate(([112,16],[16,112])):
            packed = a.task_bytes(grid[0][-1][seat],'k2')
            self.assertEqual(len(packed),36)
            self.assertEqual(packed[23:27],bytes(4))
            self.assertEqual(list(a.struct.unpack('<ii',packed[-8:])),expected)

    def test_closed_and_mutated_summary(self):
        # In-memory artifact tree only; catch numeric JSON keys, wrong receipt or silent score drift.
        protocol = 'KX01'
        rl = Path('/synthetic')
        root = rl/a.FOLDERS[protocol]
        grid,paths,records,raw = synthetic(protocol)
        provenance = dict(gate_sha256=a.GATE,pilots={})
        spec = a.frozen(protocol,root,paths,training(),{},{},grid)
        pin = a.digest(a.canonical(spec))
        receipt = a.canonical(dict(pin=pin,upstream=provenance,blocks=records))
        report = a.summarize(protocol,grid,paths,records,raw.__getitem__)[0]
        report.update(protocol=protocol, pin=pin, upstream=provenance,
                      receipt_sha256=a.digest(receipt),audit=spec['audit'])
        files = {root/f'{name}.jsonl':data for name,data in raw.items()}
        inventory = list(files)
        files[root/'receipt.json'] = receipt
        files[root/'summary.json'] = a.canonical(report)
        with patch.object(a,'identities',return_value=(paths,training(),{},{},provenance)), \
             patch.object(a,'frozen',return_value=spec), patch.object(Path,'read_bytes',new=lambda path:files[path]), \
             patch.object(Path,'glob',return_value=inventory):
            self.assertTrue(a.audit(protocol,pin,rl)['transfer'])
            report['panels']['random']['pooled']['score']['paired_deltas'][30] = -.5
            files[root/'summary.json'] = a.canonical(report)
            with self.assertRaisesRegex(ValueError,'paired_deltas'):
                a.audit(protocol,pin,rl)

    def test_bad_batch(self):
        grid,paths,records,raw = synthetic('KX01')
        name,_,_,rival,pilot,kw,tasks = next(a.batches('KX01',grid))
        args = tasks,str(paths[pilot]),str(paths[rival]),kw['seed_base']
        bad = raw[name].splitlines(keepends=True)
        bad[0] = bad[1]
        for data,reason in ((b''.join(bad),'schedule'),(b''.join(bad[1:]),'incomplete')):
            receipt = dict(records[name],sha256=a.digest(data))
            with self.assertRaisesRegex(ValueError,reason):
                list(a.validate_batch(data,receipt,*args))
        with self.assertRaisesRegex(ValueError,'receipt'):
            list(a.validate_batch(raw[name],dict(records[name],delay_a=9),*args))


if __name__=='__main__':
    unittest.main()
