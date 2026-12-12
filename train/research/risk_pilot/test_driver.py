"""Synthetic panels and stub logits only. Never opens an archived game or student shard."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import driver as d
import extract as e
from student import Student, cutoff


def example():
    # A certain, a shared and an impossible rescue, plus one unqueried ordinary root.
    ctx = torch.zeros(4,1028)
    menu = torch.tensor([[[i,0,0] for i in range(4)]]*4, dtype=torch.uint8)
    kind = torch.tensor([2,2,1,0], dtype=torch.int8)
    scores = torch.tensor([[-1,0,-1,-1],[-1,0,0,-1],[-1]*4,[-2]*4], dtype=torch.int8)
    return ctx,menu,kind,scores


class Estimators(unittest.TestCase):
    def test_exact_ties_and_metrics(self):
        self.assertEqual(cutoff(torch.tensor([.75,.75]), torch.tensor([1/3,2/3])), float('inf'))
        self.assertEqual(d.grouped_ap(np.array([.4,.4,.1]), np.array([1,0,1])), (1/2+2/3)/2)
        self.assertIsNone(d.grouped_ap(np.ones(1), np.zeros(1)))
        preds = [((0,'stress',1,7), torch.tensor([.9,.8,.8,.2]), torch.tensor([1,1,0,0]).bool(),
                  torch.tensor([1.,.5,0.,0.]), torch.tensor([1/3,2/3,0.,0.]), 88)]
        rows = d.per_game(preds,.8)
        self.assertEqual(rows[0]['utility6'],0)
        self.assertEqual(rows[0]['advantage6'],6)
        stats = d.summarize(rows,preds)
        self.assertEqual((stats['precision'],stats['recall'],stats['best_recall']), (2/3,1,.75))
        self.assertEqual((stats['fp_per_game'],stats['overflow_games'],stats['batched_ns_per_decision']), (1,1,22))
        no = d.summarize(d.per_game(preds,1.),preds)
        self.assertEqual((no['abstain_games'],no['precision'],no['utility_per_game']), (1,None,0))

    def test_blocks_not_independent_rows(self):
        rows = [dict(level=m, track=d.TRACKS[i%2], utility6=6, advantage6=2)
                for m in range(24) for i in range(16)]
        self.assertTrue(d.gate(rows)['earns_on_policy_test'])
        # Same point estimate; map-cluster interval contains zero.
        for g in rows:
            g['utility6'] = 144 if g['level']==0 else 0
        result = d.gate(rows)
        self.assertEqual(result['utility_ci'][0],0)
        self.assertFalse(result['advantage_confirmatory'])
        for g in rows:
            g['utility6'] = 12 if g['track']=='generalist' else 0
        self.assertFalse(d.gate(rows)['earns_on_policy_test'])
        with self.assertRaises(AssertionError):
            d.gate(rows[1:])

    def test_rank_skipped_when_abstaining(self):
        model = Student(torch.zeros(1,1028),e.THIN)
        rows = [((1,'generalist',0,0), example())]
        with patch.object(model,'preference',side_effect=AssertionError):
            preds = d.predict(model, rows, 1.)
        self.assertEqual(d.per_game(preds,1.)[0]['overrides'],0)

    def test_batch_schedule_without_fitting(self):
        # No parameter updates. Exercise actual CPU minibatching, loss and backward on toys.
        batch = tuple(x.repeat(65, *(1 for _ in x.shape[1:])) for x in example())
        with patch.object(torch.optim.AdamW,'step',return_value=None) as step:
            model, counts = d.train([((0,'stress',0,0), batch)])
        self.assertEqual(counts, [65,65,130])
        self.assertEqual(step.call_count, 20)
        self.assertFalse(model.training)
        e.guard()

    def test_panel_completeness(self):
        with patch.object(e,'read_split',return_value=iter([])):
            with self.assertRaises(AssertionError):
                list(d.panel('test','dummy','dummy'))


class Boundaries(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=e.HERE,prefix='.scratch')))
        stack.enter_context(patch.object(e,'OUT',self.tmp))
        stack.enter_context(patch.object(d,'FIT',self.tmp/'fit'))
        stack.enter_context(patch.object(d,'RESULT',self.tmp/'result'))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def test_shards_and_labels(self):
        # The wrong split has no underlying file. Reading it accidentally would fail.
        (self.tmp/'cal').mkdir()
        path = self.tmp/'cal/fake.npz'
        fs = [{'level':e.MAPS[80],'track':'generalist'}, {'level':e.MAPS[100]}]
        paths = {0:'cal/fake.npz',2:'test/do-not-open.npz'}
        files = {}
        def save(scores):
            ctx,menu,kind,_ = example()
            np.savez(path, context=ctx.numpy(),menu=menu.numpy(),logp=np.zeros((4,4,3)),
                     decision=np.arange(4),kind=kind.numpy(),scores=scores,overflow=7,length=4)
            files[paths[0]] = e.digest(path.read_bytes())
        with patch.object(e,'index',return_value=(fs,paths,files)):
            values = example()[3].numpy()
            save(values)
            [(meta,x,y)] = list(e.read_split('cal','dummy','dummy'))
            self.assertEqual((meta,len(x),len(y)), ((e.MAPS[80],'generalist',0,7),2,2))
            path.write_bytes(b'drift')
            with self.assertRaises(AssertionError):
                list(e.read_split('cal','dummy','dummy'))
            values[-1,:]=0
            save(values)
            with self.assertRaises(AssertionError):
                list(e.read_split('cal','dummy','dummy'))

    def test_one_shot_and_freeze(self):
        model = Student(torch.zeros(1,1028),e.THIN)
        stages = []
        def fake(split,pin,seal):
            stages.append(split)
            return []
        def predictions(model,rows,threshold=None):
            return [((m,d.TRACKS[i%2],i//8,0),torch.tensor([.6]),torch.tensor([True]),
                     torch.tensor([1.]),torch.tensor([1/3]),2) for m in range(24) for i in range(16)]
        with patch.object(e,'index'), patch.object(d,'panel',side_effect=fake), \
             patch.object(d,'train',return_value=(model,[4,2,1])), patch.object(d,'predict',side_effect=predictions):
            d.fit('pin','seal')
            self.assertEqual(stages,['train','cal'])
            token = e.digest((d.FIT/'freeze.json').read_bytes())
            with self.assertRaises(AssertionError):
                d.score('pin','seal','wrong')
            with self.assertRaises(AssertionError):
                d.score('pin','other',token)
            self.assertFalse(d.RESULT.exists())
            d.score('pin','seal',token)
            self.assertTrue(json.loads((d.RESULT/'report.json').read_bytes())['gate']['earns_on_policy_test'])
            with self.assertRaises(FileExistsError):
                d.score('pin','seal',token)
            self.assertEqual(stages,['train','cal','test'])
            (d.FIT/'student.npz').write_bytes(b'drift')
            with self.assertRaises(AssertionError):
                d.frozen('pin','seal',token)

    def test_no_positive_calibration(self):
        d.FIT.mkdir()
        token = d.write(d.FIT/'freeze.json',dict(pin='pin',seal='seal',threshold=None))
        with patch.object(e,'index'), patch.object(d,'panel',side_effect=AssertionError):
            with self.assertRaises(RuntimeError):
                d.score('pin','seal',token)
        self.assertFalse(d.RESULT.exists())
