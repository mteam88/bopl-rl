"""Synthetic FM01 adapter and receipt tests. No checkpoint, runtime or study reads."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mix_run import panel as p
from mix_panel.test_panel import fake
from response.run import canonical, digest

f, ev = p.f, p.ev
MODELS = {k:[f'{i:064x}', f'{i+100:064x}'] for i,k in enumerate(f.PATHS, 1)}
PATHS = {k:f.ROOT/'synthetic'/f'{k}.bin' for k in MODELS}
KEY = {v:k for k,v in PATHS.items()}


def parity(a, b, seed):
    return dict(gate=ev.layout.VERSION, a=MODELS[a], b=MODELS[b], seed=seed, device='cuda',
                steps_per_seat=64, rows=2*248*64, max_abs=0.)


def actor(gpu, path, *, device):
    key = KEY[path]
    hidden, aim_ar = (256, 0) if key in f.RIVALS else (512, 1)
    obj = SimpleNamespace(ablate=f.WRITERS[key], actflags=0, hidden=hidden, aim_ar=aim_ar,
                          use_bf16=False, layout_gate=ev.layout.VERSION)
    return dict(path=str(path), actor=obj, ablate=obj.ablate, actflags=0, key=key)


class Adapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if f.fingerprint()['schedule_sha256'] != p.SCHEDULE:
            raise AssertionError('registered FM01 fixture drift')
        # Even path resolution in the raw validator uses fictitious locations.
        for table in (f.PATHS, p.br.f.PATHS, p.br.br.f.PATHS):
            cls.enterClassContext(patch.dict(table, {k:PATHS[k] for k in table if k in PATHS}))
        cls.spec = dict(protocol='FM01', panel=f.fingerprint())
        cls.pin = ev.checksum(cls.spec)
        cls.enterClassContext(patch.object(p, 'SCHEDULE', cls.spec['panel']['schedule_sha256']))

    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.ids = self.enterContext(patch.object(f.h, 'identify', side_effect=lambda path: MODELS[KEY[path]]))
        self.load = self.enterContext(patch.object(ev.layout, 'load', side_effect=actor))
        self.probes = []
        self.parts = {}
        def probe(h, left, right, seed):
            for x in (left, right):
                self.assertIs(self.parts.setdefault(x['key'], x), x)
            case = (left['key'], right['key'], seed)
            self.probes.append(case)
            return parity(*case)
        self.pre = self.enterContext(patch.object(ev.layout, 'preflight', side_effect=probe))
        self.play = self.enterContext(patch.object(ev.gpu, 'evaluate_matchup', side_effect=AssertionError('play')))
        self.enterContext(patch.object(f, 'fingerprint', return_value=self.spec['panel']))

    def run_panel(self, guard=lambda:None):
        return p.dispatch(self.folder, self.spec, self.pin, MODELS, guard)

    def test_all_actor_routes(self):
        for k, pair in MODELS.items():
            self.assertEqual(p.load(k, pair, device='cpu')['key'], k)
        self.assertEqual(self.ids.call_count, 42)
        self.assertEqual(self.load.call_count, 21)
        self.assertTrue(all(c.kwargs['device'] == 'cpu' for c in self.load.call_args_list))
        key = f.actors(f.SEEDS[0])['M']
        for attr, value in [('ablate', 16), ('hidden', 256), ('aim_ar', 0), ('actflags', 1),
                            ('layout_gate', 'other'), ('use_bf16', True)]:
            part = actor(ev.gpu, PATHS[key], device='cpu')
            setattr(part['actor'], attr, value)
            with patch.object(ev.layout, 'load', return_value=part), self.assertRaisesRegex(ValueError, 'routing'):
                p.load(key, MODELS[key], device='cpu')
        self.ids.side_effect = [MODELS[key], MODELS['base']]
        with self.assertRaisesRegex(ValueError, 'routing'):
            p.load(key, MODELS[key], device='cpu')

    def test_roster_and_parity(self):
        pilots = {a+'/'+b:parity(a,b,s) for a,b,s in f.pilots()}
        p.validate(MODELS, pilots)
        for bad in [dict(list(MODELS.items())[1:]), MODELS | {'x':MODELS['base']},
                    MODELS | {'base':MODELS['k2']}, MODELS | {'base':['0'*64, 'bad']}]:
            with self.assertRaises(ValueError):
                p.validate(bad, pilots)
        with self.assertRaisesRegex(ValueError, 'pilot roster'):
            p.validate(MODELS, dict(list(pilots.items())[:-1]))
        for field, value in [('seed', 529000000.), ('rows', 1), ('a', MODELS['k2']),
                             ('b', MODELS['r2']), ('max_abs', 1e-8), ('device', 'cpu')]:
            with self.assertRaises(ValueError):
                p.validate(MODELS, pilots | {'base/k2':pilots['base/k2'] | {field:value}})

    def test_gate_before_games(self):
        for spec, pin in [(self.spec, '0'*64), (dict(self.spec, protocol='BR01'), self.pin)]:
            with self.assertRaisesRegex(ValueError, 'allocation'):
                p.dispatch(self.folder, spec, pin, MODELS, lambda:None)
        self.load.assert_not_called()
        self.pre.side_effect = lambda *args: parity('base', 'r2', 529000000)
        with self.assertRaisesRegex(ValueError, 'invalid receipt'):
            self.run_panel()
        self.play.assert_not_called()
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_guard_stops_before_batch(self):
        def stop():
            if (self.folder/'plan.json').exists():
                raise RuntimeError('paused')
        with self.assertRaisesRegex(RuntimeError, 'paused'):
            self.run_panel(stop)
        self.play.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'nonempty'):
            self.run_panel()

    def test_plan_no_replace(self):
        path = self.folder/'plan.json'
        def conflict():
            if len(self.probes) == 38:
                path.write_bytes(b'old')
        with self.assertRaises(FileExistsError):
            self.run_panel(conflict)
        self.assertEqual(path.read_bytes(), b'old')
        self.play.assert_not_called()

    def test_reject_short_dispatch(self):
        with patch.object(f, 'batches', return_value=()), self.assertRaisesRegex(ValueError, 'missing batch'):
            self.run_panel()
        self.assertEqual([x.name for x in self.folder.iterdir()], ['plan.json'])

    def test_no_replace_during_game(self):
        name = next(f.batches())[0]
        path = self.folder/(name+'.jsonl')
        def conflict(*args, games_out, **kw):
            games_out.write_bytes(b'new')
            path.write_bytes(b'old')
        self.play.side_effect = conflict
        with self.assertRaises(FileExistsError):
            self.run_panel()
        self.assertEqual(path.read_bytes(), b'old')
        self.assertEqual(path.with_suffix('.partial').read_bytes(), b'new')

    def test_complete_synthetic_receipt(self):
        expected = iter(f.batches())
        def evaluate(left, right, *, pa_loaded, pb_loaded, games_out, **kw):
            name, label, a, b, opts = next(expected)
            self.assertEqual((left,right,kw), (str(PATHS[a]),str(PATHS[b]),opts))
            self.assertIs(pa_loaded, self.parts[a])
            self.assertIs(pb_loaded, self.parts[b])
            self.assertEqual(games_out.stem, name)
            rows = list(fake(a,b,kw,label['block']))
            data = b''.join(canonical(row) for row in rows)
            games_out.write_bytes(data)
            return f.dc.p.teacher.receipt(data, rows)
        self.play.side_effect = evaluate
        plan, blocks = self.run_panel()
        self.assertEqual(self.probes, f.pilots())
        self.assertEqual(self.play.call_count, 480)
        self.assertEqual(len(blocks), 480)
        self.assertEqual(len(list(self.folder.iterdir())), 481)
        self.assertEqual((self.folder/'plan.json').read_bytes(), canonical(plan))
        receipt = self.folder/'receipt.json'
        receipt.write_bytes(canonical(dict(allocation=ev.checksum(plan), blocks=blocks)))
        sha = digest(receipt)
        with self.assertRaisesRegex(ValueError, 'receipt digest'):
            p.reconstruct(self.folder, plan, '0'*64)
        partial = self.folder/'unplanned.partial'
        partial.touch()
        with self.assertRaisesRegex(ValueError, 'unfinished panel attempt'):
            p.reconstruct(self.folder, plan, sha)
        partial.unlink()
        bad = deepcopy(plan)
        bad['models']['base'] = MODELS['k2']
        with self.assertRaisesRegex(ValueError, 'duplicate weights'):
            p.reconstruct(self.folder, bad, sha)
        report = p.reconstruct(self.folder, json.loads(canonical(plan)), sha)
        self.assertEqual((report['games'], report['worlds'], report['pin'], report['receipt_sha256']),
                         (119040, 8928, self.pin, sha))
        self.assertTrue(report['decision']['review_mix'])
        self.assertFalse((self.folder/'summary.json').exists())


if __name__ == '__main__':
    unittest.main()
