"""Offline: nothing launches. Synthetic upstream records, real schedules, all 48 mock batches."""
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import trial as d
from test_panel import encode, fake


class Trial(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(d.p, 'A', root))
        self.enterContext(patch.object(d.p, 'D', root/'defense01'))
        self.enterContext(patch.object(d, 'OUT', d.p.D/'gate'))
        self.enterContext(patch.object(d.t, 'OUT', root/'teacher_screen01'))
        self.enterContext(patch.object(d.rsp, 'OUT', root/'response01'))
        self.enterContext(patch.dict(os.environ, {'BOPL_TEST_EXTRA':'1'}))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(d.signal, 'alarm'))
        self.enterContext(patch.object(d.signal, 'signal'))
        self.enterContext(patch.object(d.rsp, 'guard'))
        self.enterContext(patch.object(d.rsp, 'preflight'))
        self.enterContext(patch.object(d.rsp, 'launch'))
        self.enterContext(patch.object(d, 'identities', return_value={a:{} for a in ['base',*d.p.score.RESPONDERS]}))
        self.spec = dict(responses='pinned')
        self.pin = d.checksum(self.spec)
        self.enterContext(patch.object(d, 'freeze', return_value=(self.spec, {})))
        self.enterContext(patch.object(sys, 'argv', ['trial.py','run','--pin',self.pin]))

    def test_prerequisite(self):
        folder = d.p.A/'horizon01/panel'
        folder.mkdir(parents=True)
        blocks = {}
        for arm in ('legacy','direct','long','directlong'):
            for seed in (12631,12632):
                for opp in ('k2','r2','p1'):
                    for track in ('random','mirror'):
                        name = f'{arm}_{seed}_{opp}_{track}'
                        path = folder/f'{name}.jsonl'
                        path.write_bytes(name.encode())
                        result = dict(games=992, delay_a=0, delay_b=0)
                        blocks[name] = dict(games=992)
                        d.save(folder/f'{name}.json', dict(result=result, key=dict(panel=d.H01), sha256=d.digest(path)))
        d.save(folder/'summary.json', dict(panel=d.H01, blocks=blocks))
        d.t.OUT.mkdir()
        d.save(d.t.OUT/'summary.json', {'games':5952})
        with patch.object(d.t, 'score', return_value={'games':5952}):
            self.assertEqual(d.dependencies()['teacher'],d.digest(d.t.OUT/'summary.json'))
            path.write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError,'H01 receipt'):
                d.main()
        d.rsp.launch.assert_not_called()
        self.assertFalse(d.p.D.exists())

    def emulate(self, delay=0):
        self.enterContext(patch.object(d, 'dependencies', return_value={'teacher':'fake','horizon':'fake'}))
        self.enterContext(patch.object(d.p.gpu,'torch'))
        d.p.gpu.torch.cuda.device_count.return_value = 1
        d.p.gpu.torch.backends.cuda.matmul.allow_tf32 = False
        def load(path, device, use_bf16):
            self.assertFalse(use_bf16)
            return dict(path=path, ablate=112, actflags=0, actor=SimpleNamespace(use_bf16=False, aim_ar=1))
        def evaluate(a,b,pa_loaded,pb_loaded,games_out,**kw):
            self.assertNotIn('BOPL_TEST_EXTRA', os.environ)
            self.assertEqual([a,b], [pa_loaded['path'],pb_loaded['path']])
            self.assertEqual((kw['delay_a'], kw['delay_b']), (0,0))
            rows = fake(Path(a), Path(b), kw, a!=b)
            data = encode(rows)
            games_out.write_bytes(data)
            return dict(d.t.receipt(data, rows), delay_b=delay)
        self.enterContext(patch.object(d.p.gpu,'parse_participant',side_effect=load))
        self.enterContext(patch.object(d.p.gpu,'evaluate_matchup',side_effect=evaluate))

    def test_complete(self):
        self.emulate()
        d.main()
        self.assertEqual([c.args[1:] for c in d.rsp.launch.call_args_list], [(12881,'pinned'),(13137,'pinned')])
        self.assertEqual(d.p.gpu.evaluate_matchup.call_count, 48)
        report = d.read(d.OUT/'summary.json')
        self.assertTrue(report['advance'])
        self.assertEqual(report['games'],11904)
        with self.assertRaises(FileExistsError):
            d.main()
        sys.argv[1] = 'verify'
        d.main()
        (d.p.D/'plan.json').write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError,'plan mismatch'):
            d.main()
        self.assertEqual(d.rsp.launch.call_count,2)

    def test_wrong_delay(self):
        self.emulate(delay=9)
        with self.assertRaisesRegex(ValueError,'delay_b'):
            d.main()
        self.assertEqual(d.p.gpu.evaluate_matchup.call_count,1)
        self.assertFalse((d.OUT/'receipt.json').exists())

    def test_bad_pin(self):
        sys.argv[-1] = 'wrong'
        with self.assertRaisesRegex(ValueError,'wrong trial pin'):
            d.main()
        d.rsp.launch.assert_not_called()
        self.assertFalse(d.p.D.exists())


if __name__ == '__main__':
    unittest.main()
