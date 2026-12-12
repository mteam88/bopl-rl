import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import panel as p


class Tests(unittest.TestCase):
    def test_schedule(self):
        used = set()
        for _, _, track, base in p.cells():
            kw = p.settings(track, base)
            rows = p.schedule(kw)
            self.assertEqual(kw['delay_a'], 0)
            self.assertEqual(kw['delay_b'], 0)
            self.assertEqual(len(rows), 992)
            self.assertEqual(np.bincount([r['map'] for r in rows]).tolist(), [8]*124)
            for x, y in zip(rows[::2], rows[1::2]):
                self.assertEqual((x['side'], y['side']), (0,1))
                self.assertNotIn(x['seed'], used)
                used.add(x['seed'])
                self.assertEqual(x['seed'], y['seed'])
                self.assertEqual(x['kits'], y['kits'])
                self.assertEqual(x['a_kit'] + y['a_kit'], x['kits'])
                if track == 'mirror':
                    self.assertEqual(x['a_kit'], y['a_kit'])

    def test_cache(self):
        kw = dict(p.settings('mirror', 89090000), pairs=2)
        paths = [Path('/a'), Path('/b')]
        def fake(a, b, games_out, **opts):
            rows = [dict(r, seed_base=opts['seed_base'], a=a, b=b, ticks=6960, outcome='a')
                    for r in p.schedule(opts)]
            games_out.write_text(''.join(p.json.dumps(row)+'\n' for row in rows))
            return dict(delay_a=0, delay_b=0)
        with tempfile.TemporaryDirectory() as tmp, patch.object(p.gpu, 'evaluate_matchup', side_effect=fake) as mock, \
                patch.object(p, 'identify', return_value=['hash']):
            stem = Path(tmp)/'block'
            rows = p.play(stem, paths, kw, False, 'v1')
            self.assertEqual(rows, p.play(stem, paths, kw, False, 'v1'))
            self.assertEqual(mock.call_count, 1)
            self.assertEqual(p.outcomes(rows)[0].tolist(), [1,1,.5])
            self.assertRaises(ValueError, p.play, stem, paths, kw, False, 'v2')
            self.assertRaises(ValueError, p.validate, rows[::-1], kw, ['/a','/b'], False)
            rows[1]['kits'][0] += 1
            self.assertRaises(ValueError, p.validate, rows, kw, ['/a','/b'], False)
            receipt = stem.with_suffix('.json')
            original = p.read(receipt)
            p.save(receipt, dict(original, result=dict(delay_a=0, delay_b=9)))
            self.assertRaises(ValueError, p.play, stem, paths, kw, False, 'v1')
            p.save(receipt, original)
            stem.with_suffix('.jsonl').write_text('')
            self.assertRaises(ValueError, p.play, stem, paths, kw, False, 'v1')

    def test_resume(self):
        entry = dict(at_learner_steps=245760000, checkpoint='/run/checkpoints/policy-327680000.bin',
                     steps=p.STEPS, momentum=True, ema=True, opponents=[], joined=[], left=[], bank_groups=['all'])
        cfg = dict(selfplay=dict(bank_groups=['all']), resumed=[entry])
        self.assertEqual(p.resume_history(cfg), [entry])
        for changes in [dict(ema=False), dict(momentum=False), dict(joined=['x']), dict(steps=12),
                        dict(changed={'native': True}), dict(checkpoint='policy-000000000.bin')]:
            with self.assertRaises(ValueError):
                p.resume_history(dict(cfg, resumed=[dict(entry, **changes)]))

    def test_guard(self):
        import guard
        row = {k: 1. for k in ('policy_loss','value_loss','kl','entropy','gradient_norm','mean_reward','learning_rate')}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'legacy' / 'metrics.jsonl'
            path.parent.mkdir()
            path.write_text(p.json.dumps(dict(row, learner_steps=10))+'\n'+p.json.dumps(dict(row, learner_steps=20)))
            offsets = {}
            self.assertEqual(guard.scan(root, offsets), [(path, 10)])
            with path.open('a') as f:
                f.write('\n')
            self.assertEqual(guard.scan(root, offsets), [(path, 20)])
            with path.open('a') as f:
                f.write(p.json.dumps(dict(row, learner_steps=30, entropy=float('nan')))+'\n')
            self.assertRaises(ValueError, guard.scan, root, offsets)

    def test_contrasts(self):
        x = np.zeros((4,2,3,2,4,3))
        x[1,...,0],x[2,...,0],x[3,...,0] = .125,.25,.5
        r = p.analyze(x)
        self.assertEqual(r['direct']['delta'], .1875)
        self.assertEqual(r['long']['delta'], .3125)
        self.assertEqual(r['interaction']['delta'], .125)
        self.assertTrue(r['direct']['replicate'])
        x[1,...,1] = .25
        self.assertFalse(p.analyze(x)['direct']['replicate'])
        x[1,...,0] = -.125
        self.assertFalse(p.analyze(x)['direct']['gates']['no_reversal'])
        x.fill(0)
        x[1,...,0] = x[3,...,0] = [0.,1.,0.,1.]
        self.assertAlmostEqual(p.analyze(x)['direct']['se'], (1/3/4/12)**.5)


if __name__ == '__main__':
    unittest.main()
