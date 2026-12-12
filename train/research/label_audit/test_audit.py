"""No real artifacts, model loads, or simulation."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import audit


# Idle, ready slot 2, ready slot 3. Raw requests slots 1+2, targeting 1 by proxy.
MENU = [[1, 6, 0], [1, 0, 0], [2, 5, 0], [3, 8, 0]]


def sample(counts):
    receipts = [dict(level=i//4, decisions=200, eligible=range(n), selected=range(min(n, 128)))
                for i,n in enumerate(counts)]
    levels = [r['level'] for r in receipts for _ in r['selected']]
    n = len(levels)
    data = dict(level=levels, y=np.zeros((n,512)), kit=np.tile([2,4,6], (n,1)),
                menu=np.tile(MENU,(n,1,1)), ready=np.ones((n,3,2)), adv=np.zeros((n,2,4)),
                logp=np.tile([[-1,-1,-1],[-3,-3,-3],[-1,-1,-1],[-.1,-.1,-4]], (n,1,1)))
    model = dict(version=audit.fit.VERSION, w=np.zeros(audit.fit.WIDTH), bias=0.)
    return data, receipts, model


class Tests(unittest.TestCase):
    def test_noise_winner_reverses_and_prior_uses_all_heads(self):
        d,r,m = sample([1]*32)
        d['adv'][:] = [[0,6,-3,0], [0,-6,4,2]]
        m['bias'] = 1.  # first tied nonraw, idle
        out = audit.analyze(d,r,m,validation=True)
        json.dumps(out, allow_nan=False)
        self.assertEqual(out['top_disagreements'], 32)
        self.assertAlmostEqual(out['same_stream_max'], 5/200)
        self.assertAlmostEqual(out['optimism'], 9.5/200)
        t,s = (out[k]['metrics'] for k in 'TS')
        np.testing.assert_allclose(t['vs_raw']['by_scoring_stream'], [-3/200,-6/200])
        self.assertAlmostEqual(t['vs_uniform']['mean'], -5/200)
        self.assertAlmostEqual(s['vs_prior']['mean'], -.5/200)
        self.assertAlmostEqual(s['vs_raw']['mean'], 0.)
        self.assertEqual(t['vs_raw']['sign_flip_tail'], 1.)
        self.assertEqual(out['T']['choices_by_scoring_stream']['switch_id'], [32,0])
        self.assertAlmostEqual(t['on_switch_menu']['mean'], t['vs_uniform']['mean'])

    def test_matched_roots_not_blanket_uniform_and_no_trigger(self):
        d,r,m = sample([2,0,0,0]*8)
        d['adv'][::2] = [0, 2, 2, 2]
        d['adv'][1::2] = [0, -2, -2, -2]
        out = audit.analyze(d,r,m,validation=True)
        self.assertEqual(out['no_trigger_games'], 24)
        t = out['T']['metrics']
        self.assertAlmostEqual(t['vs_raw']['mean'], 2/800)
        self.assertEqual(t['vs_raw']['positive'], 8)
        self.assertEqual(t['vs_raw']['bonferroni6'], 6/256)
        for key in ('vs_uniform','vs_prior','uniform_random_timing'):
            self.assertEqual(t[key]['mean'], 0.)
        self.assertAlmostEqual(t['timing']['mean'], 2/800)
        self.assertEqual(out['S']['choices_by_scoring_stream']['override'], [0,0])
        self.assertEqual(out['S']['metrics']['vs_uniform']['sign_flip_tail'], 1.)

    def test_reservoir_weight_and_frozen_ridge(self):
        d,r,m = sample([180,1,0,0])
        d['adv'][:-1] = [0,0,1,0]
        d['adv'][-1] = [0,0,-1,0]
        m['w'][0] = 1.  # jump selects column 2 on every root
        out = audit.analyze(d,r,m,validation=False)
        self.assertEqual(out['retained'],129)
        self.assertEqual(out['eligible'],181)
        s = out['S']['metrics']
        self.assertAlmostEqual(s['vs_raw']['mean'], 179/800)
        self.assertAlmostEqual(s['vs_uniform']['mean'], 179/800 * 2/3)
        self.assertEqual(s['vs_prior']['mean'], 0.)
        self.assertNotIn('bonferroni6', s['vs_raw'])
        self.assertTrue(all(audit.fit.choose(m,y,k,a)==2 for y,k,a in zip(d['y'],d['kit'],d['menu'])))

    def test_masks_are_not_castability(self):
        d,r,m = sample([4,0,0,0])
        d['kit'][0] = [2,2,4]        # duplicate ready ID isn't a switch
        d['ready'][0,2,1] = 0       # equality is not strict readiness
        d['ready'][1,:2,1] = 0      # raw targets none
        d['menu'][2,:,1] = 6        # only aim varies
        d['menu'][2,:,0] = range(4)
        out = audit.analyze(d,r,m,validation=False)
        self.assertEqual(out['menus'], dict(changed_mask=3, ready_single=3, from_none=1, switch_id=1))
        self.assertEqual(out['flat_by_stream'], [4,4])
        self.assertEqual(out['T']['choices_by_scoring_stream']['override'], [0,0])
        d['ready'][3,2,0] = 0
        with self.assertRaises(ValueError):
            audit.analyze(d,r,m,validation=False)

    def test_refuse_unfinished_or_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(FileNotFoundError, 'done.json'):
            audit.audit(Path(tmp))
        d,r,m = sample([1,0,0,0])
        with self.assertRaises(ValueError):
            audit.analyze(d,r,m,validation=True)
        d['adv'][0,0,0] = 1.
        with self.assertRaises(ValueError):
            audit.analyze(d,r,m,validation=False)


if __name__ == '__main__':
    unittest.main()
