"""Synthetic only: never connect to the real panel."""
from hashlib import sha256
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import audit as a


def fixture():
    # Every cell shuffles which map the pair index belongs to.
    maps = np.stack([np.roll(np.tile(np.arange(124), 4), i) for i in range(12)])
    excluded = np.arange(124) < 13
    return {name: np.zeros((12, 496, 3)) for name in a.ARMS}, maps, excluded


class Tests(unittest.TestCase):
    def test_closed_before_any_result(self):
        with tempfile.TemporaryDirectory(dir=a.HERE) as tmp, patch.object(a, 'digest') as read:
            root = Path(tmp)
            panel = root/'panel'
            panel.mkdir()
            (panel/'preflight.json').touch()
            (panel/'summary.json').touch()
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                a.audit(root)
            for arm in a.ARMS:
                for cell in a.CELLS:
                    for ext in ('.json', '.jsonl'):
                        (panel/(a.stem(arm, cell)+ext)).touch()
            (root/'PAUSE').touch()
            with self.assertRaisesRegex(ValueError, 'not closed'):
                a.audit(root)
            read.assert_not_called()
            (root/'PAUSE').unlink()
            a.closed(root)
            read.assert_called_once_with(panel/'summary.json')

    def test_outcomes(self):
        row = dict(outcome='b', draw_kind=None, ticks=6959, deaths=[dict(self=1, environment=0), {}],
                   behavior=dict(chords_a=0, latched_a=0, hold_gt0_a=0))
        self.assertEqual(a.measure(row, True), (0, False, 0, 6959, False, True))
        self.assertEqual(a.measure(dict(row, ticks=6960), True), (0, True, .5, 6960, False, True))
        with self.assertRaisesRegex(ValueError, 'outcome'):
            a.measure(dict(row, draw_kind='timeout'), True)
        row['behavior']['chords_a'] = 1
        with self.assertRaisesRegex(ValueError, 'control leak'):
            a.measure(row, True)

    def test_mirror_block(self):
        schedule = [dict(pair=i, side=j, map=i%124, kits=[1, 2, 3]*2, a_kit=[1, 2, 3], seed=1500+i)
                    for i in range(496) for j in (0, 1)]
        pin = sha256(json.dumps(schedule, sort_keys=True).encode()).hexdigest()
        rows = [dict(task, a='a', b='b', seed_base=1500, ticks=10800 if task['side'] else 100,
                     draw_kind='timeout' if task['side'] else None, outcome='draw' if task['side'] else 'a',
                     deaths=[dict(self=0, environment=0)], behavior=dict(chords_a=0, latched_a=0, hold_gt0_a=0))
                for task in schedule]
        kits = [[1, 2, 3]]*496
        kw = dict(pairs=496, seed_base=1500, n_slots=992, n_threads=10, max_ticks=10800,
                  maps=list(range(124)), swap_kits=True, use_bf16=False, delay_a=0, delay_b=0,
                  temp_a=[1.]*3, temp_b=[1.]*3, a_kits=kits, b_kits=kits)
        with tempfile.TemporaryDirectory(dir=a.HERE) as tmp:
            path = Path(tmp)
            raw = path/'test.jsonl'
            raw.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            receipt = dict(key=dict(settings=kw, specs=['a', 'b'], ids=['x', 'y'], panel=a.FINGERPRINT),
                           sha256=a.digest(raw), result=dict(games=992, pairs=496, wins=496, draws=496, losses=0,
                           delay_a=0, delay_b=0, score=.75, sd_rate=.5, score_sd_draw=.75))
            (path/'test.json').write_text(json.dumps(receipt))
            args = path, 'test', (('a', 'x'), ('b', 'y')), 1500, 'mirror', pin, True
            games, maps, stats = a.block(*args)
            self.assertEqual(stats['timeouts'], 496)
            self.assertTrue(np.all(games[:, :, 0].mean(axis=1) == .75))
            self.assertEqual(len(maps), 496)
            receipt['result']['delay_a'] = 9
            (path/'test.json').write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, 'delay_a'):
                a.block(*args)
            raw.write_text('')
            with self.assertRaisesRegex(ValueError, 'digest'):
                a.block(*args)
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaisesRegex(ValueError, 'schedule digest'):
            a.check_tasks(rows, 1500, 'mirror', pin)

    def test_interaction_and_seed_reversal(self):
        x, maps, mask = fixture()
        x['legacy'][..., 0] = .25
        x['direct'][:6, :, 0] = 0
        x['direct'][6:, :, 0] = .75
        x['long'][..., 0] = .5
        x['directlong'][..., 0] = 1
        main, diag = a.analyze(x, maps, mask)
        self.assertEqual(main['interaction']['delta'], .375)
        self.assertEqual(main['direct']['seed_delta'], [.125, .5])
        self.assertEqual(main['direct']['simple'], [.125, .5])
        self.assertTrue(main['direct']['replicate'])
        self.assertEqual(diag['direct']['simple_by_seed'], [[-.25, .5], [.5, .5]])
        self.assertEqual(diag['direct']['reversal_within_seed'], [True, False])
        self.assertEqual(diag['direct']['seed_reversal_by_stratum'], [True, False])
        self.assertFalse(diag['direct']['seed_reversal'])
        x['directlong'][:6, :, 0] = .5
        main, diag = a.analyze(x, maps, mask)
        self.assertTrue(diag['direct']['seed_reversal'])
        self.assertFalse(main['direct']['gates']['seeds'])
        self.assertFalse(main['direct']['replicate'])

    def test_paired_map_uncertainty(self):
        x, maps, mask = fixture()
        for arm in ('direct', 'directlong'):
            x[arm][..., 0] = maps < 62
        main, diag = a.analyze(x, maps, mask)
        self.assertAlmostEqual(main['direct']['se'], .5/math.sqrt(495*12))
        self.assertAlmostEqual(diag['direct']['map_se'], .5/math.sqrt(123))
        self.assertEqual(diag['direct']['excluded_delta'], 1.)
        self.assertEqual(diag['direct']['zero_maps'], 62)
        self.assertEqual(main['long']['se'], 0)
        self.assertEqual(main['interaction']['se'], 0)
        self.assertEqual(a.check(json.loads(json.dumps(main)), main, 'summary'), None)
        with self.assertRaisesRegex(ValueError, 'replicate'):
            a.check(dict(main['direct'], replicate=False), main['direct'], 'summary')

    def test_all_blocks_and_summary(self):
        # Opponent and block validation tested separately. All games draw before the cutoff.
        with tempfile.TemporaryDirectory(dir=a.HERE) as tmp:
            root = Path(tmp)
            out = root/'panel'
            out.mkdir()
            (out/'preflight.json').touch()
            def stats(n):
                return dict(games=n, wins=0, draws=n, losses=0, timeouts=0, score=.5, sd=0., sd_draw=.5,
                            median_ticks=50., self_or_environment_losses=0)
            blocks = {}
            players = dict.fromkeys(a.ANCHORS)
            for arm in a.ARMS:
                for cell in a.CELLS:
                    players[cell[0], arm] = None
                    name = a.stem(arm, cell)
                    for ext in ('.json', '.jsonl'):
                        (out/(name+ext)).touch()
                    blocks[name] = stats(992)
            arms = {k: dict(overall=stats(11904), excluded_maps=stats(1248)) for k in a.ARMS}
            null = dict(delta=0., se=0., simultaneous_ci=[0., 0.], seed_delta=[0., 0.],
                        opponent_delta=[0.]*3, track_delta=[0., 0.], sd_delta=0., sd_draw_delta=0.)
            factor = dict(null, replicate=False, simple=[0., 0.], gates=dict(effect=False, interval=False,
                          seeds=False, tracks=True, sd=True, adjusted=True, no_reversal=True))
            summary = dict(panel=a.FINGERPRINT, seeds=[12631, 12632], opponents=['k2', 'r2', 'p1'],
                           tracks=['random', 'mirror'], pairs_per_block=496, resumes={}, arms=arms, blocks=blocks,
                           contrasts=dict(direct=factor, long=factor, interaction=null))
            (out/'summary.json').write_text(json.dumps(summary))
            games = np.broadcast_to([.5, 0, .5, 50, 0, 0], (496, 2, 6))
            with patch.object(a, 'participants', return_value=(players, {})), \
                    patch.object(a, 'block', return_value=(games, list(range(124))*4, stats(992))) as played:
                result = a.audit(root)
                self.assertEqual(played.call_count, 48)
                self.assertEqual(result['games_checked'], 47616)
                blocks['legacy_12631_k2_random']['wins'] = 1
                (out/'summary.json').write_text(json.dumps(summary))
                with self.assertRaisesRegex(ValueError, 'summary.blocks.legacy_12631_k2_random.wins'):
                    a.audit(root)

    def test_boundaries(self):
        ok = dict(delta=.02, simultaneous_ci=[.001, .039], seed_delta=[.02, .02],
                  track_delta=[-.03, .07], sd_delta=.05, sd_draw_delta=0, simple=[0, .04])
        self.assertTrue(all(a.gates(ok).values()))
        for gate, change in [('effect', dict(delta=.019)), ('interval', dict(simultaneous_ci=[0, .04])),
                             ('seeds', dict(seed_delta=[0, .04])), ('tracks', dict(track_delta=[-.031, .071])),
                             ('sd', dict(sd_delta=.051)), ('adjusted', dict(sd_draw_delta=-.001)),
                             ('no_reversal', dict(simple=[-.01, .05]))]:
            self.assertEqual([k for k, v in a.gates(dict(ok, **change)).items() if not v], [gate])


if __name__ == '__main__':
    unittest.main()
