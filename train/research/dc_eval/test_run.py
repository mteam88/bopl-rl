"""Offline CPU checks: historical identities, simulated proof, no trial scores or CUDA."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dc_run import study

before = sys.path[:]
from dc_eval import run as r

restored = before == sys.path


def roster():
    return {k: r._model(k, [k, k + '-meta']) for k in r.panel.PATHS}


class TestRun(unittest.TestCase):
    def test_freeze(self):
        self.assertTrue(restored)
        self.assertIs(study, r.study)
        with (
            patch.object(r.independent, 'audit', side_effect=AssertionError),
            patch.object(r.gpu, 'evaluate_matchup', side_effect=AssertionError),
        ):
            spec = json.loads(r.canonical(r.freeze('a' * 64)))
            pin = r.checksum(spec)
            r._pin(spec, pin)
            self.assertEqual(set(spec['champions']), set(r.panel.PATHS) - set(r.score.G))
            self.assertEqual(spec['panel']['games'], 30752)
            self.assertIsNone(r.gpu._LIB)
            self.assertFalse(r.gpu.torch.cuda.is_initialized())
            with self.assertRaisesRegex(ValueError, 'training pin'):
                r.freeze('bad')
            with (
                patch.dict(spec['inputs'], {'other': 'wrong'}),
                self.assertRaisesRegex(ValueError, 'pin drift'),
            ):
                r._pin(spec, r.checksum(spec))

    def test_roster(self):
        models = roster()
        history = {k: v for k, v in models.items() if k not in r.score.G}
        trained = {seed: r._pair(models[k]) for seed, k in zip(r.score.SEEDS, r.score.G, strict=True)}
        verify = Mock(return_value=trained)
        spec = dict(champions=history, trainer='train', defense='summary', defense_pin='approved')
        with (
            TemporaryDirectory() as tmp,
            patch.object(r.trial, 'OUT', Path(tmp)),
            patch.object(r.independent, 'audit') as audit,
            patch.object(r, '_historical', side_effect=lambda: history.copy()),
            patch.object(r, '_endpoint', side_effect=lambda key, *args: models[key]),
        ):
            champions = {k: models[k].copy() for k in ('base', *r.score.R)}
            for key in r.score.R:
                champions[key].update(path=str(r.panel.PATHS[key]), receipt='fake')
            path = Path(tmp) / 'receipt.json'
            r.trial.save(path, dict(models=champions))
            proof = dict(
                advance=True, pin='approved', summary_sha256='summary', receipt_sha256=r.digest(path)
            )
            audit.return_value = proof
            self.assertEqual(r.identities(spec, verify), models)
            verify.assert_called_once_with('train')
            for bad in (dict(advance=False), dict(receipt_sha256='drift'), dict(summary_sha256='drift')):
                with patch.dict(proof, bad), self.assertRaises(ValueError):
                    r.identities(spec, verify)
            for bad in (
                {str(k): v for k, v in trained.items()},
                dict(zip(trained, reversed(list(trained.values())))),
                {},
            ):
                with self.assertRaises(ValueError):
                    r.identities(spec, lambda _: bad)
            with patch.dict(models[r.score.G[0]], sha256='base'):
                with self.assertRaisesRegex(ValueError, 'duplicate'):
                    r.identities(
                        spec,
                        lambda _: {
                            s: r._pair(models[k]) for s, k in zip(r.score.SEEDS, r.score.G, strict=True)
                        },
                    )

    def test_initial_fail_fast(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(r, 'A', Path(tmp)),
            patch.object(r, 'OUT', Path(tmp)),
            patch.object(study, 'guard'),
            patch.object(r.rsp, 'preflight', side_effect=ValueError('low GPU memory')) as gpu,
        ):
            with self.assertRaisesRegex(ValueError, 'low GPU memory'):
                r.ready()
            gpu.assert_called_once_with(allow_self=False)
            (Path(tmp) / 'PAUSE').touch()
            with self.assertRaisesRegex(ValueError, 'paused'):
                r.ready(allow_self=True)
            self.assertEqual(gpu.call_count, 1)

    def test_boundary(self):
        veto = ValueError('low GPU memory')
        busy = ValueError('other GPU compute job or unknown utilization: 321, /bin/foo, 12')
        with (
            redirect_stdout(StringIO()),
            patch.object(r.time, 'sleep') as sleep,
            patch.object(r.time, 'monotonic', return_value=0),
            patch.object(r, 'ready', side_effect=[veto, None, busy, None, None, None]) as check,
        ):
            r._boundary(300)
            self.assertEqual(check.call_args_list, [call(allow_self=True)] * 6)
            self.assertEqual(sleep.call_args_list, [call(2)] * 4)
        for msg in ('paused', 'disk', 'other GPU compute job or unknown utilization: 1, /job, N/A'):
            with (
                patch.object(r, 'ready', side_effect=ValueError(msg)),
                patch.object(r.time, 'sleep') as sleep,
                self.assertRaises(ValueError),
            ):
                r._boundary(float('inf'))
            sleep.assert_not_called()
        for deadline, expiry in ((3600, 120), (5, 5)):
            with (
                redirect_stdout(StringIO()),
                patch.object(r, 'ready', side_effect=veto),
                patch.object(r.time, 'monotonic', side_effect=[0, 0, expiry - 1]),
                patch.object(r.time, 'sleep') as sleep,
                self.assertRaises(TimeoutError),
            ):
                r._boundary(deadline)
            sleep.assert_not_called()

    def test_synthetic_play_and_replay(self):
        models = roster()
        actors = {k: object() for k in models}
        keys = {v: k for k, v in actors.items()}
        spec = dict(protocol='DC01', trainer='fake', panel=dict(games=30752))
        pin = r.checksum(spec)

        def pilot(h, a, b, seed):
            self.assertIs(h, r.horizon)
            return dict(
                gate=r.layout.VERSION,
                a=r._pair(models[keys[a]]),
                b=r._pair(models[keys[b]]),
                seed=seed,
                steps_per_seat=64,
                device='cuda',
                rows=31744,
                max_abs=0.0,
            )

        def dummy(left, right, *, games_out, pa_loaded, pb_loaded, **kw):
            self.assertEqual(str(r.panel.PATHS[keys[pa_loaded]]), left)
            self.assertEqual(str(r.panel.PATHS[keys[pb_loaded]]), right)
            rows = [
                dict(
                    row,
                    a=str(Path(left).resolve()),
                    b=str(Path(right).resolve()),
                    seed_base=kw['seed_base'],
                    ticks=1030,
                    outcome='draw',
                    draw_kind='both-dead',
                )
                for row in r.fixture.schedule(kw)[0]
            ]
            data = b''.join(map(r.canonical, rows))
            games_out.write_bytes(data)
            return r.teacher.receipt(data, rows)

        with (
            TemporaryDirectory() as tmp,
            patch.object(r, 'OUT', Path(tmp)),
            patch.object(r, '_load', side_effect=lambda key, model: actors[key]),
            patch.object(r.layout, 'preflight', side_effect=pilot),
            patch.object(r.gpu, 'evaluate_matchup', side_effect=dummy),
            redirect_stdout(StringIO()),
        ):
            guard = Mock()
            plan, blocks = r._play(spec, pin, models, guard)
            self.assertEqual((len(blocks), guard.call_count), (124, 132))
            receipt = dict(allocation=r.checksum(plan), blocks=blocks)
            r.trial.save(r.OUT / 'receipt.json', receipt)
            report = r._reconstruct(plan)
            with (
                patch.object(r, 'freeze', return_value=spec),
                patch.object(r, 'identities', return_value=models) as identities,
            ):
                with self.assertRaisesRegex(ValueError, 'not closed'):
                    r.verify(spec, pin, None)
                identities.assert_not_called()
                r.trial.save(r.OUT / 'summary.json', report)
                self.assertEqual(r.verify(spec, pin, None), report)
                (r.OUT / 'receipt.json').write_bytes(r.canonical(dict(receipt, allocation='bad')))
                with self.assertRaisesRegex(ValueError, 'receipt'):
                    r.verify(spec, pin, None)
            for bad in (dict(gate='legacy'), dict(max_abs=1e-9), dict(rows=1), dict(a=['bad'])):
                with (
                    patch.dict(plan['parity']['base'], bad),
                    self.assertRaisesRegex(ValueError, 'layout gate'),
                ):
                    r._reconstruct(plan)
            plan['parity'].popitem()
            with self.assertRaisesRegex(ValueError, 'incomplete pilots'):
                r._reconstruct(plan)


if __name__ == '__main__':
    unittest.main()
