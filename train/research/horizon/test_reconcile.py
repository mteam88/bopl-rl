import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import reconcile as r


class MetricClocks(unittest.TestCase):
    @staticmethod
    def check(rows, starts=(20000,)):
        lines = [json.dumps(dict(update=local, learner_steps=n*r.BATCH, step=n*32768,
                                 native_agent_steps=n*57344)).encode()+b'\n' for n, local in rows]
        resumes = [dict(at_learner_steps=n*r.BATCH) for n in starts]
        return r.metric_clocks(lines, 20000*r.BATCH, resumes)

    def test_boundary_and_first_resumed_update(self):
        prefix = [(1, 1), (19900, 19900), (20000, 20000)]
        metric, last = self.check(prefix)  # config committed before any new metrics
        self.assertEqual((metric['update'], last), (20000, 20000*r.BATCH))
        metric, last = self.check(prefix + [(20001, 1), (20100, 100), (40000, 20000)])
        self.assertEqual((metric['update'], last), (20000, r.p.STEPS))

    def test_multiple_restarts_including_no_progress(self):
        rows = [(1, 1), (10000, 10000), (10001, 1), (20000, 10000), (20001, 1), (20100, 100)]
        metric, last = self.check(rows, (0, 10000, 20000, 20000))
        self.assertEqual((metric['update'], last), (10000, 20100*r.BATCH))

    def test_reject_unrecorded_or_misaligned_resets_and_stale_tails(self):
        for suffix in [[(20001, 20001)], [(20100, 100)], [(20100, 1)], [(20001, 1), (20100, 1)],
                       [(20001, 1), (20100, 101)], [(20000, 20000)], [(19900, 19900)], [(20001, True)]]:
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                self.check([(20000, 20000)] + suffix)
        with self.assertRaises(ValueError):
            self.check([(20000, 20000), (20001, 1)], ())


class Check(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        run = self.run_dir = Path(tmp.name)
        self.folder = folder = run/'pool'
        folder.mkdir()
        (run/'checkpoints').mkdir()
        self.raw = run/'checkpoints/policy-000000000.bin'
        self.snap = folder/'0000000000057344.bin'
        self.state = dict(checkpoint=str(self.raw), counts=dict(game_steps=0), global_step=57344,
                          pool=dict(pool_dir=str(folder), pool=[dict(path=str(self.raw))], num_banks=4,
                                    banks=[dict(cur_opp_path=str(self.snap), pending_opp_path=None) for _ in range(4)],
                                    last_snapshot_step=57344))

        for key, size in [('momentum',16), ('ema',8)]:
            path = folder/f'{key}-000000000.bin'
            self.state[key] = str(path)
            path.write_bytes(bytes(size))
        self.snap.write_bytes(bytes(4))
        for ema in [True, False]:
            f = self.raw.with_name('policy-000000000-ema.bin') if ema else self.raw
            f.write_bytes(bytes(4))
            info = dict(config={'weights':'ema'} if ema else {}, step=0, learner_steps=0,
                        weights_sha256=r.sha(f), step_unit='physical_player_decisions')
            f.with_suffix('.bin.json').write_text(json.dumps(info))

    def test_generations(self):
        with patch.object(r,'SIZE',4), patch.object(r,'recipe'):
            check = lambda: r.policies(self.run_dir, self.state, 12631, 'legacy', [])
            self.assertEqual(check(), r.sha(self.raw))
            f = self.raw.with_name('policy-000032768.bin')
            f.touch()
            self.assertRaisesRegex(ValueError, 'orphan', check)
            f.unlink()
            self.raw.write_bytes(b'aaaa')
            self.assertRaisesRegex(ValueError, 'wrong weights', check)

    def test_stale_roster(self):
        entry = dict(name='foo', games=5, wins=1, draws=2, elo=120)
        roster = dict(share=.5, entries=[entry])
        metric = dict(scripted_share=.5, scripted={'foo':entry.copy()})
        r.roster_check(roster, ['foo'], metric)
        entry['games'] = 4
        self.assertRaisesRegex(ValueError, 'stale roster', r.roster_check, roster, ['foo'], metric)

    @patch.object(r, 'SIZE', 4)
    def test_bank_and_state(self):
        check = lambda: r.pool_check(self.run_dir, self.state)
        self.assertEqual(check(), [])
        (self.folder/'0000000000114688.bin').touch()
        self.assertEqual(check(), [114688])
        self.state['pool']['banks'][2]['pending_opp_path'] = str(self.folder/'0000000000114688.bin')
        self.assertRaisesRegex(ValueError, 'bad snapshot', check)
        self.state['pool']['banks'][2]['pending_opp_path'] = None
        Path(self.state['ema']).write_bytes(b'')
        self.assertRaisesRegex(ValueError,'bad file',check)

    def test_clocks(self):
        r.clocks(1, 24576, 32768, 57344)
        self.assertRaises(ValueError, r.clocks, 1, 24576, 32768, 32768)
        self.assertRaises(ValueError, r.clocks, 1, 32768, 24576, 57344)


if __name__ == '__main__':
    unittest.main()
