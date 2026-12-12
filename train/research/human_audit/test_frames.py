"""Synthetic active-frame joins: a delayed terminal interval must not disappear."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'Tools'))
from play_vs_agent_frames import archive_frames, frame_path


class Frames(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.out = Path(d.name)
        self.results = self.out / '.session-test.jsonl'
        self.game = dict(round=0, seed=73, level=9, agent_index=1, episode_ticks=6, decisions=2)
        self.start = dict(kind='start', session='test', round=0, seed=73, level=9,
                          agent_index=1, batch=False, capture=False, focused=True)
        self.end = dict(self.start, kind='frames', errors='None', trace=[[33,10,1,1],[34,5,0,0],[35,500,5,1]],
                        ledger=dict(Valid=True, Errors=0, Frequency=1000, FirstFrame=33, ClosingFrame=36,
                                    TerminalFrame=35, Round=0, Frames=3, Ticks=6, Decisions=2, ZeroTickFrames=1,
                                    MultiTickFrames=1, MultiDecisionFrames=0, MaxTicksPerFrame=5,
                                    MaxDecisionsPerFrame=1, Over60Hz=1, Over30Hz=1, TerminalMs=500.,
                                    P50Ms=10., P95Ms=500., P99Ms=500., MaxMs=500.))

    def check(self, events, valid=False, game=None, tail=b''):
        data = b''.join((json.dumps(e)+'\n').encode() for e in events)+tail
        frame_path(self.results).write_bytes(data)
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stderr(io.StringIO()):
            rows = [dict(self.game)] if game is None else game
            archive_frames(self.results, Path(td), 'test', rows)
            self.assertEqual((Path(td)/'test-frames.jsonl').read_bytes(), data)
            for row in rows:
                status = row['active_frames']
                self.assertIs(status['verified'], valid)
                self.assertEqual(status['sha256'], hashlib.sha256(data).hexdigest())
                self.assertEqual(status['error'] is None, valid)

    def test_slow_terminal_and_orphan(self):
        self.check([self.start, self.end, dict(self.start, round=1)], True)
        self.check([self.start, dict(self.start, kind='abort')], game=[])

    def test_join(self):
        other = [dict(e, round=1) for e in (self.start, self.end)]
        other[1]['ledger'] = dict(self.end['ledger'], Round=1, FirstFrame=36, ClosingFrame=39, TerminalFrame=38)
        other[1]['trace'] = [[f+3, *rest] for f, *rest in self.end['trace']]
        both = [self.game, dict(self.game, round=1)]
        self.check([self.start, self.end, *other], True, game=both)
        reused = dict(self.end, round=1, ledger=dict(self.end['ledger'], Round=1))
        self.check([self.start, self.end, other[0], reused], game=both)
        self.check([self.start, *other, self.end], game=both)
        self.check([self.start, self.end, *other])
        self.check([self.start, self.end], game=both)
        self.check([self.start])
        self.check([self.end, self.start])
        self.check([self.start, self.end, self.end])
        self.check([self.start, self.end], game=[dict(self.game)]*2)
        self.check([self.start, self.end], tail=b'{')
        self.check([self.start, self.end], tail=b'bad\n')
        for change in (dict(capture=True),dict(focused=False),dict(batch=True),dict(seed=42),dict(level=5),
                       dict(session='x'),dict(agent_index=0),dict(round=1),dict(kind='abort')):
            self.check([self.start, dict(self.end, **change)])

    def test_recompute(self):
        for change in (dict(Valid=False),dict(Errors=4),dict(P99Ms=10.),dict(ClosingFrame=37),
                       dict(TerminalMs=0.),dict(Over30Hz=0),dict(Frequency=0),dict(Frames=4)):
            self.check([self.start, dict(self.end, ledger=dict(self.end['ledger'], **change))])
        for row in ([35,1,5,1],[36,500,5,1],[35,0,5,1],[35,500,4,1],[35,500,5,2]):
            self.check([self.start, dict(self.end, trace=self.end['trace'][:2]+[row])])


if __name__ == '__main__':
    unittest.main()
