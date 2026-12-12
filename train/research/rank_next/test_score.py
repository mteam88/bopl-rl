"""Synthetic only; no access to experiment games or arm key."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import schedule as s
from score import analyze, validate, check_game


def row(f, side, score, late=False):
    ticks = 6960 if late else 7
    n = (ticks + 3)//4
    return dict(seed=f['seed'], level=f['level'], opponent=f['opponent'], side=side, delay=0,
                kits=[f['mine'], f['theirs']][::1-2*side], player_flags=[2*score, 2*(1-score)][::1-2*side],
                score=score, flags=1, ticks=ticks, decisions=n, rival_forwards=2*n, prefix_ok=True,
                eligible=0, overrides=0, triggers=0, rollouts=0, steps=0, terminals=0, forward_rows=2*n,
                history='same', overflow=0, shadow_overflow=0, requested=[0]*3, activated=[0]*3, kills=0, deaths=0)


class Tests(unittest.TestCase):
    def test_tracks(self):
        f = list(s.fixtures())
        self.assertEqual(len(set(t['seed'] for t in f)), 248)
        self.assertEqual(sorted(t['level'] for t in f[::2]), list(range(124)))
        for mirror, stress in zip(f[::2], f[1::2]):
            self.assertEqual(mirror['level'], stress['level'])
            self.assertEqual(sorted(mirror['mine']), sorted(mirror['theirs']))
            self.assertIn(stress['theirs'], s.KITS[stress['opponent']])
        triples = [[row(t, i, outcome, i == 1) for outcome in (0, k%2, 1-k%2)]
                   for k, t in enumerate(f) for i in (0, 1)]
        result = analyze(triples)
        for key, diff in [('all', 0), ('generalist', 1), ('stress', -1)]:
            effect = result[key]['effects']['D-N']
            self.assertEqual(effect['score']['ci95'], [diff, diff])
            self.assertEqual(effect['cutoff_draw']['delta'], diff/2)
        self.assertEqual(result['screen'], 'large benefit excluded')
        for triple in triples:
            triple[1]['score'], triple[2]['score'] = 0, 1
        self.assertEqual(analyze(triples)['screen'], 'replicate')

    def test_terminations(self):
        f = next(s.fixtures())
        r = row(f, 1, 1)
        for update in [dict(score=0), dict(delay=9), dict(prefix_ok=False), dict(flags=9), dict(flags=3),
                       dict(ticks=0), dict(rollouts=4), dict(forward_rows=0), dict(kits=[]), dict(shadow_overflow=-1)]:
            with self.assertRaises(AssertionError):
                check_game(dict(r, **update), f, 1)
        self.assertEqual(check_game(dict(r, flags=3, score=.5), f, 1), .5)
        self.assertEqual(check_game(dict(r, player_flags=[2,2], score=.5), f, 1), .5)

    @patch.object(s, 'provenance', return_value={})
    def test_integrity(self, _):
        with TemporaryDirectory() as d:
            p = Path(d)
            (p/'rank.so').write_bytes(b'test')
            fixtures = list(s.fixtures())
            rows = [dict(row(f, i, 1), id=str(6*j+3*i+a)) for j,f in enumerate(fixtures)
                    for i in (0,1) for a in range(3)]
            key = {r['id']: 'DNR'[k%3] for k,r in enumerate(rows)}
            def write():
                (p/'key.json').write_text(json.dumps(key))
                (p/'freeze.json').write_text(json.dumps(dict(fixtures=fixtures, inputs={}, order=list(key),
                    binding=s.digest(p/'rank.so'), key=s.digest(p/'key.json'))))
                (p/'games.jsonl').write_text('\n'.join(map(json.dumps, rows)))
                (p/'done.json').write_text(json.dumps(dict(cpu_seconds=2, records=s.digest(p/'games.jsonl'),
                                                            freeze=s.digest(p/'freeze.json'))))
            write()
            self.assertEqual(validate(p)[0][0]['id'], '2')
            (p/'key.json').write_text('{}')
            with self.assertRaises(AssertionError): validate(p)
            rows[1]['history'] = 'diverged despite no intervention'
            write()
            with self.assertRaises(AssertionError): validate(p)
            rows.pop()
            write()
            with self.assertRaises(AssertionError): validate(p)
