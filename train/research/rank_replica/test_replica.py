"""R02 synthetic checks; never load native code, results or trial keys."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import panel as s
from trial import adapter, uniform
from analysis import analyze, validate, check_choices


def row(f, side, score, late=False):
    n = 1740 if late else 2
    return dict(seed=f['seed'], level=f['level'], opponent=f['opponent'], side=side, delay=0,
                kits=[f['mine'], f['theirs']][::1-2*side], player_flags=[2*score, 2*(1-score)][::1-2*side],
                score=score, flags=1, ticks=4*n, decisions=n, rival_forwards=2*n, prefix_ok=True,
                eligible=0, overrides=0, triggers=0, rollouts=0, steps=0, terminals=0, forward_rows=2*n,
                history='same', choices=[], overflow=0, shadow_overflow=0, requested=[0]*3,
                activated=[0]*3, kills=0, deaths=0)


class Tests(unittest.TestCase):
    def test_design(self):
        fs = list(s.fixtures())
        self.assertEqual(fs, list(s.fixtures()))
        self.assertEqual([f['seed'] for f in fs], list(range(s.BASE, s.BASE+496)))
        self.assertEqual(sorted(t['level'] for t in fs[::4]), list(range(124)))
        self.assertEqual(Counter(f['opponent'] for f in fs[1::2]),
                         {'close-brawl':83, 'magnet-pull':82, 'missile-curve':83})
        for i, f in enumerate(fs):
            self.assertEqual((f['level'], f['draw'], f['track']), (fs[i//4*4]['level'], i//2%2, s.TRACKS[i%2]))
            self.assertTrue(set(f['mine']+f['theirs']) <= set(s.CONCRETE))
            if i%2:
                self.assertIn(f['theirs'], s.KITS[f['opponent']])
            else:
                self.assertEqual(f['opponent'], 'generalist')
                self.assertNotEqual(sorted(f['mine']), sorted(f['theirs']))
        for key in ('mine','theirs'):
            counts = Counter(tuple(sorted(f[key])) for f in fs[::2])
            self.assertEqual(len(counts), 21)
            self.assertEqual(set(counts.values()), {11,12})
        self.assertEqual(sum(len(set(f['mine'])) < 3 for f in fs[1::2]), 20)

    def test_sham(self):
        class Fake:
            def __init__(self, handle, arm):
                self.arm = arm
                self.calls = 0
                self.scores = [1.,0.,0.,0.]
            def choose(self, side, raw, key):
                self.calls += 1
                menu = [raw, [1,0,0], [2,0,0], [3,0,0]]
                k = self.scores.index(max(self.scores))
                return menu[k], k, self.scores, menu
        keys = [(s.BASE << 32) | (n << 8) for n in range(8)]
        self.assertEqual(list(map(uniform, keys)), [2,1,1,3,3,1,2,0])
        for scores in ([1,0,0,0], [1,1,1,1], [0,1,2,3]):
            for arm in ('D','U'):
                audit = {}
                gate = adapter(Fake, audit)(None, arm)
                gate.scores = scores
                self.assertEqual(gate.arm, 'D')
                for n,key in enumerate(keys):
                    pick, i, utility, menu = gate.choose(0, [0,0,0], key)
                    self.assertEqual(i, uniform(key) if arm == 'U' else scores.index(max(scores)))
                    self.assertEqual((pick, i), (menu[i], utility.index(max(utility))))
                    self.assertEqual(audit[n], (key, menu, scores, i))
                self.assertEqual(gate.calls, len(keys))

    def test_conjunction_and_stalls(self):
        triples = [[row(f, side, x, side == 1) for x in (0, i%2, 1-i%2)]
                   for i,f in enumerate(s.fixtures()) for side in (0,1)]
        report = analyze(triples)
        self.assertEqual(report['screen'], 'not established')  # D > R, D = U
        for track, diff in [('all',0), ('generalist',1), ('stress',-1)]:
            e = report[track]['effects']
            self.assertEqual(e['D-U']['score']['ci95'], [diff, diff])
            self.assertEqual(e['D-U']['cutoff_draw']['delta'], diff/2)
            self.assertEqual(e['D-R']['score']['delta'], diff+e['U-R']['score']['delta'])
        for r,u,d in triples:
            r['score'], u['score'], d['score'] = 1,0,1
        self.assertEqual(analyze(triples)['screen'], 'not established')  # D = R, D > U
        for r,u,d in triples:
            r['score'] = 0
            d['ticks'] = 6960
        report = analyze(triples)
        self.assertEqual((report['screen'],report['stall_guard']), ('replicated','caution'))
        for r,u,d in triples:
            r['ticks'] = u['ticks'] = 6960
        report = analyze(triples)
        self.assertEqual((report['screen'],report['stall_guard']), ('not established','clear'))

    @patch.object(s, 'provenance', return_value={})
    def test_integrity(self, _):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/'rank.so').write_bytes(b'test')
            with patch.object(s, 'BINDING', s.digest(path/'rank.so')):
                data = s.lock()
                rows = [dict(row(f, side, 1), id=str(6*i+3*side+a)) for i,f in enumerate(data['fixtures'])
                        for side in (0,1) for a in range(3)]
                key = {r['id']: 'UDR'[i%3] for i,r in enumerate(rows)}
                def write():
                    (path/'key.json').write_text(json.dumps(key))
                    (path/'freeze.json').write_text(json.dumps(dict(**data, order=list(key), key=s.digest(path/'key.json'))))
                    (path/'games.jsonl').write_text('\n'.join(map(json.dumps, rows)))
                    (path/'done.json').write_text(json.dumps(dict(cpu_seconds=2,records=s.digest(path/'games.jsonl'),
                                                                  freeze=s.digest(path/'freeze.json'))))
                rows[0].update(eligible=1, triggers=1, overrides=1, choices=[[0,2]], rollouts=4, steps=4, forward_rows=12)
                write()
                pin = s.pin(data)
                self.assertEqual(validate(path, pin)[0][0]['id'], '2')
                with self.assertRaises(AssertionError): validate(path, 'wrong')
                for change in (dict(choices=[[0,1]]), dict(delay=9), dict(choices=[]), dict(prefix_ok=False)):
                    old = rows[0].copy()
                    rows[0].update(change)
                    write()
                    with self.assertRaises(AssertionError): validate(path, pin)
                    rows[0] = old
                rows[1]['history'] = 'changed without override'
                write()
                with self.assertRaises(AssertionError): validate(path, pin)
                rows[1]['history'] = 'same'
                rows.pop()
                write()
                with self.assertRaises(AssertionError): validate(path, pin)


if __name__ == '__main__':
    unittest.main()
