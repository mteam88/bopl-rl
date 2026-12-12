"""R02 wraps only the choice rule; every game uses R01 play.play unchanged."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import sys
import tempfile
import time
from unittest.mock import patch

import panel as s


def uniform(key):
    # Dedicated, stateless two-bit draw; no shared order, menu or search RNG.
    return hashlib.blake2s(key.to_bytes(8, 'big'), person=b'R02U-v1').digest()[0] & 3


def adapter(base, audit):
    class Choice(base):
        def __init__(self, handle, arm):
            assert arm in ('D', 'U')
            self.sham = arm == 'U'
            super().__init__(handle, 'D')

        def choose(self, side, raw, key):
            u = uniform(key) if self.sham else None
            pick, index, scores, menu = super().choose(side, raw, key)
            assert len(scores) == 4 and all(map(math.isfinite, scores))
            assert index == scores.index(max(scores)) and menu[index] == pick
            n = (key >> 8) & 0xffffff
            assert n not in audit
            audit[n] = (key, menu, scores, u if self.sham else index)
            if self.sham:
                # R01 requires argmax of the selection utilities. Never pass off
                # these one-hot sham preferences as rollout returns.
                return menu[u], u, [int(j == u) for j in range(4)], menu
            return pick, index, scores, menu
    return Choice


def trio(r01, models, f, side, order, discard=False):
    assert sorted(order) == sorted(s.ARMS)
    rows, traces, audits = {}, {}, {}
    for arm in order:
        audit = audits[arm] = {}
        with patch.object(r01, 'Gate', adapter(r01.Gate, audit)):
            row, trace = r01.play(models, f, side, arm, discard=discard)
        assert len(audit) == row['triggers']
        for n, (key, menu, scores, idx) in audit.items():
            assert key == r01.decision_key(f['seed'], n, side)
            assert trace[n][3] == menu[0 if discard else idx]
        if arm != 'R':
            assert list(audit) == [n for n, t in enumerate(trace) if t[1] <= r01.THRESHOLD or (discard and n < 4)]
        rows[arm] = dict(row, choices=[[n, x[3]] for n, x in audit.items()])
        traces[arm] = trace
    r01.paired(list(traces.values()))
    for n, (a, b) in enumerate(zip(traces['D'], traces['U'])):
        if n in audits['D'] or n in audits['U']:
            assert audits['D'][n][:3] == audits['U'][n][:3]  # key, menu and actual search returns
        if a[3] != b[3]:
            break
    if discard:
        assert traces['D'] == traces['U'] == traces['R'] and audits['U']
    for row in rows.values():
        row['prefix_ok'] = True
        r01.check_game(row, f, side)
    return rows


def run(path, r01, models, data, start):
    key = {}
    for _ in range(2*len(data['fixtures'])):
        arms = list(s.ARMS)
        secrets.SystemRandom().shuffle(arms)
        for arm in arms:
            key[secrets.token_hex(16)] = arm
    order = list(key)
    assert len(key) == s.GAMES and data == s.lock() and s.digest(path/'rank.so') == s.BINDING
    r01.save(path/'key.json', key)
    r01.save(path/'freeze.json', dict(**data, order=order, key=s.digest(path/'key.json')))
    print('Frozen', s.digest(path/'freeze.json'))
    with (path/'games.jsonl').open('x', buffering=1) as out:
        for i, f in enumerate(data['fixtures']):
            for side in (0,1):
                offset = 6*i+3*side
                tokens = order[offset:offset+3]
                rows = trio(r01, models, f, side, [key[t] for t in tokens])
                assert time.process_time()-start < s.CAP
                for token in tokens:
                    print(json.dumps(dict(rows[key[token]], id=token), allow_nan=False), file=out)
            if (i+1)%8 == 0:
                print(i+1, '/', len(data['fixtures']), 'fixtures, CPU s', round(time.process_time()-start, 2))
    assert data == s.lock() and s.digest(path/'rank.so') == s.BINDING
    r01.save(path/'done.json', dict(cpu_seconds=time.process_time()-start, records=s.digest(path/'games.jsonl'),
                                    freeze=s.digest(path/'freeze.json')))


if __name__ == '__main__':
    start = time.process_time()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--pin', required=True)
    args = ap.parse_args()
    data = s.lock()
    assert args.pin == s.pin(data) and s.digest(args.out/'rank.so') == s.BINDING
    assert Path(os.environ['BOPL_RESEARCH_LIBRARY']) == args.out/'rank.so'
    sys.path.insert(0, str(s.R01))
    import play as r01
    with tempfile.TemporaryDirectory(prefix='r02-') as workspace:
        r01.games.configure(workspace)
        models = {name:r01.load(path)[0] for name,path in s.MODELS.items()}
        for name, model in models.items():
            assert r01.writer_ablation(model) == 112 and model.aim_ar and not model.actflags, name
        smoke = dict(seed=s.BASE-51, level=3, mine=[16,28,14], theirs=s.KITS['missile-curve'][0],
                     opponent='missile-curve')
        for seat in (0,1):
            trio(r01, models, smoke, seat, s.ARMS, discard=True)
        print('Smoke: six discard histories and matched D/U menus and returns OK')
        run(args.out, r01, models, data, start)
