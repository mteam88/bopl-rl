"""R02 score only after validation of the complete, pinned panel."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

import panel as s
from trial import uniform
sys.path.insert(0, str(s.R01))
from score import check_game, stats


def check_choices(row):
    n = -1
    choices = row['choices']
    assert len(choices) == row['triggers']
    for i, k in choices:
        assert type(i) is type(k) is int and n < i < row['decisions'] and 0 <= k < 4
        n = i
    assert sum(k != 0 for _, k in choices) == row['overrides']


def validate(path, pin):
    done = json.loads((path/'done.json').read_bytes())
    assert 0 < done['cpu_seconds'] < s.CAP
    assert done['records'] == s.digest(path/'games.jsonl') and done['freeze'] == s.digest(path/'freeze.json')
    manifest = json.loads((path/'freeze.json').read_bytes())
    data = s.lock()
    assert pin == s.pin(data) and all(manifest[k] == v for k,v in data.items())
    assert s.digest(path/'rank.so') == s.BINDING and manifest['key'] == s.digest(path/'key.json')
    rows = [json.loads(line) for line in (path/'games.jsonl').read_bytes().splitlines()]
    assert len(rows) == len({r['id'] for r in rows}) == s.GAMES
    assert [r['id'] for r in rows] == manifest['order']
    for i, r in enumerate(rows):
        check_game(r, data['fixtures'][i//6], i//3%2)
        check_choices(r)
    key = json.loads((path/'key.json').read_bytes())
    assert len(key) == len(rows)
    ordered = []
    for i in range(0, len(rows), 3):
        group = {key[r['id']]: r for r in rows[i:i+3]}
        assert set(group) == set(s.ARMS) and not group['R']['triggers']
        for arm in ('D','U'):
            row = group[arm]
            assert row['triggers'] == row['eligible']
            if not row['overrides']:
                assert row['history'] == group['R']['history']
                assert row['eligible'] == group['R']['eligible']
        u = group['U']
        for n, k in u['choices']:
            assert k == uniform((u['seed'] << 32) | (n << 8) | (u['side'] << 6))
        ordered.append([group[a] for a in s.ARMS])
    return ordered


def analyze(ordered):
    draws = np.random.Generator(np.random.PCG64(81452999)).integers(s.MAPS, size=(10000, s.MAPS))
    def matrix(fn):
        return np.asarray([[fn(r) for r in trio] for trio in ordered], float).reshape(s.MAPS, s.DRAWS, 2, 2, 3)
    score = matrix(lambda r: r['score'])
    late = matrix(lambda r: r['ticks'] >= 6960)
    metrics = dict(score=score, cutoff_draw=np.where(late, .5, score), late=late,
                   timeout=matrix(lambda r: bool(r['flags'] & 2)))
    def interval(delta):
        by_map = delta.mean(axis=(1,2,3))
        return dict(delta=float(by_map.mean()), ci95=np.quantile(by_map[draws].mean(1), [.025,.975]).tolist())
    out = {}
    for label, idx in [('all', slice(None)), ('generalist', slice(0, 1)), ('stress', slice(1, 2))]:
        arms, effects = {}, {}
        for j, a in enumerate(s.ARMS):
            rows = [t[j] for i,t in enumerate(ordered) if label == 'all' or i//2%2 == idx.start]
            arms[a] = dict(**stats(rows), indices=np.bincount([k for r in rows for _,k in r['choices']],
                                                               minlength=4).tolist())
        for i,j in [(2,0), (2,1), (1,0)]:
            effects[s.ARMS[i]+'-'+s.ARMS[j]] = {k: interval(v[:,:,idx,:,i]-v[:,:,idx,:,j])
                                                 for k,v in metrics.items()}
        out[label] = dict(arms=arms, effects=effects)
    primary = [out['all']['effects'][k] for k in ('D-R','D-U')]
    out['screen'] = 'replicated' if all(e['score']['ci95'][0] > 0 and e['cutoff_draw']['delta'] > 0
                                         for e in primary) else 'not established'
    out['stall_guard'] = 'clear' if all(e['late']['ci95'][1] <= .05 and e['timeout']['delta'] <= .01
                                        for e in primary) else 'caution'
    return out


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('requires assertions')
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('path', type=Path)
    ap.add_argument('--pin', required=True)
    args = ap.parse_args()
    report = analyze(validate(args.path, args.pin))
    print(json.dumps(dict(records=s.digest(args.path/'games.jsonl'), pin=args.pin, **report),
                     indent=2, allow_nan=False))
