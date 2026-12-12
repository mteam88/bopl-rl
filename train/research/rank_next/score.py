"""R01 validation before unmasking, then matched, map-clustered analysis."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

import schedule as s


def check_game(row, f, side):
    assert row['kits'] == ([f['mine'], f['theirs']] if not side else [f['theirs'], f['mine']])
    assert row['side'] == side and row['seed'] == f['seed'] and row['level'] == f['level']
    assert row['opponent'] == f['opponent'] and row['delay'] == 0
    assert 0 < row['ticks'] <= 10800 and row['flags'] & 1 and not row['flags'] & 8
    n = (row['ticks']+3)//4
    assert row['decisions'] == n and row['rival_forwards'] == 2*n
    assert 0 <= row['overrides'] <= row['triggers'] <= row['eligible'] <= n
    assert row['rollouts'] == 4*row['triggers'] and 0 <= row['terminals'] <= row['rollouts']
    assert row['rollouts'] <= row['steps'] <= 6*row['rollouts']
    assert row['forward_rows'] == 2*(n + row['steps'] - row['terminals'])
    assert min(row['overflow'], row['shadow_overflow']) >= 0
    assert len(row['player_flags']) == 2 and row['prefix_ok']
    win = [bool(v & 2) for v in row['player_flags']]
    score = .5 if row['flags'] & 2 or win[0] == win[1] else float(win[side])
    assert row['score'] == score
    return score


def validate(path):
    manifest = json.loads((path/'freeze.json').read_bytes())
    fixtures = list(s.fixtures())
    assert manifest['fixtures'] == fixtures and manifest['inputs'] == s.provenance()
    assert manifest['binding'] == s.digest(path/'rank.so')
    assert manifest['key'] == s.digest(path/'key.json')
    rows = [json.loads(line) for line in (path/'games.jsonl').read_bytes().splitlines()]
    assert len(rows) == 1488 and len({r['id'] for r in rows}) == 1488
    done = json.loads((path/'done.json').read_bytes())
    assert done['records'] == s.digest(path/'games.jsonl') and done['freeze'] == s.digest(path/'freeze.json')
    assert 0 < done['cpu_seconds'] < 10800
    for i, f in enumerate(fixtures):
        for j in range(6):
            row = rows[6*i+j]
            assert row['id'] == manifest['order'][6*i+j]
            check_game(row, f, j//3)
    # No analysis of a partial set. Check treatment allocation only now.
    key = json.loads((path/'key.json').read_bytes())
    assert len(key) == len(rows)
    ordered = []
    for i in range(0, len(rows), 3):
        group = {key[r['id']]: r for r in rows[i:i+3]}
        assert set(group) == set('RND')
        assert group['R']['triggers'] == 0
        assert all(group[a]['triggers'] == group[a]['eligible'] for a in 'ND')
        for a in 'ND':
            if group[a]['overrides'] == 0:
                assert group[a]['history'] == group['R']['history']
        ordered.append([group[a] for a in 'RND'])
    return ordered


def stats(rows):
    scores = [r['score'] for r in rows]
    count = Counter(scores)
    return dict(games=len(rows), score=np.mean(scores), wld=[count[x] for x in (1, 0, .5)],
                timeout=sum(bool(r['flags'] & 2) for r in rows),
                cutoff=sum(r['ticks'] >= 6960 for r in rows),
                mean_ticks=np.mean([r['ticks'] for r in rows]), median_ticks=np.median([r['ticks'] for r in rows]),
                **{k: np.sum([r[k] for r in rows], axis=0).tolist() for k in
                   ('decisions','eligible','triggers','overrides','requested','activated','kills','deaths',
                    'overflow','shadow_overflow','steps','terminals')})


def analyze(ordered):
    draws = np.random.default_rng(81383999).integers(124, size=(10000, 124))
    x = np.array([[r['score'] for r in trio] for trio in ordered]).reshape(124, 2, 2, 3)
    late = np.array([[r['ticks'] >= 6960 for r in trio] for trio in ordered]).reshape(x.shape)
    def interval(d):
        by_map = d.mean(axis=(1, 2))
        return dict(delta=by_map.mean(), ci95=np.quantile(by_map[draws].mean(1), [.025, .975]).tolist())
    out = {}
    for label, idx in [('all', slice(None)), ('generalist', slice(0, 1)), ('stress', slice(1, 2))]:
        arms = {a: stats([t[j] for i, t in enumerate(ordered) if label == 'all' or i//2 % 2 == idx.start])
                for j,a in enumerate('RND')}
        effects = {}
        for i,j in [(2,1),(2,0),(1,0)]:
            effects['RND'[i]+'-'+ 'RND'[j]] = {k: interval(v[:,idx,:,i]-v[:,idx,:,j]) for k,v in
                [('score', x), ('cutoff_draw', np.where(late, .5, x)), ('late', late.astype(float))]}
        out[label] = dict(arms=arms, effects=effects)
    e = out['all']['effects']
    lo,hi = e['D-N']['score']['ci95']
    advance = lo > 0 and hi >= .07 and e['D-R']['score']['delta'] > 0 and e['D-N']['cutoff_draw']['delta'] > 0
    out['screen'] = 'replicate' if advance else 'large benefit excluded' if hi < .07 else 'inconclusive'
    return out


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Requires assertions')
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('path', type=Path)
    path = ap.parse_args().path
    print(json.dumps(dict(records=s.digest(path/'games.jsonl'), **analyze(validate(path))), indent=2, allow_nan=False))
