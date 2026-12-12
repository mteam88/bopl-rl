"""Score a complete S01 file. Report both role counts and distinct games."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ARMS = ('raw', 'off', 'wait')


def read(path):
    import play
    data = path.read_bytes()
    if path.suffix == '.gz':
        data = gzip.decompress(data)
    meta, *fixtures = map(json.loads, data.splitlines())
    assert meta == play.provenance(), 'input provenance changed'
    for fixture, expected in zip(fixtures, play.fixtures(), strict=True):
        rows = fixture['rows']
        assert {k: fixture[k] for k in expected} == expected
        play.verify(rows)
        for r in rows:
            assert r['flags'] & 1 and not r['flags'] & 8
            assert 0 < r['ticks'] <= 10800 and r['winner'] in (0, 1, None)
            assert not r['flags'] & 2 or r['winner'] is None
            assert 0 <= r['blocked'] <= (r['ticks']+3)//4
            assert np.shape(r['events']) == (2, 9) and r['overflow'] >= 0
            if r['arm'] == 'off':
                assert r['events'][r['side']][:3] == [0]*3
        for off, wait in (rows[1:3], rows[3:]):
            if min(off['ticks'], wait['ticks']) <= play.SD:
                assert off['ticks'] == wait['ticks'] and off['history'] == wait['history']
                assert off['winner'] == wait['winner'] and off['events'] == wait['events']
    assert len(fixtures) == 248
    return fixtures, hashlib.sha256(data).hexdigest()


def perspective(fixture, arm):
    rows = fixture['rows']
    for side in (0, 1):
        r = rows[0 if arm == 'raw' else 2*side + ARMS.index(arm)]
        score = .5 if r['winner'] is None else float(r['winner'] == side)
        yield r, side, score


def summary(fixtures, arm):
    pairs = [p for f in fixtures for p in perspective(f, arm)]
    scores = [s for _, _, s in pairs]
    events = np.array([r['events'][side] for r, side, _ in pairs]).sum(0)
    games = [r for r, side, _ in pairs if side == 0 or arm != 'raw']
    ticks = [r['ticks'] for r in games]
    return dict(games=len(games), roles=len(scores), score=np.mean(scores),
                wld_roles=[scores.count(s) for s in (1, 0, .5)],
                cutoff_draw_score=np.mean([.5 if r['ticks'] >= 6960 else s for r, _, s in pairs]),
                cutoff=sum(t >= 6960 for t in ticks), timeout=sum(bool(r['flags'] & 2) for r in games),
                mean_ticks=np.mean(ticks), median_ticks=np.median(ticks),
                overflow=sum(r['overflow'] for r in games), blocked=sum(r['blocked'] for r in games),
                changed_histories=sum(r['history'] != f['rows'][0]['history'] for f in fixtures
                                      for r, side, _ in perspective(f, arm)),
                slot_activations=events[:3].tolist(), deaths=events[5:].tolist())


def contrasts(x, draws):
    # map × track × arm. The same bootstrap indices for every column and track.
    out = {}
    for a, b in [(1, 0), (2, 0), (2, 1)]:
        d = (x[:, :, a] - x[:, :, b]).mean(1)
        ci = np.quantile(d[draws].mean(1), [.025, .975])
        out[f'{ARMS[a]}_minus_{ARMS[b]}'] = dict(delta=d.mean(), ci95=ci.tolist(),
            maps_neg_zero_pos=[int(np.sum(np.sign(d) == s)) for s in (-1, 0, 1)])
    return out


def report(fixtures):
    x = np.array([[np.mean([s for _, _, s in perspective(f, arm)]) for arm in ARMS]
                  for f in fixtures]).reshape(124, 2, 3)
    assert np.all(x[:, :, 0] == .5)
    draws = np.random.default_rng(81347001).integers(124, size=(10000, 124))
    result = {}
    for track, idx in [('all', slice(None)), ('any3', slice(0, 1)), ('mirror', slice(1, 2))]:
        block = [f for f in fixtures if track == 'all' or f['track'] == track]
        result[track] = dict(arms={arm: summary(block, arm) for arm in ARMS},
                             effects=contrasts(x[:, idx, :], draws))
    low, high = result['all']['effects']['off_minus_raw']['ci95']
    result['primary'] = ('material deficit' if high < -.05 else 'equivalent' if low > -.05 and high < .05
                         else 'neither criterion met')
    return result


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Requires assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    fixtures, digest = read(parser.parse_args().path)
    print(json.dumps(dict(jsonl_sha256=digest, **report(fixtures)), indent=2, allow_nan=False))
