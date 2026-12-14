"""KB11_FOLLOW.md. Cumulative assigned-slot events from sealed, verified tapes."""
import json
import sys

import numpy as np

import check_kb11 as audit
from check_kb11_score import ARMS, MAPS, ORDERS, RIVALS, observe

HORIZONS = (4, 12, 60)
FIELDS = ('dash', 'rock', 'short', 'changed')


def measure(row):
    """Produce a compact observation without keeping references to full tapes."""
    scores = observe(row)
    t, kit = row['root'], tuple(row['kit'])
    seen = np.zeros((len(HORIZONS), len(ARMS), len(FIELDS)), dtype=int)
    if t == -1:
        return -1, 0, seen
    requested = int(bool(row['base']['tape'][t, 1] & (2 << kit.index(9))))
    signed = [scores[k]['wins'] - scores[k]['losses'] for k in ARMS]
    for j, name in enumerate(ARMS):
        game = row[name]
        for i, ticks in enumerate(HORIZONS):
            tape = game['tape'][t:t+ticks//4]
            seen[i, j] = (
                (tape[:, 12+kit.index(2)] > 0).any(),
                (tape[:, 12+kit.index(9)] > 0).any(),
                game['ticks'] - 4*t < ticks,
                (tape[:, 6:9] != kit).any(),
            )
    return requested, signed[1]-signed[0], seen


def estimate(values):
    assert values.shape == (MAPS,)
    return [float(values.mean()), float(1.96*values.std(ddof=1)/MAPS**0.5)]


def summarize(rows, request=None):
    levels = np.array([key[0] for key, _ in rows])
    n = len(rows)
    assert np.array_equal(np.bincount(levels), np.full(MAPS, n//MAPS))
    selected = np.array([r != -1 and (request is None or r == request) for _, (r, _, _) in rows])
    terminal = np.array([s for _, (_, s, _) in rows]) * selected
    data = np.stack([v for _, (_, _, v) in rows]) * selected[:, None, None, None]

    def maps(delta):
        return np.bincount(levels, weights=delta) * (100 / (n//MAPS))

    windows = {}
    dash = []
    for ticks, pair in zip(HORIZONS, data.transpose(1, 0, 2, 3), strict=True):
        window = windows[str(ticks)] = {}
        for i, field in enumerate(FIELDS):
            arms = pair[:, :, i]
            counts = window[field] = dict(zip(ARMS, arms.sum(0).tolist(), strict=True))
            if field in ('short', 'changed'):
                counts['either'] = int(arms.any(axis=1).sum())
            else:
                change = arms[:, 1]-arms[:, 0]
                counts.update(gain=int((change > 0).sum()), loss=int((change < 0).sum()),
                              pp=estimate(maps(change)))
                if field == 'dash':
                    dash.append(maps(change))
    return dict(starts=n, edits=int(selected.sum()), delta_pp=estimate(maps(terminal)*0.5),
                windows=windows, dash_60_minus_4_pp=estimate(dash[-1]-dash[0]))


def reconcile(group, official):
    assert all(group[key] == official[key] for key in ('starts', 'edits'))
    immediate = group['windows']['4']
    for ability in ('dash', 'rock'):
        for arm in ARMS:
            assert immediate[ability][arm] == official[arm][ability]
        np.testing.assert_allclose(immediate[ability]['pp'], official[ability+'_pp'], atol=1e-10, rtol=0)
    for direction in ('gain', 'loss'):
        assert immediate['dash'][direction] == official['dash_'+direction]
    np.testing.assert_allclose(group['delta_pp'], official['delta_pp'], atol=1e-10, rtol=0)


def analyze(stream, official):
    rows = {}
    for row in stream:
        key = tuple(row[k] for k in ('map', 'order', 'rival', 'side'))
        m, order, rival, side = key
        assert 0 <= m < MAPS and 0 <= order < 6 and rival in RIVALS and side in (0, 1)
        assert key not in rows and tuple(row['kit']) == ORDERS[order]
        rows[key] = measure(row)
    assert len(rows) == 2976
    groups = dict(all=summarize(list(rows.items())))
    for order in range(6):
        label = f'order{order}'
        subset = [(k, v) for k, v in rows.items() if k[1] == order]
        group = groups[label] = summarize(subset)
        parts = group['rock_request'] = {name:summarize(subset, i) for i, name in enumerate(('no', 'yes'))}
        assert sum(p['edits'] for p in parts.values()) == group['edits']
        assert abs(sum(p['delta_pp'][0] for p in parts.values()) - group['delta_pp'][0]) < 1e-10
        for ticks, window in group['windows'].items():
            for ability in ('dash', 'rock'):
                for field in (*ARMS, 'gain', 'loss'):
                    assert sum(p['windows'][ticks][ability][field] for p in parts.values()) == window[ability][field]
        if order == 3:
            for rival in RIVALS:
                groups[label+'/'+rival] = summarize([(k, v) for k, v in subset if k[2] == rival])
    for name, group in groups.items():
        reconcile(group, official[name])
    return groups


def report(pin, seal):
    receipt = audit.verify(pin, seal)
    root, c = audit.ROOT, audit.c
    hashes = c.load(root/'complete.json')['batches']
    original = c.load(root/'report.json')['groups']
    groups = analyze(audit.records(hashes), original)
    assert c.sha(root/'complete.json') == seal and c.sha(root/'report.json') == receipt['report']
    return dict(pin=pin, seal=seal, report=receipt['report'], groups=groups)


if __name__ == '__main__':
    print(json.dumps(report(*sys.argv[1:]), indent=2, allow_nan=False))
