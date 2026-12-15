"""Exploratory paired changes by buttons at the original KB15 decision."""
from pathlib import Path
import json
import os
import sys

import numpy as np

import check_kb15 as audit
from check_kb15_score import observation

PIN = '11ddba3681d90730fbb9c169603c36f5551efa2a4c9dfac5beacfaa1ac351afc'
MEASURES = ('keep2', 'keep4', 'score')
SPLITS = dict(jump=('off', 'on'), extras=('one', 'both'))


def describe(mean, residual):
    widths = 1.96 * np.linalg.norm(residual, axis=0) * np.sqrt(124/123)
    return {k:[float(m), float(w)] for k, m, w in zip(MEASURES, mean, widths, strict=True)}


def split(labels, data):
    """data[group, map] holds n and three sums in points."""
    assert data.shape == (2, 124, 4)
    out, means, residuals = {}, [], []
    missing = dict.fromkeys(MEASURES)
    for label, cells in zip(labels, data, strict=True):
        counts, sums = cells[:, 0], cells[:, 1:]
        n = int(counts.sum())
        result = missing
        if n:
            mean = sums.sum(0)/n
            residual = (sums-counts[:, None]*mean)/n
            means.append(mean)
            residuals.append(residual)
            result = describe(mean, residual)
        out[label] = dict(n=n, maps=int(np.count_nonzero(counts)), **result)
    key = labels[1]+'_minus_'+labels[0]
    out[key] = (describe(means[1]-means[0], residuals[1]-residuals[0])
                if len(means) == 2 else missing)
    return out


def contribution(row):
    t = row['root']
    assert 31 <= t <= 59
    code = int(row['base']['tape'][t, 1])
    n = (code & 14).bit_count()
    assert n in (2, 3) and code & (2 << row['kit'].index(16))
    m, _, _, counts, values = observation(row)
    assert counts['edits'] == 1
    # Use the same live-horizon and censoring rules as the primary score.
    return m, (code & 1, n-2), (1, values[4], values[5], values[0])


def report(pin, seal, score):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '' or pin != PIN:
        raise ValueError('CPU with assertions and verified KB15 pin required')
    from kb15 import k
    k.guard()
    assert audit.verify(pin, seal)['report'] == score
    official = audit.c.load(audit.ROOT/'report.json')['groups']
    stats = {name: np.zeros((2, 2, 124, 4), dtype=np.int64) for name in ('all', 'dc', 'r2')}
    raw = audit.c.load(audit.ROOT/'complete.json')
    for row in audit.records(raw['batches']):
        if row['root'] == -1:
            continue
        m, labels, packed = contribution(row)
        for group in ('all', row['rival']):
            for j, which in enumerate(labels):
                stats[group][j, which, m] += packed
    groups = {}
    for name, data in stats.items():
        ref = official[name]
        np.testing.assert_array_equal(data[0].sum(0), data[1].sum(0))
        total = data[0].sum((0, 1))
        assert total[0] == ref['edits'] and data[0, 1, :, 0].sum() == ref['jump_start']
        for j, key in enumerate(('keep2_pp','keep4_pp','delta_pp'), 1):
            np.testing.assert_allclose(total[j]/ref['starts'], ref[key][0], rtol=0, atol=1e-12)
        groups[name] = {key:split(labels, group) for (key, labels), group in zip(SPLITS.items(), data, strict=True)}
    assert audit.c.sha(audit.ROOT/'complete.json') == seal and audit.c.sha(audit.ROOT/'report.json') == score
    return dict(pin=pin, seal=seal, score=score, source=audit.c.sha(Path(__file__)), groups=groups)


if __name__ == '__main__':
    print(json.dumps(report(*sys.argv[1:]), indent=2, allow_nan=False))
