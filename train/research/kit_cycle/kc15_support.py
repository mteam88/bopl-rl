"""Secondary within-world comparison for KC15 only, after independent review."""
import json
import os
from pathlib import Path
import sys

import numpy as np

import check_kc15 as audit
from kc14_support import LABELS, changes, paired_worlds, ratio

EXPECTED = {'dc': ((1020, 164, 112, 936), 172, 122),
            'k2': ((1016, 178, 128, 910), 179, 121),
            'all': ((2036, 342, 240, 1846), 351, 124)}


def summarize(worlds, score):
    groups = {}
    for panel, (expected, n_worlds, n_maps) in EXPECTED.items():
        counts = np.zeros((4, 124), int)
        totals = np.zeros_like(counts)
        eligible = np.zeros(124, int)
        swing = np.zeros(124)
        for m, rival, values in worlds:
            if panel not in ('all', rival):
                continue
            for j, key in enumerate(LABELS):
                counts[j, m] += len(values.get(key, ()))
                totals[j, m] += sum(values.get(key, ()))
            if 'added_only' in values and 'neither' in values:
                eligible[m] += 1
                swing[m] += np.mean(values['added_only']) - np.mean(values['neither'])
        assert tuple(counts.sum(1)) == expected
        assert (eligible.sum(), np.count_nonzero(eligible)) == (n_worlds, n_maps)
        mass = counts.sum(0)
        if panel == 'all':
            assert (mass == 36).all()
            official = score['groups']['roll/random']['coverage']['minus_pp']['mixed']
        else:
            assert sorted(mass) == [12]*62 + [24]*62
            official = score['rival_random_pp'][panel]
        full = ratio(totals.sum(0), mass)
        np.testing.assert_allclose(full, official, atol=1e-10, rtol=0)
        cells = {key: dict(starts=int(n.sum()), maps=int(np.count_nonzero(n)),
                           effect_pp=ratio(x, n), contribution_pp=ratio(x, mass))
                 for key, x, n in zip(LABELS, totals, counts, strict=True)}
        assert abs(sum(v['contribution_pp'][0] for v in cells.values()) - full[0]) < 1e-10
        groups[panel] = dict(starts=int(mass.sum()), effect_pp=full, cells=cells,
                             eligible_worlds=n_worlds, eligible_maps=n_maps,
                             within_world_added_minus_neither_pp=ratio(swing, eligible))
    return groups


def report(training, pin, receipt, score):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU only with assertions enabled')
    assert training == audit.SEAL
    root, v = audit.ROOT, audit.v
    assert v.c.sha(root/'score.json') == score
    with audit.bind():
        v.verify(training, pin, receipt)
        assert v.c.sha(v.KS/'plan.json') == v.ALLOCATION
        tables = v.c.load(v.KS/'plan.json')['spec']['tables']
        plan, closure, result = [v.c.load(root/(k+'.json')) for k in ('plan', 'receipt', 'score')]
        stream = v.batches(root, plan, closure)
        groups = summarize(list(paired_worlds(stream, changes(tables))), result)
    assert v.c.sha(root/'receipt.json') == receipt and v.c.sha(root/'score.json') == score
    assert v.c.sha(v.KS/'complete.json') == training
    return dict(training=training, pin=pin, receipt=receipt, score=score,
                source=v.c.sha(Path(__file__)), groups=groups)


if __name__ == '__main__':
    print(json.dumps(report(*sys.argv[1:]), indent=2, allow_nan=False))
