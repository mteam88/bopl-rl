"""Post hoc KC16 counter sensitivity, preserving equal family weights and map pairing."""
import json
import os
from pathlib import Path
import sys

import numpy as np

import check_kc16 as audit
from check_kc16_score import MAPS, PILOTS, RIVALS, panel
from kc_retention import estimate, interval

PAIRS = [('mixed', ref) for ref in ('standard', 'ordinary', 'kc05', 'student', 'pair', 'blend', 'prior', 'previous')]
PAIRS.append(('standard', 'stdblend'))
DESIGN = 'f9bdc64c49f7a17f0e8b3afcbd2938fff8036e7948c7be35e555baa06f089279'


def summarize(stream, official):
    data, subsets, _ = panel(stream)
    points = data[:, :, 1] * 50
    changes = np.stack([points[PILOTS.index(a)]-points[PILOTS.index(b)] for a, b in PAIRS])
    result = {}
    for rival in ('all', *RIVALS):
        suffix = '' if rival == 'all' else '/'+rival
        counts, estimates = {}, {}

        def measure(label, group, per_map):
            # The frozen physical-seat reader returns each pooled subset sorted by map.
            idx = np.asarray(subsets[group]).reshape(MAPS, per_map)
            take = np.isin(idx, subsets[label+suffix])
            mass = take.sum(1)
            if rival == 'all':
                assert (mass == per_map).all()
            elif group.endswith('/counter'):
                assert (mass == 0).sum() == (mass == 12).sum() == 62
            elif group.endswith('/random'):
                assert (mass == 12).sum() == (mass == 24).sum() == 62
            else:
                assert (mass == per_map//2).all()
            totals = (changes[:, idx]*take).sum(2)
            counts[group] = dict(starts=int(mass.sum()), maps=int(np.count_nonzero(mass)))
            # First column is the point estimate. The other 124 are signed map residuals.
            estimates[group] = np.stack([np.r_[mu, u] for mu, u in (estimate(mass, x) for x in totals)])

        for family in ('roll', 'bow'):
            measure(family, family, 48)
            measure(family, family+'/counter', 12)
            measure(family, family+'/random', 36)
            estimates[family+'/gap'] = estimates[family+'/counter']-estimates[family+'/random']
        measure('other', 'other', 32)
        for key in ('counter', 'random', 'gap'):
            estimates['targets/'+key] = (estimates['roll/'+key]+estimates['bow/'+key])/2
        estimates['without_counters'] = (2*estimates['targets/random']+estimates['other'])/3
        # Each rival's counter count varies across maps. Center the original
        # target scores directly, before taking the paired sensitivity shift.
        estimates['overall'] = (estimates['roll']+estimates['bow']+estimates['other'])/3
        estimates['shift'] = estimates['without_counters']-estimates['overall']
        np.testing.assert_allclose(estimates['shift'][:, 0], -estimates['targets/gap'][:, 0]/6, atol=1e-12)
        cells = {}
        for name, matrix in estimates.items():
            cell = cells[name] = {}
            for (a, b), row in zip(PAIRS, matrix, strict=True):
                effect = cell[a+'-'+b] = interval(row[0], row[1:])
                if name in ('overall', 'other') or (rival == 'all' and name in counts):
                    np.testing.assert_allclose(effect, official[name+suffix][a]['minus_pp'][b], atol=1e-10, rtol=0)
        result[rival] = dict(counts=counts, effects_pp=cells)
    return result


def report(training, pin, receipt, score):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU with assertions required')
    root, sha = audit.ROOT, audit.c.sha
    source = Path(__file__)
    assert sha(source.with_name('KC16_TRANSFER.md')) == DESIGN
    assert sha(root/'score.json') == score
    audit.verify(training, pin, receipt)
    plan, closed, result = [audit.c.load(root/(name+'.json')) for name in ('plan','receipt','score')]
    groups = summarize(audit.batches(root, plan, closed), result['groups'])
    assert sha(root/'receipt.json') == receipt and sha(root/'score.json') == score
    return dict(training=training, pin=pin, receipt=receipt, score=score, design=DESIGN, source=sha(source),
                estimator=sha(source.with_name('kc_retention.py')), groups=groups)


if __name__ == '__main__':
    print(json.dumps(report(*sys.argv[1:]), indent=2, allow_nan=False))
