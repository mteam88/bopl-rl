"""KC16 phase contributions and complete KS09 failure lists after closure."""
import json
import os
import sys

import numpy as np

import check_kc16 as audit
from check_kc16_score import PILOTS, panel
from kc11_slots import MAPS, estimate, split

LABELS = ('roll', 'roll/random', 'roll/counter', 'bow', 'other', 'overall', 'overall/dc',
          'overall/k2', 'brawl', 'brawl/all') + tuple(
              f'{family}/order{i}' for family in ('roll', 'bow', 'brawl') for i in range(6))


def failures(score):
    """Keep the primary comparisons separate and test all direct gates even on failure."""
    failed = dict(primary=[], mixed=[])

    def test(group, label, ref, minimum=None, lower=False):
        value = score['groups'][label]['mixed']['minus_pp'][ref]
        mean, width = value
        if (mean <= 0 if minimum is None else mean < minimum) or (lower and mean <= width):
            failed[group].append(dict(label=label, actor='mixed', ref=ref, estimate_pp=value,
                                      minimum_pp=minimum, require_positive_lower=lower))

    for ref in ('standard', 'ordinary', 'kc05', 'blend'):
        primary = ref == 'standard'
        group = 'primary' if primary else 'mixed'
        test(group, 'overall', ref, 1 if primary else 3, True)
        for rival in ('dc', 'k2'):
            test(group, 'overall/'+rival, ref)
    for ref in ('student', 'prior', 'previous', 'pair'):
        test('mixed', 'overall', ref)
    for family in ('roll', 'bow'):
        test('mixed', family, 'founder', 0)
    for label in ('other', 'brawl', 'brawl/all'):
        for ref in ('ordinary', 'founder'):
            test('mixed', label, ref, -2)

    qualified = not any(failed.values())
    assert score['primary'] == (not failed['primary'])
    assert score['passed'] == dict(mixed=qualified)
    assert score['nominee'] == ('mixed' if qualified else None)
    return failed


def contributions(data, indices, weights, group):
    # Every start remains in the denominator, including draws and other phases.
    times, points = data[:, indices, :].transpose(2, 0, 1)
    mass = weights.reshape(MAPS, -1).sum(1)
    assert (mass == mass[0]).all() and mass[0] > 0
    signed = (points-1)*weights
    phases = (times <= 600, (times > 600) & (times < 6960), times >= 6960)
    sums = np.stack([(signed*mask).reshape(len(PILOTS), MAPS, -1).sum(2) for mask in phases], axis=2)
    result = {}
    for actor, total in zip(PILOTS, sums, strict=True):
        row = group[actor]
        assert row['games'] == len(indices)
        x = result[actor] = 50*total/mass[0]
        np.testing.assert_allclose([50+x.sum(1).mean(), 50+x[:, :2].sum(1).mean()],
                                   [100*row['score'], 100*row['late_as_draw']], atol=1e-10, rtol=0)
    return result


def comparisons(actor, values, official):
    result = {}
    for ref in PILOTS:
        diff = values[actor] - values[ref]
        for field, measure in [('minus_pp', diff), ('late_minus_pp', diff[:, :2])]:
            np.testing.assert_allclose(estimate(measure.sum(1)), official[field][ref], atol=1e-10, rtol=0)
        if ref != actor:
            result[ref] = split(diff)
    return result


def summarize(stream, score):
    data, subsets, weights = panel(stream)
    phases = {}
    for label in LABELS:
        group = score['groups'][label]
        indices = subsets[label]
        w = weights[indices] if label.split('/')[0] == 'overall' else np.ones(len(indices), int)
        values = contributions(data, indices, w, group)
        phases[label] = dict(games=len(indices),
                             mixed_minus=comparisons('mixed', values, group['mixed']),
                             standard_minus=comparisons('standard', values, group['standard']))
    return dict(phases_pp=phases, failures=failures(score))


def report(seal, pin, receipt_sha, score_sha):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU with assertions required')
    root = audit.ROOT
    assert audit.c.sha(root/'score.json') == score_sha
    audit.verify(seal, pin, receipt_sha)
    plan, receipt, score = [audit.c.load(root/(k+'.json')) for k in ('plan', 'receipt', 'score')]
    result = summarize(audit.batches(root, plan, receipt), score)
    assert audit.c.sha(root/'receipt.json') == receipt_sha and audit.c.sha(root/'score.json') == score_sha
    return dict(training=seal, pin=pin, receipt=receipt_sha, score=score_sha, **result)


if __name__ == '__main__':
    print(json.dumps(report(*sys.argv[1:]), indent=2, allow_nan=False))
