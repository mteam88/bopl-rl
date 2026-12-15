"""Descriptive timing of KB16 wins, conditional on already verified terminal pairs."""
import json
import os
from pathlib import Path

import numpy as np

import check_kb16 as audit

PIN = 'f9a457bf4b66d1c2cbce97c7ae528bdeaea9365b459fe596b0a23f6a37617798'
C = 'e7a22f5c57115f67869fc92cf5da45a8049e6039917d19985f5ddd7ff98aa388'
S = '546a8e8979e401f81f21f09596d7197e1bd4fffd798054e213788114f9d39c18'


def summary(ticks, points):
    """Axes are map, starts within map, arm. Points are centered at a draw."""
    assert ticks.shape == points.shape and ticks.shape[0] == 124 and ticks.shape[2] == 2
    early = np.where(ticks <= 600, points, 0)
    terminal = points[:, :, 1] - points[:, :, 0]
    delta = early[:, :, 1] - early[:, :, 0]

    def cross(i):
        wins = early[:, :, i] == 50
        other = points[:, :, 1-i][wins]
        fast = early[:, :, 1-i][wins]
        counts = dict(win_by_600=int((fast == 50).sum()), win_later=int(((other == 50) & (fast == 0)).sum()),
                      loss=int((other == -50).sum()), draw=int((other == 0).sum()))
        assert sum(counts.values()) == int(wins.sum())
        return counts

    def paired(x):
        values = x.mean(axis=1)
        return [float(values.mean()), float(1.96*values.std(ddof=1)/np.sqrt(124))]

    return dict(starts=terminal.size, base_early_win_to_omitted=cross(0), omitted_early_win_to_base=cross(1),
                early_pp=paired(delta), terminal_pp=paired(terminal), after_600_pp=paired(terminal-delta),
                early_same_result_pp=paired(delta*(terminal == 0)),
                early_changed_result_pp=paired(delta*(terminal != 0)))


def report():
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU with assertions required')
    root, c = audit.ROOT, audit.c
    assert c.sha(root/'complete.json') == C and c.sha(root/'report.json') == S
    receipt, plan, score = [c.load(root/(key+'.json')) for key in ('complete', 'plan', 'report')]
    assert receipt['pin'] == PIN and receipt['report'] == S
    audit.validate_plan(plan, PIN)
    fields = np.zeros((124, 2, 6, 2, 2, 2), int)
    for row in audit.records(receipt['batches']):
        key = row['map'], ('dc', 'r2').index(row['rival']), row['order'], row['side']
        assert not fields[key].any()
        for i, name in enumerate(('base', 'early')):
            game = row[name]
            fields[key][i] = game['ticks'], {'a': 50, 'draw': 0, 'b': -50}[game['outcome']]
    assert (fields[..., 0] > 0).all()
    groups = {}
    for key, data in [('all', fields), ('dc', fields[:, 0]), ('r2', fields[:, 1])]:
        ticks, points = np.moveaxis(data.reshape(124, -1, 2, 2), -1, 0)
        group = groups[key] = summary(ticks, points)
        ref = score['groups'][key]
        for field, original in [('early_pp', 'early_pp'), ('terminal_pp', 'delta_pp')]:
            np.testing.assert_allclose(group[field], ref[original], atol=1e-11, rtol=0)
        for label, arm in [('base_early_win_to_omitted', 'base'), ('omitted_early_win_to_base', 'early')]:
            assert sum(group[label].values()) == ref[arm]['early_wins']
    assert c.sha(root/'complete.json') == C and c.sha(root/'report.json') == S
    return dict(pin=PIN, seal=C, score=S, source=c.sha(Path(__file__)), groups=groups)


if __name__ == '__main__':
    print(json.dumps(report(), indent=2, allow_nan=False))
