"""Paired full-game effects on validated KB06 trajectories.

All starts contribute to each score, including maps without an edit.
Only better, worse, equal and Bow at the edit count edited starts.
"""
from math import sqrt

import numpy as np

from kb04_metrics import MAPS, ORDERS, RIVALS, need

FIELDS = ('wins', 'losses', 'draws', 'timeouts', 'early_wins', 'early_losses',
          'late_wins', 'late_losses', 'bow_at_edit', 'arrows', 'hits')


def measure(game, root, bow_slot):
    ticks, outcome, tape = (game[k] for k in ('ticks', 'outcome', 'tape'))
    need(type(ticks) is int and 1 <= ticks <= 10800 and outcome in ('a', 'b', 'draw')
         and (ticks < 10800 or outcome == 'draw'), 'endpoint')
    need(isinstance(tape, np.ndarray) and tape.shape == ((ticks+3)//4, 24)
         and tape.dtype.kind in 'iu' and root < len(tape), 'tape')
    need((tape[:, 12:17] >= 0).all(), 'telemetry')
    win, loss = outcome == 'a', outcome == 'b'
    activated = root >= 0 and tape[root, 12+bow_slot] > 0
    arrows, hits = tape[:, 15:17].sum(axis=0, dtype=np.int64)
    return (win, loss, outcome == 'draw', ticks == 10800, win and ticks <= 600, loss and ticks <= 600,
            win and ticks >= 6960, loss and ticks >= 6960, activated, arrows, hits)


def contrast(diff):
    # One signed outcome unit is half a game point. The map is the paired unit.
    totals = diff.reshape(MAPS, -1).sum(axis=1)
    n = diff.size
    total = int(totals.sum())
    dispersion = MAPS * int(totals @ totals) - total**2
    return [50 * total / n, 98 * sqrt(dispersion / (MAPS-1)) / n]


def summarize(cube, edited):
    starts, edits = edited.size, int(edited.sum())
    base, add = [dict(zip(FIELDS, row, strict=True)) for row in cube.sum((0, 1, 2, 3)).tolist()]
    for counts in (base, add):
        need(counts['wins'] + counts['losses'] + counts['draws'] == starts, 'outcomes')
        need(counts['bow_at_edit'] <= edits, 'activation')
    delta = cube[..., 1, :] - cube[..., 0, :]
    need(not delta[~edited].any(), 'non-edit drift')

    def signed(prefix):
        return delta[..., FIELDS.index(prefix+'wins')] - delta[..., FIELDS.index(prefix+'losses')]

    full = signed('')
    changed = full[edited]
    return dict(starts=starts, edits=edits, better=int((changed > 0).sum()),
                worse=int((changed < 0).sum()), equal=int((changed == 0).sum()),
                base=base, add=add, delta_pp=contrast(full), early_pp=contrast(signed('early_')),
                late_as_draw_pp=contrast(full - signed('late_')))


def score(stream):
    """Require every map, rival, order and seat exactly once in arbitrary order."""
    shape = (MAPS, len(RIVALS), len(ORDERS), 2)
    seen = np.zeros(shape, bool)
    edited = np.zeros(shape, bool)
    cube = np.empty((*shape, 2, len(FIELDS)), np.int64)
    for x in stream:
        rival, level, order, side, root = (x[k] for k in ('rival', 'map', 'order', 'side', 'root'))
        need(rival in RIVALS and type(level) is int and 0 <= level < MAPS
             and type(order) is int and 0 <= order < len(ORDERS)
             and type(side) is int and side in (0, 1), 'cell')
        need(type(root) is int and (root == -1 or 1 <= root < 150), 'edit index')
        kit = ORDERS[order]
        need(tuple(x['kit']) == kit, 'kit')
        key = level, RIVALS.index(rival), order, side
        need(not seen[key], 'duplicate')
        seen[key] = True
        edited[key] = root >= 0
        for i, arm in enumerate(('base', 'add')):
            cube[key+(i,)] = measure(x[arm], root, kit.index(4))
        base, add = x['base'], x['add']
        if root < 0:
            need(base['ticks'] == add['ticks'] and base['outcome'] == add['outcome']
                 and np.array_equal(base['tape'], add['tape']), 'non-edit drift')
        else:
            need(np.array_equal(base['tape'][:root], add['tape'][:root]), 'prefix drift')
    need(seen.all(), 'incomplete')
    groups = dict(all=summarize(cube, edited))
    for axis, names in [(1, RIVALS), (2, [f'order{i}' for i in range(6)]), (3, ['seat0', 'seat1'])]:
        for i, name in enumerate(names):
            groups[name] = summarize(cube.take([i], axis=axis), edited.take([i], axis=axis))
    return dict(games=2*seen.size, groups=groups)
