"""KB14 terminal score and immediate Roll activation on validated paired games."""
import numpy as np

from kb06_metrics import contrast
from kb10_metrics import END, endpoint
from kb13_metrics import MAPS, ORDERS, RIVALS, need

ARMS = ('base', 'early')


def events(base, early, t, slot):
    a, b = base['tape'], early['tape']
    need(type(t) is int and t in (-1, 31) and t < min(len(a), len(b)), 'root')
    if t < 0:
        need(base['ticks'] == early['ticks'] and base['outcome'] == early['outcome']
             and np.array_equal(a, b), 'non-edit drift')
        return 0, 0, 0, 0
    need(np.array_equal(a[:t], b[:t]), 'prefix drift')
    before = a[t, :12].copy()
    need(before[1] in (0, 1), 'ability already requested')
    before[1] |= 2 << slot
    need(np.array_equal(before, b[t, :12]) and np.array_equal(a[t, 22:], b[t, 22:]), 'edit')
    # Simultaneous rival activations are after the decision. A count above
    # one in the Roll slot still contributes one start to activation incidence.
    return 1, not a[:t, 17:20].any(), a[t, 12+slot] > 0, b[t, 12+slot] > 0


def summarize(games, trace):
    edited, quiet, base, early = np.moveaxis(trace, -1, 0)
    counts = {arm: dict(zip(END, row, strict=True)) for arm, row in zip(
        ARMS, games.reshape(-1, 2, len(END)).sum(0).tolist(), strict=True)}
    delta = games[..., 1, :] - games[..., 0, :]

    def signed(prefix):
        return delta[..., END.index(prefix+'wins')] - delta[..., END.index(prefix+'losses')]

    full = signed('')
    changed = full[edited == 1]
    roll = early - base
    # contrast uses half-point units and clusters by the first axis (map).
    # Masking preserves the full denominator even on maps with zero edits.
    return dict(starts=edited.size, edits=changed.size, better=int((changed > 0).sum()),
                worse=int((changed < 0).sum()), equal=int((changed == 0).sum()), **counts,
                delta_pp=contrast(full), early_pp=contrast(signed('early_')),
                late_as_draw_pp=contrast(full - signed('late_')),
                roll_base=int(base.sum()), roll_early=int(early.sum()),
                roll_gains=int((roll > 0).sum()), roll_losses=int((roll < 0).sum()),
                roll_pp=contrast(2*roll), quiet_edits=int(quiet.sum()),
                quiet_pp=contrast(full*quiet), active_pp=contrast(full*(edited-quiet)))


def score(stream):
    shape = (MAPS, len(RIVALS), len(ORDERS), 2)
    games = np.empty((*shape, 2, len(END)), np.int64)
    trace = np.full((*shape, 4), -1, np.int64)
    for row in stream:
        m, rival, order, side = (row[k] for k in ('map', 'rival', 'order', 'side'))
        need(all(type(i) is int for i in (m, order, side)) and 0 <= m < MAPS and rival in RIVALS
             and side in (0, 1) and 0 <= order < len(ORDERS)
             and tuple(row['kit']) == ORDERS[order], 'assignment')
        ix = m, RIVALS.index(rival), order, side
        need(trace[ix][0] == -1, 'duplicate')
        games[ix] = [endpoint(row[key]) for key in ARMS]
        trace[ix] = events(row['base'], row['early'], row['root'], ORDERS[order].index(16))
    need((trace[..., 0] >= 0).all(), 'incomplete')
    groups = dict(all=summarize(games, trace))
    for axis, names in [(1, RIVALS), (2, [f'order{i}' for i in range(6)]), (3, ('seat0', 'seat1'))]:
        for i, name in enumerate(names):
            groups[name] = summarize(games.take(i, axis), trace.take(i, axis))
    return dict(games=2*trace[..., 0].size, groups=groups)
