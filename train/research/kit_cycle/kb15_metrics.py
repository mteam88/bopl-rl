"""KB15 paired terminal changes and uninterrupted Roll requests."""
import numpy as np

from kb14_metrics import ARMS, END, MAPS, ORDERS, RIVALS, contrast, endpoint, need

PAIRED = ('roll', 'keep2', 'keep4', 'jump_edge')
COUNTS = ('edits', 'both_live', 'jump_start', 'same_activation')
WIDTH = len(COUNTS) + 2*len(PAIRED)


def events(base, early, t, slot):
    a, b = base['tape'], early['tape']
    need(type(t) is int and (t == -1 or 31 <= t <= 59) and t < min(len(a), len(b)), 'root')
    if t == -1:
        need(base['ticks'] == early['ticks'] and base['outcome'] == early['outcome']
             and np.array_equal(a, b), 'non-edit drift')
        return (0,)*WIDTH
    need(np.array_equal(a[:t], b[:t]), 'prefix')
    bit = 2 << slot
    expected = a[t, :12].copy()
    need(expected[1] & bit and expected[1] & (14 ^ bit), 'missing combination')
    expected[1] &= 1 | bit
    need(np.array_equal(expected, b[t, :12]) and np.array_equal(a[t, 22:], b[t, 22:]), 'edit')

    def flags(x):
        buttons = x[t:t+4, 1]
        on = (buttons & bit) != 0
        return (x[t, 12+slot] > 0, len(on) >= 2 and on[1], len(on) == 4 and on.all(),
                len(on) >= 2 and not (buttons[0] & 1) and (buttons[1] & 1))

    return (1, t+1 < min(len(a), len(b)), a[t, 1] & 1, np.array_equal(a[t, 12:15], b[t, 12:15]),
            *flags(a), *flags(b))


def summarize(games, trace):
    n = len(COUNTS)
    counts = dict(zip(COUNTS, trace[..., :n].reshape(-1, n).sum(0).tolist(), strict=True))
    paired = trace[..., n:].reshape(*trace.shape[:-1], 2, len(PAIRED))
    for j, key in enumerate(PAIRED):
        x, y = np.moveaxis(paired[..., j], -1, 0)
        counts[key+'_base'] = int(x.sum())
        counts[key+'_early'] = int(y.sum())
        counts[key+'_pp'] = contrast(2*(y-x))
    arms = {arm: dict(zip(END, total, strict=True)) for arm, total in zip(
        ARMS, games.reshape(-1, 2, len(END)).sum(0).tolist(), strict=True)}
    delta = games[..., 1, :] - games[..., 0, :]

    def signed(prefix):
        return delta[..., END.index(prefix+'wins')] - delta[..., END.index(prefix+'losses')]

    full = signed('')
    changes = full[trace[..., 0] == 1]
    return dict(starts=full.size, better=int((changes > 0).sum()), worse=int((changes < 0).sum()),
                equal=int((changes == 0).sum()), delta_pp=contrast(full), early_pp=contrast(signed('early_')),
                late_as_draw_pp=contrast(full - signed('late_')), **counts, **arms)


def score(stream):
    shape = (MAPS, len(RIVALS), len(ORDERS), 2)
    games = np.empty((*shape, 2, len(END)), np.int64)
    trace = np.full((*shape, WIDTH), -1, np.int64)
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
