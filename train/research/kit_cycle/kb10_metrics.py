"""KB10 paired score, next-action feedback and outcomes from complete trajectories."""
import numpy as np

from kb06_metrics import MAPS, contrast
from kb08_metrics import RIVALS, ORDERS, need

ARMS = ('base', 'early')
END = ('wins', 'losses', 'draws', 'timeouts', 'early_wins', 'early_losses', 'late_wins', 'late_losses')
TRACE = ('edits', 'same_activation', 'both_continue', 'aim_changed', 'buttons_changed', 'rival_changed',
         'repeat_base', 'repeat_early', 'over45', 'same_buttons', 'aim_changed_same_buttons')


def endpoint(game):
    t, result, tape = (game[key] for key in ('ticks', 'outcome', 'tape'))
    need(type(t) is int and 1 <= t <= 10800 and result in ('a', 'b', 'draw')
         and (t < 10800 or result == 'draw') and tape.shape == ((t+3)//4, 24), 'terminal')
    w, l = result == 'a', result == 'b'
    return w, l, result == 'draw', t == 10800, w and t <= 600, l and t <= 600, w and t >= 6960, l and t >= 6960


def feedback(a, b, t):
    need(type(t) is int and -1 <= t < min(75, len(a), len(b)), 'root')
    if t < 0:
        need(np.array_equal(a, b), 'non-edit')
        return np.zeros(len(TRACE), dtype=int)
    need(np.array_equal(a[:t], b[:t]), 'prefix')
    dropped = int(a[t, 1]) & ~int(b[t, 1])
    need(dropped and not (dropped & 1) and b[t, 1] == (a[t, 1] & ~dropped), 'edit')
    same = np.array_equal(a[t, 12:15], b[t, 12:15])
    if t+1 >= min(len(a), len(b)):
        return (1, same) + (0,)*(len(TRACE)-2)
    x, y = a[t+1], b[t+1]
    aim, buttons = x[0] != y[0], x[1] != y[1]
    distance = abs(int(x[0])-int(y[0]))
    large = x[0] > 0 and y[0] > 0 and 8*min(distance, 255-distance) > 255
    return (1, same, 1, aim, buttons, not np.array_equal(x[3:6], y[3:6]),
            bool(x[1] & dropped), bool(y[1] & dropped), large, not buttons, aim and not buttons)


def summarize(games, trace):
    n = trace[..., 0].size
    counts = dict(zip(TRACE, trace.reshape(-1, len(TRACE)).sum(0).tolist(), strict=True))
    arms = {k:dict(zip(END, row, strict=True)) for k, row in zip(
        ARMS, games.reshape(-1, 2, len(END)).sum(0).tolist(), strict=True)}
    delta = games[..., 1, :] - games[..., 0, :]
    need(not delta[trace[..., 0] == 0].any(), 'unedited outcomes')
    def signed(prefix):
        return delta[..., END.index(prefix+'wins')] - delta[..., END.index(prefix+'losses')]
    terminal = signed('')
    better, worse = int((terminal > 0).sum()), int((terminal < 0).sum())
    repeat = trace[..., TRACE.index('repeat_early')] - trace[..., TRACE.index('repeat_base')]
    return dict(starts=n, better=better, worse=worse, equal=counts['edits']-better-worse,
                delta_pp=contrast(terminal), early_pp=contrast(signed('early_')),
                late_as_draw_pp=contrast(terminal-signed('late_')), repeat_pp=contrast(2*repeat),
                **arms, **counts)


def score(stream):
    shape = (MAPS, len(RIVALS), len(ORDERS), 2)
    games = np.zeros((*shape, 2, len(END)), dtype=np.int64)
    trace = np.full((*shape, len(TRACE)), -1, dtype=np.int64)
    for row in stream:
        m, rival, order, side = (row[key] for key in ('map', 'rival', 'order', 'side'))
        need(all(type(v) is int for v in (m, order, side)) and 0 <= m < MAPS and rival in RIVALS
             and side in (0, 1) and 0 <= order < 6 and tuple(row['kit']) == ORDERS[order], 'assignment')
        ix = m, RIVALS.index(rival), order, side
        need(trace[ix][0] == -1, 'duplicate')
        games[ix] = [endpoint(row[key]) for key in ARMS]
        trace[ix] = feedback(row['base']['tape'], row['early']['tape'], row['root'])
    need((trace >= 0).all(), 'incomplete')
    groups = dict(all=summarize(games, trace))
    for axis, labels in [(1, RIVALS), (2, [f'order{i}' for i in range(6)]), (3, ('seat0', 'seat1'))]:
        for j, key in enumerate(labels):
            groups[key] = summarize(games.take(j, axis), trace.take(j, axis))
    return dict(games=2*trace[..., 0].size, groups=groups)
