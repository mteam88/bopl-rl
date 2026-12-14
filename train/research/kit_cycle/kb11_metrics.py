"""KB11. Changes per assigned start, paired by map."""
import numpy as np

from kb10_metrics import endpoint, END, ORDERS, RIVALS, MAPS, need, contrast

ARMS = ('base', 'release')
FIELDS = (*END, 'dash', 'rock')
FOCUS = ORDERS.index((20, 2, 9))


def summarize(grid, edited):
    arms = {key: dict(zip(FIELDS, row, strict=True)) for key, row in zip(
        ARMS, grid.reshape(-1, 2, len(FIELDS)).sum(0).tolist(), strict=True)}
    delta = grid[..., 1, :] - grid[..., 0, :]
    need(not delta[~edited].any(), 'unedited outcome')
    def signed(prefix):
        return delta[..., FIELDS.index(prefix+'wins')] - delta[..., FIELDS.index(prefix+'losses')]
    terminal = signed('')
    dash = delta[..., FIELDS.index('dash')]
    rock = delta[..., FIELDS.index('rock')]
    count = lambda a: int(np.count_nonzero(a))
    return dict(starts=edited.size, edits=count(edited), better=count(terminal > 0),
                worse=count(terminal < 0), equal=count(edited & (terminal == 0)),
                dash_gain=count(dash > 0), dash_loss=count(dash < 0),
                delta_pp=contrast(terminal), early_pp=contrast(signed('early_')),
                late_as_draw_pp=contrast(terminal-signed('late_')),
                dash_pp=contrast(2*dash), rock_pp=contrast(2*rock), **arms)


def score(stream):
    shape = (MAPS, len(RIVALS), len(ORDERS), 2)
    grid = np.zeros((*shape, 2, len(FIELDS)), np.int64)
    roots = np.full(shape, -2, np.int32)
    for row in stream:
        m, rival, order, side, t = (row[k] for k in ('map', 'rival', 'order', 'side', 'root'))
        kit = tuple(row['kit'])
        need(all(type(x) is int for x in (m, order, side, t)) and 0 <= m < MAPS and
             rival in RIVALS and 0 <= order < 6 and kit == ORDERS[order] and
             side in (0, 1) and (t == -1 or 1 <= t <= 75), 'assignment')
        ix = m, RIVALS.index(rival), order, side
        need(roots[ix] == -2, 'duplicate')
        roots[ix] = t
        for i, key in enumerate(ARMS):
            game = row[key]
            tape = game['tape']
            need(t < len(tape), 'no edit window')
            fired = tuple(t >= 0 and tape[t, 12+kit.index(k)] > 0 for k in (2, 9))
            grid[ix+(i,)] = (*endpoint(game), *fired)
    need((roots != -2).all(), 'incomplete')
    edits = roots >= 0
    groups = dict(all=summarize(grid, edits))
    for axis, labels in [(1, RIVALS), (2, [f'order{i}' for i in range(6)]), (3, ('seat0', 'seat1'))]:
        for i, key in enumerate(labels):
            groups[key] = summarize(grid.take(i, axis), edits.take(i, axis))
    for i, key in enumerate(RIVALS):
        groups[f'order{FOCUS}/'+key] = summarize(grid[:, i, FOCUS], edits[:, i, FOCUS])
    return dict(games=2*roots.size, groups=groups)
