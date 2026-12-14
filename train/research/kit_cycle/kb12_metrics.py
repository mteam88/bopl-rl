"""KB12. Pair both Meteor-first orders on three panels within each map."""
import numpy as np

from kb11_metrics import ARMS, FIELDS, MAPS, ORDERS, RIVALS, contrast, endpoint, need, summarize

ORDERS_TESTED = (2, 3)
PANELS = 3


def score(stream):
    shape = (MAPS, PANELS, len(RIVALS), len(ORDERS_TESTED), 2)
    grid = np.zeros((*shape, len(ARMS), len(FIELDS)), dtype=np.int64)
    # -2 missing, -1 unedited, 0/1 Rock request on the original edit packet.
    request = np.full(shape, -2, dtype=np.int8)
    for row in stream:
        m, panel, rival, order, side, t = (row[k] for k in ('map', 'panel', 'rival', 'order', 'side', 'root'))
        kit = tuple(row['kit'])
        need(all(type(x) is int for x in (m, panel, order, side, t)) and 0 <= m < MAPS and
             0 <= panel < PANELS and rival in RIVALS and order in ORDERS_TESTED and
             kit == ORDERS[order] and side in (0, 1) and (t == -1 or 1 <= t <= 75), 'assignment')
        ix = m, panel, RIVALS.index(rival), ORDERS_TESTED.index(order), side
        need(request[ix] == -2, 'duplicate')
        for i, key in enumerate(ARMS):
            game = row[key]
            tape = game['tape']
            need(t < len(tape), 'no edit window')
            fired = tuple(t >= 0 and tape[t, 12+kit.index(k)] > 0 for k in (2, 9))
            grid[ix+(i,)] = (*endpoint(game), *fired)
        request[ix] = -1 if t == -1 else bool(row['base']['tape'][t, 1] & (2 << kit.index(9)))
    need((request != -2).all(), 'incomplete')
    edited = request >= 0
    groups = dict(all=summarize(grid, edited))
    for axis, labels in [(2, RIVALS), (4, ('seat0', 'seat1'))]:
        for i, key in enumerate(labels):
            groups[key] = summarize(grid.take(i, axis), edited.take(i, axis))

    delta = grid[..., 1, :] - grid[..., 0, :]
    terminal = delta[..., FIELDS.index('wins')] - delta[..., FIELDS.index('losses')]
    for i, order in enumerate(ORDERS_TESTED):
        key = f'order{order}'
        group = groups[key] = summarize(grid[:, :, :, i], edited[:, :, :, i])
        for j, rival in enumerate(RIVALS):
            groups[key+'/'+rival] = summarize(grid[:, :, j, i], edited[:, :, j, i])
        # Both contributions retain every assigned start in this order.
        split = group['rock_request'] = {}
        for bit, name in enumerate(('no', 'yes')):
            use = request[:, :, :, i] == bit
            split[name] = dict(edits=int(use.sum()), delta_pp=contrast(terminal[:, :, :, i] * use),
                               dash_pp=contrast(2 * delta[:, :, :, i, :, FIELDS.index('dash')] * use),
                               rock_pp=contrast(2 * delta[:, :, :, i, :, FIELDS.index('rock')] * use))
    return dict(games=2*request.size, groups=groups,
                order3_minus_2_pp=contrast(terminal[:, :, :, 1] - terminal[:, :, :, 0]))
