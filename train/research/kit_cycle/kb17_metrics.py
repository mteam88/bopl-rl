"""KB17. Paired terminal changes under two orders of each held-out kit."""
import numpy as np

PILOTS = ('mixed7', 'ordinary7', 'mixed8', 'ordinary8')
RIVALS = ('dc', 'r2')
CONDITIONS = ('supported', 'missing')


def summarize(values):
    # map, block, seat, condition, pilot, [centered score in pp, terminal tick]
    points, ticks = values[..., 0], values[..., 1]
    n = int(points[..., 0, 0].size)
    raw = {}
    for i, condition in enumerate(CONDITIONS):
        raw[condition] = {}
        for j, pilot in enumerate(PILOTS):
            x = points[..., i, j]
            raw[condition][pilot] = dict(wins=int((x > 0).sum()), losses=int((x < 0).sum()),
                                        draws=int((x == 0).sum()), score_pct=50+float(x.mean()),
                                        timeouts=int((ticks[..., i, j] == 10800).sum()))

    def difference(x):
        return x[..., ::2] - x[..., 1::2]

    def interaction(x):
        return difference(x[..., 1, :]) - difference(x[..., 0, :])

    fields = dict(supported=difference(points[..., 0, :]), missing=difference(points[..., 1, :]),
                  interaction=interaction(points), early=interaction(points*(ticks <= 600)),
                  late_draw=interaction(points*(ticks < 6960)))
    effects = {}
    for pair, indices in [('ks07', [0]), ('ks08', [1]), ('mean', [0, 1])]:
        effects[pair] = {}
        for name, x in fields.items():
            maps = x[..., indices].reshape(124, -1).mean(axis=1)
            effects[pair][name] = [float(maps.mean()), float(1.96*maps.std(ddof=1)/np.sqrt(124))]
    changes = {}
    for j, pilot in enumerate(PILOTS):
        shift = points[..., 1, j] - points[..., 0, j]
        maps = shift.reshape(124, -1).mean(axis=1)
        changes[pilot] = [float(maps.mean()), float(1.96*maps.std(ddof=1)/np.sqrt(124))]
    return dict(starts=n, raw=raw, effects_pp=effects, change_pp=changes)


def score(stream):
    data = np.zeros((124, 4, 2, 2, 4, 2), dtype=np.int32)
    for game in stream:
        m, b, s, t = (game[k] for k in ('map', 'block', 'side', 'ticks'))
        if not (all(type(x) is int for x in (m, b, s, t))
                and 0 <= m < 124 and 0 <= b < 4 and s in (0, 1) and game['rival'] == RIVALS[b % 2]
                and 1 <= t <= 10800 and (t != 10800 or game['outcome'] == 'draw')):
            raise ValueError('invalid game')
        row = data[m, b, s, CONDITIONS.index(game['condition']), PILOTS.index(game['pilot'])]
        if row[1]:
            raise ValueError('duplicate')
        row[:] = {'a': 50, 'b': -50, 'draw': 0}[game['outcome']], t
    if not data[..., 1].all():
        raise ValueError('incomplete')
    groups = dict(all=summarize(data))
    for i, rival in enumerate(RIVALS):
        groups[rival] = summarize(data[:, i::2])
        groups[f'seat{i}'] = summarize(data[:, :, i:i+1])
        groups[f'block{i}'] = summarize(data[:, 2*i:2*i+2])
    estimates = groups['all']['effects_pp']
    mean, half = estimates['mean']['interaction']
    prioritize = (mean + half < 0 and all(estimates[k]['interaction'][0] < 0 for k in ('ks07', 'ks08'))
                  and all(groups[r]['effects_pp']['mean']['interaction'][0] < 0 for r in RIVALS))
    return dict(games=data[..., 1].size, groups=groups, prioritize=prioritize)
