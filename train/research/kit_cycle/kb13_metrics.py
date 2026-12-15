"""KB13 paired opening diagnostics from validated native tapes."""
from itertools import permutations

import numpy as np

from kb04_metrics import MAPS, OUTCOMES, RIVALS, need

PILOTS = ('ordinary', 'mixed', 'blend')
PAIRS = (('mixed', 'blend'), ('mixed', 'ordinary'), ('blend', 'ordinary'))
NAMES = {16: 'roll', 28: 'beam', 14: 'platform'}
ORDERS = tuple(permutations(NAMES))
COUNTER = (3, 2, 10)
CONDITIONS = ('random', 'counter')
FIELDS = (*OUTCOMES.values(), *NAMES.values(), 'none', 'unknown', 'multiple',
          'multi_pressed', 'contested', 'earliest', 'roll_contested', 'roll_won',
          *(name+'_before_rival' for name in NAMES.values()),
          'request', 'request_multi', 'request_blank')


def events(kit, tape):
    """First request and first activation are different windows in some games."""
    flags = []
    asked = np.flatnonzero(tape[:, 1] & 14)
    if asked.size:
        row = tape[asked[0]]
        flags.append('request')
        if (int(row[1]) >> 1).bit_count() > 1:
            flags.append('request_multi')
        if not row[12:15].any():
            flags.append('request_blank')
    activated = np.flatnonzero(tape[:, 12:15].any(1))
    if not activated.size:
        return flags + ['none']
    t = activated[0]
    row = tape[t]
    if tuple(row[6:9]) != kit:
        return flags + ['unknown']
    if row[12:15].sum() != 1:
        return flags + ['multiple']
    slot = int(row[12:15].argmax())
    name = NAMES[kit[slot]]
    flags.append(name)
    if not tape[:t+1, 17:20].any():
        flags.append(name+'_before_rival')
    pressed = [j for j in range(3) if row[1] & (2 << j)]
    if len(pressed) > 1:
        flags.append('multi_pressed')
    ready = [j for j in pressed if row[9+j]]
    if len(ready) > 1:
        flags.append('contested')
        if slot == ready[0]:
            flags.append('earliest')
        if kit.index(16) in ready:
            flags.append('roll_contested')
            if name == 'roll':
                flags.append('roll_won')
    return flags


def paired(d, n):
    # Field sums in each map, with early outcome coded as +1, -1 or 0.
    scaled = d * np.array([100]*len(FIELDS) + [50]) / n
    return {field: [float(x.mean()), float(1.96*x.std(ddof=1)/MAPS**.5)]
            for field, x in zip((*FIELDS, 'early_pp'), scaled.T, strict=True)}


def score(stream):
    shape = (2, len(PILOTS), MAPS, 2, 6, 2)
    seen = np.zeros(shape, bool)
    cube = np.zeros((*shape, len(FIELDS)+1), np.int64)
    seeds, defenders = {}, {}
    for game in stream:
        m, j, side, seed = (game[k] for k in ('map', 'order', 'side', 'seed'))
        a, r = PILOTS.index(game['pilot']), RIVALS.index(game['rival'])
        kit, enemy = tuple(game['kit']), tuple(game['enemy'])
        need(0 <= m < MAPS and 0 <= j < 6 and side in (0, 1) and kit == ORDERS[j], 'assignment')
        c = int(enemy == COUNTER)
        key = c, a, m, r, j, side
        need(not seen[key], 'duplicate')
        need(seeds.setdefault((m, r), seed) == seed and
             defenders.setdefault((m, r, c), enemy) == enemy, 'world drift')
        seen[key] = True
        tape, ticks, outcome = (game[k] for k in ('tape', 'ticks', 'outcome'))
        need(1 <= ticks <= 600 and (outcome != 'ongoing' or ticks == 600)
             and tape.shape == ((ticks+3)//4, 24), 'clock')
        for field in (OUTCOMES[outcome], *events(kit, tape)):
            cube[key][FIELDS.index(field)] = 1
        cube[key][-1] = int(outcome == 'a') - int(outcome == 'b')
    need(seen.all() and len(set(seeds.values())) == 248, 'coverage')
    groups, interactions = {}, {}

    def summarize(label, grid):
        n = int(np.prod(grid.shape[3:-1]))
        counts = grid.reshape(2, len(PILOTS), MAPS, n, -1).sum(3)
        for c, mode in enumerate(CONDITIONS):
            pilots = {}
            for pilot, totals in zip(PILOTS, counts[c].sum(1), strict=True):
                row = dict(zip(FIELDS, totals[:-1].tolist(), strict=True))
                need(sum(row[k] for k in (*NAMES.values(), 'none', 'unknown', 'multiple')) == MAPS*n,
                     'activation partition')
                row['early_pp'] = float(50*totals[-1]/(MAPS*n))
                pilots[pilot] = row
            groups[mode+'/'+label] = dict(starts=MAPS*n, pilots=pilots, deltas_pp={})
        effects = interactions[label] = {}
        for a, b in PAIRS:
            name = a+'-'+b
            d = counts[:, PILOTS.index(a)] - counts[:, PILOTS.index(b)]
            for mode, x in zip(CONDITIONS, d, strict=True):
                groups[mode+'/'+label]['deltas_pp'][name] = paired(x, n)
            effects[name] = paired(d[1]-d[0], n)

    summarize('all', cube)
    for i, rival in enumerate(RIVALS):
        summarize(rival, cube[:, :, :, i])
        summarize(f'seat{i}', cube[:, :, :, :, :, i])
    for j in range(6):
        summarize(f'order{j}', cube[:, :, :, :, j])
    return dict(games=int(seen.sum()), groups=groups, interactions_pp=interactions)
