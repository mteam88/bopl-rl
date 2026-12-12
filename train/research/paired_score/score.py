"""One fixed, six-seed development contrast. A = control, B = treatment."""
from collections import Counter
from functools import cache
from itertools import product
from math import isfinite, sqrt
from pathlib import Path
from statistics import stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anchor_panel import fixture

ARMS = ('A', 'B')
# Integer weights: count a family once, not the external family twice.
WEIGHT = {'iid': 2, 'same': 2, 'external_a': 1, 'external_b': 1}
POINTS2 = {'a': 2, 'draw': 1, 'b': 0}  # lowercase a is the learner in BOTH arms
LATE = 6960
T975_DF5 = 2.570581835636305


@cache
def _tasks():
    if len(fixture.SEEDS) != 6 or set(fixture.TRACKS) != set(WEIGHT):
        raise ValueError('changed trial design')
    return {(seed, name): [dict(t, seed_base=kw['seed_base']) for t in fixture.schedule(kw)]
            for seed in fixture.SEEDS for name, _, kw in fixture.cells(seed)}


def _cell(key, games, expected):
    if len(games) != len(expected):
        raise ValueError(f'{key}: incomplete or duplicate legs')
    c = Counter()
    for i, (row, task) in enumerate(zip(games, expected, strict=True)):
        if any(row.get(k) != v for k, v in task.items()):
            raise ValueError(f'{key} row {i}: schedule mismatch')
        outcome, ticks, kind = row['outcome'], row['ticks'], row['draw_kind']
        if (outcome not in POINTS2 or type(ticks) is not int or not 0 < ticks <= 10800 or
                kind not in (None, 'timeout', 'both-dead', 'neither-won') or
                (kind is not None) != (outcome == 'draw') or (ticks == 10800) != (kind == 'timeout')):
            raise ValueError(f'{key} row {i}: invalid result')
        c[outcome] += 1
        c['late'] += ticks >= LATE
        c['timeout'] += kind == 'timeout'
        c['adjusted2'] += 1 if ticks >= LATE else POINTS2[outcome]
        engage = row['behavior']['engage_s']
        if engage is not None:
            if type(engage) not in (int, float) or not isfinite(engage) or not 0 <= engage <= 180:
                raise ValueError(f'{key} row {i}: invalid engagement')
            c['engaged'] += 1
            c['engage_s'] += engage
    c['n'] = len(games)
    c['points2'] = 2*c['a'] + c['draw']
    return c


def _arm(blocks):
    raw, w = Counter(), Counter()
    for track, cell in blocks:
        raw.update(cell)
        w.update({k: v * WEIGHT[track] for k, v in cell.items()})
    n = w['n']
    stats = dict(games=raw['n'], wins=raw['a'], losses=raw['b'], draws=raw['draw'],
                 timeouts=raw['timeout'], late_games=raw['late'], engagements=raw['engaged'],
                 score=w['points2']/(2*n), late_as_draw=w['adjusted2']/(2*n),
                 late=w['late']/n, timeout=w['timeout']/n, engagement=w['engaged']/n,
                 mean_engage_s=w['engage_s']/w['engaged'] if w['engaged'] else None)
    return stats, w


def _contrast(cells, *, seed=None, opponent=None, tracks=WEIGHT):
    # All cells have the same 124 maps x 2 seats. Preserve integer numerators
    # until division so ties in the exact null distribution stay ties.
    stats, w = {}, {}
    for arm in ARMS:
        stats[arm], w[arm] = _arm(
            (t, c) for (a, s, o, t), c in cells.items() if a == arm and t in tracks
            and (seed is None or s == seed) and (opponent is None or o == opponent))
    delta = {k: w['B'][k] - w['A'][k] for k in ('points2', 'adjusted2', 'late', 'timeout', 'engaged')}
    n = w['A']['n']
    stats.update(delta=delta['points2']/(2*n), late_as_draw_delta=delta['adjusted2']/(2*n),
                 late_delta=delta['late']/n, timeout_delta=delta['timeout']/n,
                 engagement_delta=delta['engaged']/n)
    return stats, delta['points2']


def _inference(delta, seed_deltas, units):
    n = len(units)
    extreme = sum(abs(sum(x*s for x, s in zip(units, signs))) >= abs(sum(units))
                  for signs in product((-1, 1), repeat=n))
    se = stdev(seed_deltas.values()) / sqrt(n)
    half = T975_DF5 * se
    return dict(delta=delta, seed_deltas=seed_deltas, se=se, df=n-1,
                ci95=[delta-half, delta+half], zero_variance=se == 0,
                extreme=extreme, permutations=2**n, p_two_sided=extreme / 2**n)


def analyze(rows):
    """Return the prespecified B minus A decision for complete, validated cells only."""
    tasks = _tasks()
    if set(rows) != {(arm, s, name) for arm in ARMS for s, name in tasks}:
        raise ValueError('expected exactly both arms and every seed/opponent/scenario cell')
    cells = {}
    for (seed, name), expected in tasks.items():
        opponent, track = name.split('_', 1)
        for arm in ARMS:
            key = arm, seed, name
            cells[arm, seed, opponent, track] = _cell(key, rows[key], expected)
    overall, _ = _contrast(cells)
    by_seed, units = {}, []
    for seed in fixture.SEEDS:
        by_seed[str(seed)], numerator = _contrast(cells, seed=seed)
        units.append(numerator)
    primary = _inference(overall['delta'], {s: r['delta'] for s, r in by_seed.items()}, units)
    by_track = {k: _contrast(cells, tracks=t)[0] for k, t in
                [('iid', ('iid',)), ('same', ('same',)), ('external', ('external_a', 'external_b'))]}
    by_role = {t: _contrast(cells, tracks=(t,))[0] for t in ('external_a', 'external_b')}
    by_opponent = {o: _contrast(cells, opponent=o)[0] for o in fixture.OPP}
    gates = dict(effect=primary['delta'] >= .02, sign_flip=primary['p_two_sided'] <= .05,
                 interval=primary['ci95'][0] > 0,
                 tracks=min(r['delta'] for r in by_track.values()) >= -.03,
                 roles=min(r['delta'] for r in by_role.values()) >= -.03,
                 opponents=min(r['delta'] for r in by_opponent.values()) >= -.03,
                 late=overall['late_delta'] <= .05, timeout=overall['timeout_delta'] <= .01,
                 adjusted=overall['late_as_draw_delta'] >= 0)
    return dict(advance=all(gates.values()), contrast='B-A', gates=gates, primary=primary,
                overall=overall, by_seed=by_seed, by_track=by_track,
                by_opponent=by_opponent, by_external_role=by_role)
