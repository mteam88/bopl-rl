"""B01: all fixed H01 EMA trajectories versus 142B. No model selection."""
from collections import defaultdict
from math import sqrt
import re
from statistics import NormalDist, mean, stdev

SEEDS = (12631, 12632)
ARMS = ('legacy', 'direct', 'long', 'directlong')
RUNGS = (491_520_000, 983_040_000)
CELLS = ('iid', 'same')
BLOCKS = SEATS = (0, 1)
MAPS = range(124)
GAMES = 15_872
Z = NormalDist().inv_cdf(1 - .05 / (2 * len(ARMS) * 3))
FIELDS = set('arm seed rung cell block map seat fixture score ticks timeout sudden_death'.split())


def _collect(rows):
    seen, ids = set(), {}
    groups = {arm: defaultdict(list) for arm in ARMS}
    for i, r in enumerate(rows, 1):
        if not isinstance(r, dict) or r.keys() != FIELDS:
            raise ValueError(f'row {i}: schema')
        arm, cell, fid = r['arm'], r['cell'], r['fixture']
        if not (arm in ARMS and cell in CELLS and isinstance(fid, str) and re.fullmatch('[0-9a-f]{64}', fid)
                and all(type(r[k]) is int and r[k] in values for k, values in (
                    ('seed', SEEDS), ('rung', RUNGS), ('block', BLOCKS), ('map', MAPS), ('seat', SEATS)))):
            raise ValueError(f'row {i}: schedule')
        t, x = r['ticks'], r['score']
        if not (type(t) is int and 1 <= t <= 10800 and type(x) in (int, float) and x in (0, .5, 1)
                and r['sudden_death'] is (t >= 6960) and r['timeout'] is (t == 10800)
                and (not r['timeout'] or x == .5)):
            raise ValueError(f'row {i}: outcome')
        seed, rung, m, seat = r['seed'], r['rung'], r['map'], r['seat']
        scene = seed, cell, r['block'], m
        if ids.setdefault(scene, fid) != fid:
            raise ValueError('unpaired fixture')
        key = scene, arm, rung, seat
        if key in seen:
            raise ValueError('duplicate leg')
        seen.add(key)
        for group in ('all', ('seed', seed), ('cell', cell), ('map', m), ('seat', seat), (seed, cell)):
            groups[arm][rung, group].append(r)
    if len(seen) != GAMES or len(set(ids.values())) != len(ids):
        raise ValueError('incomplete or reused schedule')
    return groups


def _tally(rows):
    n = len(rows)
    wins = sum(r['score'] == 1 for r in rows)
    draws = sum(r['score'] == .5 for r in rows)
    score = (wins + draws/2)/n
    late_as_draw = sum(.5 if r['sudden_death'] else r['score'] for r in rows)/n
    return dict(games=n, wins=wins, draws=draws, losses=n-wins-draws, score=score, gap=score-.5,
                late_as_draw=late_as_draw, late_as_draw_gap=late_as_draw-.5,
                late=sum(r['sudden_death'] for r in rows), timeouts=sum(r['timeout'] for r in rows),
                mean_ticks=sum(r['ticks'] for r in rows)/n)


def _trajectory(groups, key):
    mid, final = (_tally(groups[r, key]) for r in RUNGS)
    return dict(mid=mid, final=final, growth=final['score']-mid['score'],
                late_as_draw_growth=final['late_as_draw']-mid['late_as_draw'])


def _interval(values):
    mu, sd = mean(values), stdev(values)
    half = Z * sd / sqrt(len(values))
    return dict(delta=mu, map_sd=sd, simultaneous_ci=[mu-half, mu+half])


def _report(groups):
    maps = [_trajectory(groups, ('map', m)) for m in MAPS]
    return dict(**_trajectory(groups, 'all'),
                intervals=dict(mid_gap=_interval([x['mid']['gap'] for x in maps]),
                               final_gap=_interval([x['final']['gap'] for x in maps]),
                               growth=_interval([x['growth'] for x in maps])),
                by_seed={str(k): dict(**_trajectory(groups, ('seed', k)),
                                      by_cell={c: _trajectory(groups, (k, c)) for c in CELLS}) for k in SEEDS},
                by_cell={c: _trajectory(groups, ('cell', c)) for c in CELLS},
                by_seat={str(i): _trajectory(groups, ('seat', i)) for i in SEATS})


def score(rows):
    groups = _collect(rows)
    return dict(protocol='B01', games=GAMES, learner_steps=dict(mid=RUNGS[0], final=RUNGS[1]),
                bonferroni_z=Z, clusters=len(MAPS), unit='map',
                arms={arm: _report(groups[arm]) for arm in ARMS})
