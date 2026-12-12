"""Mx01 paired development screen. Pure Python; no policy, simulator or file access."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, sqrt
import re
from statistics import NormalDist, mean, stdev

SEEDS = (14017, 14273)
ARMS = ('ordinary', 'mirror', 'base')
CELLS = ('iid', 'same', 'external', 'stress')
BLOCKS = range(4)
MAPS = range(124)
SEATS = (0, 1)
CONTRASTS = (('mirror', 'ordinary'), ('mirror', 'base'), ('ordinary', 'base'))
Z = NormalDist().inv_cdf(1 - .05 / (2 * len(CONTRASTS)))
FIELDS = set('arm seed cell block map seat fixture score ticks timeout'.split())


@dataclass
class _Tally:
    games: int = 0
    wins: int = 0
    draws: int = 0
    late: int = 0
    timeouts: int = 0
    ticks: int = 0
    late_as_draw_units: int = 0

    def add(self, r):
        late = r['ticks'] >= 6960
        self.games += 1
        self.wins += r['score'] == 1
        self.draws += r['score'] == .5
        self.late += late
        self.timeouts += r['timeout']
        self.ticks += r['ticks']
        self.late_as_draw_units += 1 if late else int(2 * r['score'])

    def rates(self):
        # Half-point integers and exact denominators until after sign and margin checks.
        return dict(score=Fraction(2*self.wins + self.draws, 2*self.games),
                    late_as_draw=Fraction(self.late_as_draw_units, 2*self.games),
                    late_rate=Fraction(self.late, self.games), timeout_rate=Fraction(self.timeouts, self.games))

    def summary(self):
        return dict(games=self.games, wins=self.wins, losses=self.games-self.wins-self.draws,
                    draws=self.draws, late=self.late, timeouts=self.timeouts, mean_ticks=self.ticks/self.games,
                    **_floats(self.rates()))


def _floats(record):
    return {k: float(v) for k, v in record.items()}


def _collect(rows):
    counts = {a: defaultdict(_Tally) for a in ARMS}
    ids, seen = {}, set()
    for line, r in enumerate(rows, 1):
        if not isinstance(r, dict) or r.keys() != FIELDS:
            raise ValueError(f'row {line}: unexpected schema')
        arm, cell, fid = r['arm'], r['cell'], r['fixture']
        if not (arm in ARMS and cell in CELLS and isinstance(fid, str) and re.fullmatch('[0-9a-f]{64}', fid)
                and all(type(r[k]) is int and r[k] in values for k, values in (
                    ('seed', SEEDS), ('block', BLOCKS), ('map', MAPS), ('seat', SEATS)))):
            raise ValueError(f'row {line}: invalid schedule')
        t, points = r['ticks'], r['score']
        if not (type(t) is int and 1 <= t <= 10800 and type(points) in (float, int) and points in (0, .5, 1)
                and r['timeout'] is (t == 10800) and (not r['timeout'] or points == .5)):
            raise ValueError(f'row {line}: invalid result')
        seed, b, m, seat = r['seed'], r['block'], r['map'], r['seat']
        scene = seed, cell, b, m
        if ids.setdefault(scene, fid) != fid:
            raise ValueError(f'row {line}: unpaired fixture')
        key = scene, arm, seat
        if key in seen:
            raise ValueError(f'row {line}: duplicate leg')
        seen.add(key)
        x = counts[arm]
        for bucket in ('all', ('seed', seed), ('cell', cell), ('map', m), ('seat', seat), (seed, cell)):
            x[bucket].add(r)
        if cell == 'stress':
            x['stress', b % 2].add(r)
    # Every key is in the Cartesian product; cardinality + uniqueness proves full coverage.
    if len(seen) != len(SEEDS)*len(CELLS)*len(BLOCKS)*len(MAPS)*len(ARMS)*len(SEATS):
        raise ValueError('incomplete panel')
    if len(set(ids.values())) != len(ids):
        raise ValueError('fixture reused between scenarios')
    return counts


def _summarize(x):
    return dict(**x['all'].summary(), by_cell={c: x['cell', c].summary() for c in CELLS},
                by_seed={str(s): dict(**x['seed', s].summary(),
                                      by_cell={c: x[s, c].summary() for c in CELLS}) for s in SEEDS},
                by_seat={str(i): x['seat', i].summary() for i in SEATS},
                stress_foes={'close-brawl': x['stress', 0].summary(), 'magnet-pull': x['stress', 1].summary()})


def _contrast(a, b):
    def diff(key):
        ref = b[key].rates()
        return {k: v-ref[k] for k, v in a[key].rates().items()}

    pooled = diff('all')
    by_seed = {str(s): diff(('seed', s)) for s in SEEDS}
    by_cell = {c: diff(('cell', c)) for c in CELLS}
    nonmirror = mean(by_cell[c]['score'] for c in ('iid', 'external', 'stress'))
    # iid and same both face the exact step-zero bank. A gain there alone
    # does not even establish the sign against different frozen policies.
    transfer = mean(by_cell[c]['score'] for c in ('external', 'stress'))
    # Balanced within every map. Cluster across both training seeds, not 248 map-seed units.
    ds = [diff(('map', m))['score'] for m in MAPS]
    if mean(ds) != pooled['score']:
        raise ValueError('map weighting mismatch')
    sd, delta = stdev(ds), float(pooled['score'])
    half = Z*sd/sqrt(len(ds))
    checks = dict(lift_2pp=pooled['score'] >= Fraction(2, 100), positive_lower=delta-half > 0,
                  positive_both_seeds=all(d['score'] > 0 for d in by_seed.values()),
                  same_positive=by_cell['same']['score'] > 0, nonmirror_positive=nonmirror > 0,
                  transfer_positive=transfer > 0, late_as_draw_positive=pooled['late_as_draw'] > 0,
                  cell_score_floor=min(d['score'] for d in by_cell.values()) >= Fraction(-3, 100),
                  cell_late_cap=max(d['late_rate'] for d in by_cell.values()) <= Fraction(5, 100),
                  cell_timeout_cap=max(d['timeout_rate'] for d in by_cell.values()) <= Fraction(1, 100))
    worst = sorted(MAPS, key=lambda m: (ds[m], m))[:ceil(.1*len(ds))]
    return dict(delta=delta, simultaneous_ci=[delta-half, delta+half], map_sd=sd,
                map_deltas=list(map(float, ds)), negative_maps=sum(d < 0 for d in ds),
                bottom_maps=worst, bottom_delta=float(mean(ds[m] for m in worst)),
                nonmirror_delta=float(nonmirror), transfer_delta=float(transfer),
                late_as_draw_delta=float(pooled['late_as_draw']),
                late_rate_delta=float(pooled['late_rate']), timeout_rate_delta=float(pooled['timeout_rate']),
                by_seed={k: _floats(d) for k, d in by_seed.items()},
                by_cell={k: _floats(d) for k, d in by_cell.items()}, checks=checks, passed=all(checks.values()))


def score(rows):
    """Score a complete 23,808-leg panel in any order. Invalid panels raise ValueError."""
    counts = _collect(rows)
    contrasts = {f'{a}_minus_{b}': _contrast(counts[a], counts[b]) for a, b in CONTRASTS}
    return dict(protocol='Mx01', games=sum(x['all'].games for x in counts.values()),
                unit='map', units=len(MAPS), bonferroni_z=Z,
                arms={a: _summarize(counts[a]) for a in ARMS}, contrasts=contrasts,
                eligible=dict(mirror=contrasts['mirror_minus_ordinary']['passed']
                              and contrasts['mirror_minus_base']['passed'],
                              ordinary=contrasts['ordinary_minus_base']['passed']))
