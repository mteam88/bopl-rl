"""DC01: one complete, paired development panel. No model or result-file access."""

from collections import defaultdict
from fractions import Fraction
from math import sqrt
from pathlib import Path
import re
from statistics import mean, stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from defense.score import Tally, MAPS

SEEDS = (12881, 13137)
BASE = ('base',)
G = tuple(f'g{s}' for s in SEEDS)
R = tuple(f'r{s}' for s in SEEDS)
PILOTS = BASE + G + R
BROAD = ('70b', 's2')
BLOCKS = {'broad': range(8), 'target': range(4)}
RIVALS = {'broad': BROAD, 'target': BASE}
Z = 2.498
FIELDS = set('panel block pilot rival map seat fixture score ticks timeout sudden_death'.split())
GAMES = 30752


def matchups(panel):
    for rival in RIVALS[panel]:
        for pilot in PILOTS:
            yield pilot, rival
    if panel == 'target':
        for rival in G:
            for pilot in BASE + R:
                yield pilot, rival


def stratum(panel, b):
    return ('random' if b < 4 else 'authored') if panel == 'broad' else f'kit{b}'


def _collect(rows):
    legal = {p: set(matchups(p)) for p in BLOCKS}
    counts = defaultdict(lambda: defaultdict(Tally))
    ids, seen = {}, set()
    for n, row in enumerate(rows, 1):
        if not isinstance(row, dict) or row.keys() != FIELDS:
            raise ValueError(f'row {n}: wrong fields')
        p, b, a, r = (row[k] for k in ('panel', 'block', 'pilot', 'rival'))
        m, seat, fid = row['map'], row['seat'], row['fixture']
        if not (
            all(type(x) is str for x in (p, a, r, fid))
            and p in legal
            and (a, r) in legal[p]
            and re.fullmatch('[0-9a-f]{64}', fid)
            and type(b) is int
            and b in BLOCKS[p]
            and type(m) is int
            and m in MAPS
            and type(seat) is int
            and seat in (0, 1)
        ):
            raise ValueError(f'row {n}: wrong schedule')
        t, v = row['ticks'], row['score']
        if not (
            type(t) is int
            and 0 < t <= 10800
            and type(v) in (int, float)
            and v in (0, 0.5, 1)
            and row['timeout'] is (t == 10800)
            and (t != 10800 or v == 0.5)
            and row['sudden_death'] is (t >= 6960)
        ):
            raise ValueError(f'row {n}: invalid outcome')
        scene = p, b, m
        if ids.setdefault(scene, fid) != fid:
            raise ValueError(f'row {n}: unpaired fixture')
        key = scene, a, r, seat
        if key in seen:
            raise ValueError(f'row {n}: duplicate leg')
        seen.add(key)
        cells = counts[p, a, r]
        for tag in ('all', ('map', m), ('seat', seat), ('stratum', stratum(p, b))):
            cells[tag].add(row)
    if len(seen) != GAMES or len(ids) != 12 * len(MAPS):
        raise ValueError('incomplete schedule')
    if len(ids) != len(set(ids.values())):
        raise ValueError('fixture reused')
    return counts


def _strata(p):
    return sorted({stratum(p, b) for b in BLOCKS[p]})


def _summary(p, cells):
    return dict(
        **cells['all'].summary(),
        by_seat={str(i): cells['seat', i].summary() for i in (0, 1)},
        by_stratum={s: cells['stratum', s].summary() for s in _strata(p)},
    )


def _float(x):
    return {k: float(v) for k, v in x.items()}


def _contrast(counts, p, left, right, *, primary):
    # Full factorial for the comparison; each baseline leg is counted once.
    def diff(tag='all', pilots=left, controls=right, rivals=RIVALS[p]):
        def avg(keys):
            rates = [counts[p, a, r][tag].rates() for a in keys for r in rivals]
            return {k: mean(x[k] for x in rates) for k in rates[0]}

        base = avg(controls)
        return {k: v - base[k] for k, v in avg(pilots).items()}

    pooled = diff()
    seeds = {
        str(s): diff(pilots=(left[i],), controls=BASE if right == BASE else (right[i],))
        for i, s in enumerate(SEEDS)
    }
    rivals = {r: diff(rivals=(r,)) for r in RIVALS[p]}
    strata = {s: diff(('stratum', s)) for s in _strata(p)}
    ds = [diff(('map', m))['score'] for m in MAPS]
    lift = pooled['score']
    if mean(ds) != lift or mean(x['score'] for x in seeds.values()) != lift:
        raise ValueError('unequal comparison weights')
    sd = stdev(ds)
    out = dict(
        **_float(pooled),
        map_sd=sd,
        map_deltas=list(map(float, ds)),
        by_seed={k: _float(v) for k, v in seeds.items()},
        by_rival={k: _float(v) for k, v in rivals.items()},
        by_stratum={k: _float(v) for k, v in strata.items()},
        by_seat={str(i): _float(diff(('seat', i))) for i in (0, 1)},
    )
    if primary:
        half = Z * sd / sqrt(len(ds))
        out['simultaneous_ci'] = [float(lift) - half, float(lift) + half]
    checks = dict(
        positive_seeds=all(d['score'] > 0 for d in seeds.values()),
        late_as_draw_positive=pooled['late_as_draw'] > 0,
    )
    if p == 'broad':
        checks.update(
            lift_2pp=lift >= Fraction(2, 100),
            positive_rivals=all(d['score'] > 0 for d in rivals.values()),
            positive_strata=all(d['score'] > 0 for d in strata.values()),
            late_cap=all(d['late_rate'] <= Fraction(5, 100) for d in strata.values()),
            timeout_cap=all(d['timeout_rate'] <= Fraction(1, 100) for d in strata.values()),
        )
    elif right == G:
        checks.update(lift_3pp=lift >= Fraction(3, 100))
    else:
        return out  # target G-B and R-B carry no gate
    if primary:
        checks.update(positive_lower=out['simultaneous_ci'][0] > 0)
    return dict(out, checks=checks, passed=all(checks.values()))


def _reattack(counts):
    # Records are always in attacker's perspective, including when the attacker
    # is seat 1. Improved defense means a reduction in attacker points.
    def effects(tag='all', attackers=R, defenders=G):
        def points(aa, dd):
            return mean(counts['target', a, r][tag].rates()['score'] for a in aa for r in dd)

        vs_r = points(attackers, BASE) - points(attackers, defenders)
        vs_b = points(BASE, BASE) - points(BASE, defenders)
        return dict(
            gain_vs_r=vs_r,
            gain_vs_b=vs_b,
            interaction=vs_r - vs_b,
            r_attack_lift_vs_g=points(attackers, defenders) - points(BASE, defenders),
        )

    per_g = {g: effects(defenders=(g,)) for g in G}
    return dict(
        **_float(effects()),
        by_g={k: _float(v) for k, v in per_g.items()},
        by_r={r: _float(effects(attackers=(r,))) for r in R},
        by_pair={r + '/' + g: _float(effects(attackers=(r,), defenders=(g,))) for r in R for g in G},
        by_attack_seat={str(i): _float(effects(('seat', i))) for i in (0, 1)},
        by_kit={s: _float(effects(('stratum', s))) for s in _strata('target')},
        by_map=[_float(effects(('map', m))) for m in MAPS],
        r_lift_3pp_vs_each_g=all(v['r_attack_lift_vs_g'] >= Fraction(3, 100) for v in per_g.values()),
    )


def score(rows):
    """Full panel, any order. Invalid or incomplete cohorts raise ValueError."""
    counts = _collect(rows)
    effects = {
        p: {
            'g_minus_b': _contrast(counts, p, G, BASE, primary=True),
            'r_minus_g': _contrast(counts, p, R, G, primary=True),
            'r_minus_b': _contrast(counts, p, R, BASE, primary=False),
        }
        for p in BLOCKS
    }
    broad, target = effects['broad'], effects['target']
    low, high = broad['r_minus_g']['simultaneous_ci']
    decisions = dict(
        replicate_g=broad['g_minus_b']['passed'],
        replicate_concentration=broad['r_minus_g']['passed'] and broad['r_minus_b']['passed'],
        target_stress=target['r_minus_g']['passed'],
        deprioritize_concentration=low > -0.02 and high < 0.02,
    )
    return dict(
        protocol='DC01',
        games=GAMES,
        worlds=12 * len(MAPS),
        units=len(MAPS),
        unit='map',
        bonferroni_z=Z,
        decisions=decisions,
        contrasts=effects,
        reattack=_reattack(counts),
        matchups={p: {a + '/' + r: _summary(p, counts[p, a, r]) for a, r in matchups(p)} for p in BLOCKS},
    )
