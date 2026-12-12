"""FM01: six paired units. Only score complete authenticated streams in dispatch order."""
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from math import sqrt
from statistics import mean, stdev

import numpy as np

from br_panel.score import FIELDS, T5
from defense.score import Tally
from mix_panel import fixture as f
from response.run import canonical, require

TAGS = ('primary', 'random', 'authored', 'seat0', 'seat1', *f.RIVALS, 'matched')
PAIRS = ('M-F', 'M-B', 'F-B')


def contrasts(tag):
    return PAIRS + (('G-B', 'M-G', 'F-G') if tag == 'matched' else ())


def _test(units, rivals):
    require(len(units) == 6 and set(rivals) == set(f.RIVALS), 'wrong test size')
    values = [u['score'] for u in units]
    avg, sd = float(mean(values)), stdev(values)
    half = T5 * sd / sqrt(6)
    positive = sum(d > 0 for d in values)
    recoded = mean(u['late_as_draw'] for u in units)
    checks = dict(lower=avg-half > 0, signs=positive >= 5, late_as_draw=recoded > 0)
    for b, v in rivals.items():
        checks[b+'_positive'] = v['score'] > 0
        checks[b+'_late'] = v['late_rate'] <= Fraction(5, 100)
        checks[b+'_timeout'] = v['timeout_rate'] <= Fraction(1, 100)
    return dict(mean=avg, sd=sd, lower95=avg-half, upper95=avg+half, positive=positive,
                late_as_draw=float(recoded), checks=checks, passes_checks=all(checks.values()))


def decision(increment, absolute):
    first = _test(*increment)
    second = _test(*absolute)
    second['descriptive_only'] = not first['passes_checks']
    small = second['upper95'] < .02
    return {'M-F': first, 'M-B': second, 'absolute_upper_below_margin': small,
            'review_mix': first['passes_checks'] and second['passes_checks'] and not small}


def assignments():
    """Rebuild IDs from role kits and shuffled map order, not from returned tasks."""
    worlds = set()
    for s in f.SEEDS:
        for i, kw in f.scenes(s):
            base = kw['seed_base']
            maps = list(range(124))
            np.random.default_rng(base ^ 0x5A5A5A5A).shuffle(maps)
            legs = []
            for j, (m, x, y) in enumerate(zip(maps, kw['a_kits'], kw['b_kits'], strict=True)):
                fid = sha256(canonical([m, base+j, x, y])).hexdigest()
                worlds.add(fid)
                legs.extend((m, side, fid) for side in (0, 1))
            for b in f.RIVALS:
                for arm in ('BFMG' if i in f.MATCHED else 'BFM'):
                    a = f.actors(s)[arm]
                    for m, side, fid in legs:
                        yield (s, i, a, b, m, side, fid), arm
    require(len(worlds) == 8928, 'world reuse')


def score(records):
    totals, opening = defaultdict(Tally), defaultdict(Tally)
    digest = sha256()
    n = 0
    for r, (assignment, arm) in zip(records, assignments(), strict=True):
        require(type(r) is dict and r.keys() == FIELDS, 'schema')
        s, i, a, b, m, side, fid = assignment
        require(all(type(r[k]) is int for k in ('seed', 'block', 'map', 'seat')) and
                tuple(r[k] for k in ('seed', 'block', 'pilot', 'rival', 'map', 'seat', 'fixture')) == assignment,
                'assignment')
        t, v = r['ticks'], r['score']
        require(type(t) is int and 1 <= t <= 10800 and type(v) in (int, float) and v in (0, .5, 1)
                and r['sudden_death'] is (t >= 6960) and r['timeout'] is (t == 10800)
                and (t != 10800 or v == .5), 'result')
        digest.update(canonical(r))
        n += 1
        if i in f.MATCHED:
            totals[s, 'matched', arm].add(r)
        if arm != 'G':
            for tag in ('primary', b, 'random' if i < 6 else 'authored', f'seat{side}'):
                totals[s, tag, arm].add(r)
            if t <= 600:
                opening[s, arm].add(r)
    require(n == f.GAMES == 119040, 'incomplete panel')

    def delta(s, tag, contrast):
        left, right = (totals[s, tag, arm].rates() for arm in contrast.split('-'))
        return {k: left[k]-right[k] for k in right}

    def floats(d):
        return {k: float(v) for k, v in d.items()}

    pooled = {}
    for tag in TAGS:
        pooled[tag] = {}
        for c in contrasts(tag):
            ds = [delta(s, tag, c) for s in f.SEEDS]
            pooled[tag][c] = {k: mean(d[k] for d in ds) for k in ds[0]}

    def inputs(c):
        return [delta(s, 'primary', c) for s in f.SEEDS], {b: pooled[b][c] for b in f.RIVALS}

    by_seed = {}
    for s in f.SEEDS:
        counts, early = {}, {}
        for tag in TAGS:
            expected = {'primary': 5952, 'matched': 1984}.get(tag, 2976)
            counts[tag] = {arm: totals[s, tag, arm].summary() for arm in ('BFMG' if tag == 'matched' else 'BFM')}
            require(all(x['games'] == expected for x in counts[tag].values()), 'unit counts')
        for arm in 'BFM':
            x = opening[s, arm]
            early[arm] = dict(starts=5952, wins=x.wins, losses=x.games-x.wins-x.draws, draws=x.draws)
        by_seed[str(s)] = dict(actors=f.actors(s), counts=counts, primary_through_600=early,
            differences={tag: {c: floats(delta(s, tag, c)) for c in contrasts(tag)} for tag in TAGS})
    return dict(protocol='FM01', games=n, worlds=8928, scored_sha256=digest.hexdigest(),
                decision=decision(inputs('M-F'), inputs('M-B')), by_seed=by_seed,
                differences={tag: {c: floats(d) for c, d in v.items()} for tag, v in pooled.items()})
