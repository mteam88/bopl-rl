"""D01: score one complete, paired development panel. No inference or simulator import."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

SEEDS = tuple(41017 + 256*i for i in range(8))
RESPONDERS = ('r12881', 'r13137')
CONTROLS = ('s3', 'ordinary')
MAPS = range(124)
FIELDS = set('panel seed arm opp map block seat fixture score ticks timeout sudden_death'.split())
# scipy.stats.t.ppf(.95, n-1) for the two fixed cluster counts. No SciPy needed at runtime.
T95 = {8: 1.8945786050900062, 124: 1.6573363970486297}


@dataclass
class Tally:
    games: int = 0
    wins: int = 0
    draws: int = 0
    timeouts: int = 0
    late: int = 0
    early_half_points: int = 0
    ticks: int = 0

    def add(self, r):
        self.games += 1
        self.wins += r['score'] == 1
        self.draws += r['score'] == .5
        self.timeouts += r['timeout']
        self.late += r['sudden_death']
        self.early_half_points += 0 if r['sudden_death'] else int(2*r['score'])
        self.ticks += r['ticks']

    def rates(self):
        # Exact paired means: even a tiny positive rounding error could pass a strict sign gate.
        return dict(score=Fraction(2*self.wins + self.draws, 2*self.games),
                    late_as_draw=Fraction(self.early_half_points + self.late, 2*self.games),
                    late_rate=Fraction(self.late, self.games), timeout_rate=Fraction(self.timeouts, self.games))

    def summary(self):
        return dict(games=self.games, wins=self.wins, draws=self.draws,
                    losses=self.games-self.wins-self.draws, timeouts=self.timeouts,
                    late=self.late, mean_ticks=self.ticks/self.games,
                    **{k: float(v) for k, v in self.rates().items()})


def _collect(mode, rows):
    if mode == 'gate':
        panels, seeds, arms, opponents, blocks = ('gate',), (0,), (*RESPONDERS, 'base'), range(1), range(16)
    elif mode == 'eval':
        panels, seeds, arms, opponents, blocks = ('target', 'broad'), SEEDS, ('w4', *CONTROLS, 'base'), range(2), range(4)
    else:
        raise ValueError('mode must be gate or eval')
    expected = len(panels)*len(seeds)*len(opponents)*len(MAPS)*len(blocks)
    full = (1 << (2*len(arms))) - 1  # each fixture needs all arms × both seats
    masks, by_id = {}, {}
    totals, by_opp, by_unit = defaultdict(Tally), defaultdict(Tally), defaultdict(Tally)
    for line, r in enumerate(rows, 1):
        if not isinstance(r, dict) or r.keys() != FIELDS:
            raise ValueError(f'row {line}: unexpected schema')
        p, a, fixture = r['panel'], r['arm'], r['fixture']
        if not (p in panels and a in arms and isinstance(fixture, str) and fixture.strip()
                and all(type(r[k]) is int and r[k] in allowed for k, allowed in (
                    ('seed', seeds), ('opp', opponents), ('map', MAPS), ('block', blocks), ('seat', (0, 1))))):
            raise ValueError(f'row {line}: invalid schedule')
        t, points = r['ticks'], r['score']
        if not (type(t) is int and 1 <= t <= 10800 and type(points) in (float, int) and points in (0, .5, 1)
                and r['sudden_death'] is (t >= 6960) and r['timeout'] is (t == 10800)
                and (not r['timeout'] or points == .5)):
            raise ValueError(f'row {line}: invalid result')
        key = p, r['seed'], r['opp'], r['map'], r['block']
        if by_id.setdefault(fixture, key) != key:
            raise ValueError(f'row {line}: fixture reused between scenarios')
        bit = 1 << (2*arms.index(a) + r['seat'])
        if masks.get(key, 0) & bit:
            raise ValueError(f'row {line}: duplicate arm/seat')
        masks[key] = masks.get(key, 0) | bit
        unit = r['map'] if mode == 'gate' else r['seed']
        totals[p, a].add(r)
        by_opp[p, a, r['opp']].add(r)
        by_unit[p, a, unit].add(r)
    if len(masks) != expected or any(m != full for m in masks.values()):
        raise ValueError('incomplete panel')
    if len(by_id) != expected:
        raise ValueError('fixture mismatch within scenario')
    return totals, by_opp, by_unit


def _interval(deltas):
    n = len(deltas)
    d, sd = float(mean(deltas)), stdev(deltas)
    half = T95[n]*sd/sqrt(n)
    # Each endpoint is a one-sided 95% bound, not a two-sided 95% interval.
    return dict(delta=d, sd=sd, lower95=d-half, upper95=d+half, paired_deltas=list(map(float, deltas)))


def _contrast(units, cells, panel, treatment, control):
    diffs = defaultdict(list)
    for u in units:
        base = cells[panel, control, u].rates()
        tested = [cells[panel, arm, u].rates() for arm in treatment]
        for metric, value in base.items():
            diffs[metric].append(mean(t[metric] for t in tested) - value)
    result = {metric: _interval(ds) for metric, ds in diffs.items()}
    if panel == 'target':
        # Exact one-sided sign-flip sensitivity under paired exchangeability about zero.
        xs = diffs['score']
        result['score']['sign_flip_p'] = sum(
            sum(x*s for x, s in zip(xs, signs)) >= sum(xs)
            for signs in product((-1, 1), repeat=len(xs))) / 2**len(xs)
    return result


def score(mode, rows):
    totals, by_opp, by_unit = _collect(mode, rows)
    units = MAPS if mode == 'gate' else SEEDS
    checks, comparisons, panels = {}, {}, {}
    for (p, a), tally in sorted(totals.items()):
        panels.setdefault(p, {})[a] = dict(**tally.summary(), opponents={
            str(i): by_opp[p, a, i].summary() for i in range(1 if mode == 'gate' else 2)})
    if mode == 'gate':
        gate = panels['gate']
        c = _contrast(units, by_unit, 'gate', RESPONDERS, 'base')
        comparisons['responders_minus_base'] = c
        checks.update(lift_3pp=c['score']['delta'] >= .03, positive_lower=c['score']['lower95'] > 0,
                      both_positive=all(gate[r]['score'] > gate['base']['score'] for r in RESPONDERS),
                      late_as_draw_positive=c['late_as_draw']['delta'] > 0)
    else:
        for control in (*CONTROLS, 'base'):
            for p in ('target', 'broad'):
                name = f'{p}_w4_minus_{control}'
                c = _contrast(units, by_unit, p, ('w4',), control)
                comparisons[name] = c
                if control == 'base':
                    checks[name+'_diagnostic'] = (c['score']['delta'] > 0 if p == 'target'
                                                  else c['score']['delta'] >= -.02)
                    continue
                checks[name+'_late'] = c['late_rate']['upper95'] < .05
                checks[name+'_timeout'] = c['timeout_rate']['upper95'] < .01
                if p == 'target':
                    checks[name+'_lift_3pp'] = c['score']['delta'] >= .03
                    checks[name+'_positive_lower'] = c['score']['lower95'] > 0
                    checks[name+'_late_as_draw_positive'] = c['late_as_draw']['delta'] > 0
                    checks[name+'_both_positive'] = all(
                        panels[p]['w4']['opponents'][i]['score'] > panels[p][control]['opponents'][i]['score']
                        for i in ('0', '1'))
                else:
                    checks[name+'_noninferior'] = c['score']['lower95'] > -.02
    return dict(protocol='D01', mode=mode, games=sum(t.games for t in totals.values()),
                unit='map' if mode == 'gate' else 'training_seed', unit_order=list(units),
                panels=panels, contrasts=comparisons, checks=checks, advance=all(checks.values()))


def load(mode, path):
    digest = sha256()

    def unique(fields):
        obj = dict(fields)
        if len(obj) != len(fields):
            raise ValueError('duplicate JSON field')
        return obj

    def rows():
        with Path(path).open('rb') as f:
            for line in f:
                digest.update(line)
                yield json.loads(line, object_pairs_hook=unique)
    return dict(score(mode, rows()), sha256=digest.hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('gate', 'eval'))
    parser.add_argument('file', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    text = json.dumps(load(args.mode, args.file), indent=2, sort_keys=True, allow_nan=False)
    if args.out:
        with args.out.open('x') as f:
            print(text, file=f)
    else:
        print(text)
