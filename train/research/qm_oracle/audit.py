"""Independently reconstruct a *closed* QM01 receipt. Standard library, no replay."""
import argparse
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
from math import isclose, sqrt
from pathlib import Path
import re
import sys


@dataclass(frozen=True)
class Release:
    pin: str
    smoke_sha: str
    smoke_id: str
    scored_id: str


# Prospective release and invocations, recorded in STATUS.md before scoring closed.
RELEASE = Release('38ea062870d146d9ea20b7aba3299323e8e6709e0d21d93ab2ccb401363b080c',
                  'bc757897904041a52e3932833e54a2303d27c6f0085861d7bddb79fb16b2aa07',
                  'f452805e599c40cf90ab7672f2409a06', 'fc3fe08246e0477bb338d733e79f394e')
ASSIGNMENT = {'smoke': 'e9aa86ab7a5231e764c0d410cd20dd5186dfdc8fedd6ab7a363e28f76e077001',
              'score': 'f65f21f747f54e051bcbdd285128a13392b4743f2f0fd2896f1658f098c723d4'}
UNITS = (27579, 30518, 38969, 30381, 38067, 38683)
ABILITIES = [*range(2, 12), 13, 14, *range(16, 39)]
LIMIT = 'Simulator-only G vs B exact ordered mirrors; no promotion or human-strength inference.'


def require(ok, what):
    if not ok:
        raise ValueError(what)


def canonical(x):
    return (json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def digest(x):
    return sha256(canonical(x)).hexdigest()


def is_hash(x):
    return isinstance(x, str) and re.fullmatch('[a-f0-9]{64}', x) is not None


def read(path, expected=None):
    require(not path.is_symlink() and path.is_file(), f'not a regular file: {path}')
    raw = path.read_bytes()
    if expected is not None:
        require(sha256(raw).hexdigest() == expected, f'seal mismatch: {path}')
    obj = json.loads(raw)
    # Re-serialization also rejects duplicate keys and non-finite numbers.
    require(canonical(obj) == raw, f'noncanonical: {path}')
    return obj


def draw(prefix, n):
    for retry in range(100):
        value = int(sha256(f'QM01-q32-v1/{prefix}/{retry}'.encode()).hexdigest(), 16)
        if value < ((1 << 256) // n) * n:
            return value % n
    raise ValueError('draw exhausted')


def assignments():
    starts, fixtures = {0, *UNITS}, set()
    schedules = {}
    for phase in ('score', 'smoke'):
        rows = []
        for i, seed in enumerate(UNITS):
            for level in range(124) if phase == 'score' else (i,):
                prefix = f'{phase}/{seed}/{level}/'
                w, s = (draw(prefix + name, 1 << 32) for name in ('world', 'sampler'))
                packet = {x & 0x7fffffff for x in (w, s, 7*s, 7*s+1)}
                require(len(packet) == 4 and starts.isdisjoint(packet), 'seed reuse')
                starts.update(packet)
                kit = [ABILITIES[draw(prefix + f'slot/{j}', 35)] for j in range(3)]
                key = level, tuple(kit)
                if phase == 'score':
                    fixtures.add(key)
                else:
                    require(key not in fixtures, 'smoke reuse')
                for seat in range(2):
                    rows.append(dict(level=level, seed=seed, sampler=s, world=w,
                                     seat=seat, kits=[kit[:], kit[:]]))
        require(digest(rows) == ASSIGNMENT[phase], f'{phase} assignment digest')
        schedules[phase] = rows
    return schedules


def fields(obj, names, label):
    require(type(obj) is dict and set(obj) == set(names.split()), label)


def check_plan(plan, release, smoke):
    fields(plan, 'spec pin invocation smoke_sha256', 'plan shape')
    spec = plan['spec']
    require(plan['pin'] == digest(spec) == release.pin, 'spec pin')
    require(plan['invocation'] == (release.smoke_id if smoke else release.scored_id), 'invocation')
    require(plan['smoke_sha256'] == (None if smoke else release.smoke_sha), 'smoke reference')
    fields(spec, 'protocol inputs actors base_d0_metadata closure schedule smoke environment python numpy', 'spec shape')
    require(spec['protocol'] == 'QM01' and spec['schedule'] == ASSIGNMENT['score']
            and spec['smoke'] == ASSIGNMENT['smoke'], 'design')
    actors = spec['actors']
    require(type(actors) is dict and set(actors) == {'base', *map(str, UNITS)}, 'actors')
    require(all(type(pair) is list and len(pair) == 2 and all(map(is_hash, pair))
                for pair in actors.values()) and len({pair[0] for pair in actors.values()}) == 7,
            'weight identities')
    return {name: pair[0] for name, pair in actors.items()}


def triple(v):
    return type(v) is list and len(v) == 3 and all(type(x) is int and x >= 0 for x in v)


def validate(records, expected, actors, phase):
    require(type(records) is list and len(records) == len(expected), phase + ' incomplete')
    for i, (r, row) in enumerate(zip(records, expected, strict=True)):
        label = f'{phase}[{i}] '
        fields(r, 'row actors game events warnings', label + 'fields')
        require(canonical(r['row']) == canonical(row), label + 'assignment')
        ids = [actors['base']] * 2
        if phase != 'controls':
            ids[row['seat']] = actors[str(row['seed'])]
        require(r['actors'] == ids, label + 'actor order')
        g, warnings, events = r['game'], r['warnings'], r['events']
        fields(g, 'ticks sd_tick timeout won trace overflow_lines max_first_overflow', label + 'game')
        t, sd, won = g['ticks'], g['sd_tick'], g['won']
        require(type(t) is int and 1 <= t <= 10800 and g['timeout'] is (t == 10800), label + 'clock')
        require(sd is None or type(sd) is int and 0 <= sd <= t, label + 'sd_tick')
        require(type(won) is list and len(won) == 2 and all(type(x) is bool for x in won), label + 'won')
        require(is_hash(g['trace']), label + 'trace')
        require(type(warnings) is list and type(g['overflow_lines']) is int
                and g['overflow_lines'] == len(warnings) <= 2, label + 'warning count')
        for counts in warnings:
            require(triple(counts) and any(x > y for x, y in zip(counts, (48, 32, 24))), label + 'warning')
        maximum = max((x[0] for x in warnings), default=None)
        require(canonical(g['max_first_overflow']) == canonical(maximum), label + 'first overflow')
        require(type(events) is list and len(events) == 2, label + 'events')
        require(sum(map(bool, events)) <= len(warnings), label + 'missing actor warning')
        for history in events:
            require(type(history) is list and (not history or warnings), label + 'event history')
            start = 0
            for event in history:
                require(triple(event), label + 'event')
                tick, e, s = event
                require(start <= tick < t and not tick % 4 and e <= 48 and s <= 32 and e+s > 0,
                        label + 'decision event')
                start = tick + 4


def points2(r):
    g, seat = r['game'], r['row']['seat']
    if g['timeout']:
        return 1
    return 1 + int(g['won'][seat]) - int(g['won'][1-seat])


def tally(rows):
    n = len(rows)
    outcomes = Counter(points2(r) for r in rows)
    early = Counter(points2(r) for r in rows if r['game']['ticks'] <= 600)
    sd = [r for r in rows if r['game']['sd_tick'] is not None]
    late = [r for r in rows if r['game']['ticks'] >= 6960]
    warned = [r for r in rows if r['warnings']]
    score = 2*outcomes[2] + outcomes[1]

    def recode(group, replacement):
        return (score + sum(replacement - points2(r) for r in group)) / (2*n)

    return dict(games=n, wins=outcomes[2], losses=outcomes[0], draws=outcomes[1],
                through_600=dict(starts=n, wins=early[2], losses=early[0], draws=early[1]),
                sd_games=len(sd), cutoff_games=len(late), timeouts=sum(r['game']['timeout'] for r in rows),
                overflow_games=len(warned), overflow_lines=sum(len(r['warnings']) for r in warned),
                max_first_overflow=max((w[0] for r in warned for w in r['warnings']), default=None),
                points=score/(2*n), sd_draw=recode(sd, 1), cutoff_draw=recode(late, 1),
                overflow_loss=recode(warned, 0))


def reconstruct(rows):
    pooled = tally(rows)
    units, rates = [], []
    pairs = Counter()
    for seed in UNITS:
        subset = [r for r in rows if r['row']['seed'] == seed]
        by_map = Counter()
        for r in subset:
            by_map[r['row']['level']] += points2(r)
        require(len(subset) == 248 and len(by_map) == 124, 'unit coverage')
        pairs.update(by_map.values())
        rates.append(Fraction(sum(by_map.values()), 496))
        units.append(dict(seed=seed, **tally(subset)))
    seats = [dict(seat=s, **tally([r for r in rows if r['row']['seat'] == s])) for s in (0, 1)]
    mu = sum(rates)/6
    sd = sqrt(sum((x-mu)**2 for x in rates)/5)
    width = 2.570581835636305 * sd / sqrt(6)
    positive = sum(x > Fraction(1, 2) for x in rates)
    primary = dict(points=float(mu), unit_sd=sd, df=5, positive_units=positive,
                   lower95=float(mu)-width, upper95=float(mu)+width)
    checks = dict(lower95_positive=primary['lower95'] > .5, five_positive=positive >= 5,
                  sd_draw_positive=pooled['sd_draw'] > .5, cutoff_draw_positive=pooled['cutoff_draw'] > .5)
    return dict(pooled=pooled, units=units, seats=seats, pair_counts=[pairs[i] for i in range(5)],
                primary=primary, checks=checks, positive_signal=all(checks.values()), promotion=False, limit=LIMIT)


def match_summary(stored, rebuilt):
    # Only the primary floating-point moments can differ by rounding; the
    # published scorer uses binary floats, here the unit rates stay rational.
    require(type(stored) is dict and type(stored.get('primary')) is dict, 'summary shape')
    primary = stored['primary'].copy()
    for key in ('points', 'unit_sd', 'lower95', 'upper95'):
        x, y = primary.get(key), rebuilt['primary'][key]
        require(type(x) is float and isclose(x, y, abs_tol=1e-14, rel_tol=0), 'primary ' + key)
        primary[key] = y
    require(canonical(dict(stored, primary=primary)) == canonical(rebuilt), 'summary disagreement')


def disclose(rows):
    games = [r['game'] for r in rows]
    channels = {}
    for role, offset in [('G', 0), ('B', 1)]:
        histories = [r['events'][r['row']['seat'] ^ offset] for r in rows]
        events = [e for h in histories for e in h]
        channels[role] = dict(games_with_drops=sum(bool(h) for h in histories),
                              decisions_with_drops=len(events),
                              decisions_implied=sum((g['ticks']+3)//4 for g in games))
        for i, channel, cap in [(1, 'entities', 48), (2, 'slimes', 32)]:
            counts = [e[i] for e in events if e[i]]
            channels[role][channel] = dict(nonzero=len(counts), saturated=counts.count(cap),
                                           max_capped_drop=max(counts, default=0))
    return dict(distinct_traces=len({g['trace'] for g in games}),
                timeout_with_winner_bit=sum(g['timeout'] and any(g['won']) for g in games),
                both_true_non_timeout=sum(not g['timeout'] and all(g['won']) for g in games),
                both_false_non_timeout=sum(not g['timeout'] and not any(g['won']) for g in games),
                sd_only=sum(g['sd_tick'] is not None and g['ticks'] < 6960 for g in games),
                cutoff_only=sum(g['sd_tick'] is None and g['ticks'] >= 6960 for g in games),
                warned_without_channel_events=sum(bool(r['warnings']) and not any(r['events']) for r in rows),
                observed_channels=channels)


def audit(smoke_dir, scored_dir, receipt_sha, *, release=RELEASE):
    require(is_hash(receipt_sha), 'external receipt SHA-256 required')
    schedules = assignments()
    for directory in (smoke_dir, scored_dir):
        require(directory.is_dir() and not directory.is_symlink(), 'invalid reservation directory')
    smoke_plan = read(smoke_dir/'plan.json')
    actors = check_plan(smoke_plan, release, True)
    scoring_plan = read(scored_dir/'plan.json')
    check_plan(scoring_plan, release, False)
    smoke = read(smoke_dir/'receipt.json', release.smoke_sha)
    fields(smoke, 'plan pilot controls', 'smoke fields')
    require(canonical(smoke['plan']) == canonical(smoke_plan), 'smoke reservation')
    validate(smoke['pilot'], schedules['smoke'], actors, 'pilot')
    validate(smoke['controls'], schedules['smoke'][:2], actors, 'controls')
    a, b = smoke['controls']
    require(canonical(dict(a, row=b['row'])) == canonical(b) and points2(a)+points2(b) == 2,
            'B/B physical control')
    scored = read(scored_dir/'receipt.json', receipt_sha)
    fields(scored, 'plan pilot controls records summary', 'scored fields')
    require(canonical(scored['plan']) == canonical(scoring_plan), 'scored reservation')
    for key in ('pilot', 'controls'):
        require(canonical(scored[key]) == canonical(smoke[key]), 'repeated ' + key)
    rows = scored['records']
    validate(rows, schedules['score'], actors, 'score')
    rebuilt = reconstruct(rows)
    match_summary(scored['summary'], rebuilt)
    return dict(release_pin=release.pin, smoke_sha256=release.smoke_sha, receipt_sha256=receipt_sha,
                invocation=scoring_plan['invocation'], schedule_sha256=ASSIGNMENT, summary=rebuilt,
                disclosures=disclose(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('smoke_dir', type=Path)
    parser.add_argument('scored_dir', type=Path)
    parser.add_argument('--receipt-sha256', required=True)
    args = parser.parse_args()
    try:
        result = audit(args.smoke_dir, args.scored_dir, args.receipt_sha256)
    except (OSError, ValueError, RecursionError) as error:
        print('QM01 rejected:', error, file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
