"""Offline, exhibition-outcome-blind eligibility arithmetic. Not identity verification."""
import argparse
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re


def need(ok, why):
    if not ok:
        raise ValueError(why)


def fields(row, names):
    need(type(row) is dict and row.keys() == set(names.split()), 'missing or extra fields: '+names)


def items(values):
    need(type(values) is list, 'expected list')
    return values


def key(value):
    need(type(value) is str and re.fullmatch(r'[A-Za-z0-9_-]{1,64}', value), 'bad opaque ID')
    return value


def day(value):
    need(type(value) is str and re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2}',value), 'expected ISO date')
    return date.fromisoformat(value)


def unique(pairs):
    obj = dict(pairs)
    need(len(obj) == len(pairs), 'duplicate JSON key')
    return obj


def audit(path, expected):
    path = Path(path)
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == expected, 'manifest digest')
    data = json.loads(raw, object_pairs_hook=unique)
    fields(data, 'as_of aliases identity_review exposure_review development training_pairs sources')
    end = day(data['as_of'])  # exclusive; count the previous 180 complete UTC dates
    need(end <= datetime.now(timezone.utc).date() and end.toordinal() > 180, 'future or invalid freeze')
    start = end - timedelta(days=180)
    checked = set()

    def evidence(h):
        need(type(h) is str and re.fullmatch('[0-9a-f]{64}', h), 'bad evidence digest')
        if h not in checked:
            src = path.parent/'evidence'/h
            need(not src.is_symlink() and src.is_file() and src.stat().st_size > 0
                 and sha256(src.read_bytes()).hexdigest() == h, 'missing or changed evidence')
            checked.add(h)

    evidence(data['identity_review'])
    evidence(data['exposure_review'])
    aliases = data['aliases']
    need(type(aliases) is dict and aliases, 'missing aliases')
    for alias, person in aliases.items():
        key(alias)
        key(person)
        need(aliases.get(person, person) == person, 'ambiguous alias chain')

    def resolve(alias):
        need(key(alias) in aliases, 'unresolved identity')
        return aliases[alias]

    excluded = {resolve(a) for a in items(data['development'])}
    for pair in items(data['training_pairs']):
        need(len(items(pair)) == 2 and resolve(pair[0]) != resolve(pair[1]), 'unresolved replay seats')
        excluded.update(map(resolve, pair))

    venues, logs, matches = set(), set(), set()
    support, finals, counts = defaultdict(list), set(), {}
    for src in items(data['sources']):
        fields(src, 'id kind mode status patch rules log through reviewed standings series final')
        venue = key(src['id'])
        ladder = src['kind'] == 'ladder'
        need(ladder or src['kind'] == 'bracket', 'wrong source')
        need(src['mode'] == 'standard-vanilla-singles' and src['status'] == ('snapshot' if ladder else 'completed'),
             'unsupported rules or incomplete source')
        need(type(src['patch']) is str and src['patch'].strip(), 'missing patch')
        through = day(src['through'])
        need(start <= through < end and through <= day(src['reviewed']) <= end, 'stale or future evidence')
        if ladder:
            need(through == end-timedelta(days=1) and src['final'] is None, 'ladder must cover full window')
        else:
            key(src['final'])
        evidence(src['rules'])
        evidence(src['log'])
        need(venue not in venues and src['log'] not in logs, 'duplicate source')
        venues.add(venue)
        logs.add(src['log'])
        standings = {}
        need(type(src['standings']) is dict, 'standings')
        for a, value in src['standings'].items():
            p = resolve(a)
            need(p not in standings and type(value) is int and (ladder or value > 0), 'duplicate or invalid rank')
            standings[p] = value
        played, wins, rivals = Counter(), Counter(), defaultdict(set)
        final = None
        for row in items(src['series']):
            fields(row, 'id date a b result')
            mid = key(row['id'])
            need(mid not in matches, 'duplicate series')
            matches.add(mid)
            d = day(row['date'])
            need(start <= d <= through, 'series out of window')
            a = resolve(row['a'])
            b = None if row['b'] is None else resolve(row['b'])
            outcome = row['result']
            need(a in standings and a != b and (b is None or b in standings), 'invalid match identity')
            need((outcome == 'bye') == (b is None), 'invalid bye')
            if outcome in ('bye','forfeit','void'):
                continue
            need(outcome in ('a','b','draw'), 'unresolved series')
            played.update((a,b))
            rivals[a].add(b)
            rivals[b].add(a)
            if outcome != 'draw':
                winner = a if outcome == 'a' else b
                wins[winner] += 1
                if mid == src['final']:
                    final = (winner, b if winner == a else a, d)
        if not ladder:
            need(final is not None and final[2] == through and standings[final[0]] == 1 and
                 standings[final[1]] == 2 and sum(v <= 2 for v in standings.values()) == 2,
                 'need a played, dated championship matching unique placements')
        # Inactive entries cannot enlarge the denominator. Never renumber official
        # bracket places upward; count ties at the least favourable occupied place.
        field = len(played)
        counts[venue] = field
        ranks = Counter(standings[q] for q in (played if ladder else standings))
        occupied, worst_place = 0, {}
        for value in sorted(ranks, reverse=ladder):
            need(ladder or value == occupied + 1, 'noncompetition placement')
            occupied += ranks[value]
            worst_place[value] = occupied
        for player in played:
            worst = worst_place[standings[player]]
            if ladder:
                passes = 10*worst <= field and played[player] >= 20 and len(rivals[player]) >= 8
            else:
                passes = field >= 16 and 4*worst <= field and wins[player] >= 2
            if passes:
                if not ladder and player in final[:2]:
                    finals.add(player)
                support[player].append(dict(source=venue, worst_rank=worst, series=played[player],
                                            wins=wins[player], opponents=len(rivals[player])))
    need(venues, 'no sources')
    candidates = {p:dict(finalist=p in finals, evidence=support[p]) for p in sorted(support.keys()-excluded)}
    return dict(manifest=expected, prior_days=180, as_of=data['as_of'], active_fields=counts,
                excluded_supported=len(excluded & support.keys()), candidates=candidates,
                finalist_count=sum(v['finalist'] for v in candidates.values()),
                status='arithmetic only; identity, completeness, independence and consent not verified')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument('manifest', type=Path)
    cli.add_argument('--sha256', required=True)
    args = cli.parse_args()
    try:
        print(json.dumps(audit(args.manifest,args.sha256), sort_keys=True, indent=2))
    except (ValueError, OSError, TypeError) as e:
        cli.error(str(e))
