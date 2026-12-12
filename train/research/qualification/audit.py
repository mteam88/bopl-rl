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


def audit(path, expected, *, historical=False):
    path = Path(path)
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == expected, 'manifest digest')
    data = json.loads(raw, object_pairs_hook=unique)
    fields(data, 'as_of aliases identity_review exposure_review development training_rosters sources')
    end = day(data['as_of'])  # exclusive; count the previous 180 complete UTC dates
    age = (datetime.now(timezone.utc).date() - end).days
    need(age >= 0 and end.toordinal() > 180, 'future or invalid freeze')
    need(age == 0 or historical is True, 'stale freeze: use --historical for retrospective audit only')
    start = end - timedelta(days=180)
    checked = set()

    def evidence(h, *, read=False):
        need(type(h) is str and re.fullmatch('[0-9a-f]{64}', h), 'bad evidence digest')
        if read or h not in checked:
            src = path.parent/'evidence'/h
            need(not src.is_symlink() and src.is_file(), 'missing evidence')
            blob = src.read_bytes()
            need(blob and sha256(blob).hexdigest() == h, 'missing or changed evidence')
            checked.add(h)
            if read:
                return blob

    def record(h, schema):
        obj = json.loads(evidence(h,read=True), object_pairs_hook=unique)
        fields(obj, schema)
        return obj

    reviews = {data['identity_review'], data['exposure_review']}
    need(len(reviews) == 2, 'distinct identity and exposure reviews required')
    aliases = data['aliases']
    need(type(aliases) is dict and aliases, 'missing aliases')
    for alias, person in aliases.items():
        key(alias)
        key(person)
        need(aliases.get(person, person) == person, 'ambiguous alias chain')

    tokens = set(aliases) | set(aliases.values())
    folded = {x.lower() for x in tokens}
    need('bot' not in folded and len(folded) == len(tokens), 'reserved or case-ambiguous identity')
    identity = record(data['identity_review'], 'as_of aliases review')
    need(identity['as_of'] == data['as_of'] and identity['aliases'] == aliases, 'stale or inconsistent identity review')
    evidence(identity['review'])
    reviews.add(identity['review'])

    def resolve(alias):
        need(key(alias) in aliases, 'unresolved identity')
        return aliases[alias]

    def human(a):
        need(a is not None, 'unresolved exposure: cannot establish a holdout')
        return resolve(a)

    dev = {human(a) for a in items(data['development'])}
    need(dev, 'missing known development participants')
    trained, bots, seats = set(), 0, 0
    canonical_seats = {}
    rosters = data['training_rosters']
    need(type(rosters) is dict, 'expected replay digest to seats')
    for digest, roster in rosters.items():
        need(re.fullmatch('[0-9a-f]{64}', digest), 'bad replay digest')
        need(2 <= len(items(roster)) <= 4, 'incomplete replay roster')
        people = [human(a) for a in roster if a != '@bot']
        need(len(people) == len(set(people)), 'unresolved replay seats')
        canonical_seats[digest] = [resolve(a) if a != '@bot' else a for a in roster]
        trained.update(people)
        seats += len(people)
        bots += len(roster) - len(people)
    # Separate reviewed inventory: no silently dropping a replay or its last
    # seat during normalization. No raw replay data needed to run this check.
    inventory = record(data['exposure_review'], 'as_of development_people replay_seats review training_index')
    need(inventory['as_of'] == data['as_of'], 'stale exposure review')
    evidence(inventory['review'])
    reviews.add(inventory['review'])
    index = record(inventory['training_index'], 'as_of replay_players all_bot')
    reviews.add(inventory['training_index'])
    need(len(reviews) == 5, 'distinct review records required')
    need(index['as_of'] == data['as_of'], 'stale training index')
    need(sorted(dev) == inventory['development_people'], 'development inventory mismatch')
    need(canonical_seats == inventory['replay_seats'], 'training inventory mismatch')
    # The training-side index is a third source. All-bot rows still require
    # an explicit seat count, never infer nonhuman from missing coverage.
    indexed = index['replay_players']
    need(type(indexed) is dict and indexed.keys() == rosters.keys() and
         all(type(n) is int and n == len(rosters[h]) for h,n in indexed.items()), 'training index mismatch')
    all_bot = sorted(h for h,v in rosters.items() if set(v) == {'@bot'})
    need(index['all_bot'] == all_bot, 'unverified all-bot classification')
    excluded = dev | trained

    venues, logs, matches = set(), set(), set()
    rules, methods, listed, orders = set(), set(), set(), set()
    support, finals, counts = defaultdict(list), set(), {}
    for src in items(data['sources']):
        need(type(src) is dict and 'kind' in src, 'source')
        ladder = src['kind'] == 'ladder'
        board = 'ratings_higher_better' if ladder else 'places'
        fields(src, 'id kind mode status patch rules log through reviewed series final '+board+
               (' method snapshot_order' if ladder else ' starts'))
        venue = key(src['id'])
        need(venue not in venues, 'duplicate source')
        need(ladder or src['kind'] == 'bracket', 'wrong source')
        need(src['mode'] == 'standard-vanilla-singles' and src['status'] == ('snapshot' if ladder else 'completed'),
             'unsupported rules or incomplete source')
        need(type(src['patch']) is str and src['patch'].strip(), 'missing patch')
        through = day(src['through'])
        need(start <= through < end and through < day(src['reviewed']) <= end, 'stale or future evidence')
        first = start if ladder else day(src['starts'])
        need(start <= first <= through, 'event outside window')
        if ladder:
            need(through == end-timedelta(days=1) and src['final'] is None, 'ladder must cover full window')
            evidence(src['method'])
            need(src['method'] != src['rules'], 'separate rating method required')
            methods.add(src['method'])
            snapshot = record(src['snapshot_order'], 'source through aliases')
            need(snapshot['source'] == venue and snapshot['through'] == src['through'], 'wrong snapshot source or date')
            orders.add(src['snapshot_order'])
        else:
            key(src['final'])
        evidence(src['rules'])
        evidence(src['log'])
        need(src['log'] not in logs, 'duplicate source')
        venues.add(venue)
        logs.add(src['log'])
        rules.add(src['rules'])
        need(not (logs & (rules | methods) or rules & methods or orders & (logs | rules | methods)
                  or reviews & (logs | rules | methods | orders)), 'evidence roles overlap')
        standings = {}
        need(type(src[board]) is dict and src[board], 'empty standings')
        for a, value in src[board].items():
            p = resolve(a)
            need(p not in standings and type(value) is int and (ladder or value > 0), 'duplicate or invalid rank')
            standings[p] = value
        if ladder:
            # Transcribe the published order independently of the rating column.
            order = [key(a) for a in items(snapshot['aliases'])]
            need(len(order) == len(standings) and set(order) == src[board].keys() and
                 [src[board][a] for a in order] == sorted(standings.values(), reverse=True),
                 'rating direction or snapshot coverage')
        listed.update(standings)
        played, wins, losses, rivals = Counter(), Counter(), Counter(), defaultdict(set)
        final = None
        for row in items(src['series']):
            fields(row, 'id date a b result')
            mid = key(row['id'])
            need(mid not in matches, 'duplicate series')
            matches.add(mid)
            d = day(row['date'])
            need(first <= d <= through, 'series out of window or event')
            a = resolve(row['a'])
            b = None if row['b'] is None else resolve(row['b'])
            need(row['a'] in src[board] and (b is None or row['b'] in src[board]),
                 'series must use exact ranked accounts')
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
                losses[b if winner == a else a] += 1
                if mid == src['final']:
                    final = (winner, b if winner == a else a, d)
        if not ladder:
            need(final is not None and final[2] == through and standings[final[0]] == 1 and
                 standings[final[1]] == 2 and sum(v <= 2 for v in standings.values()) == 2,
                 'need a played, dated championship matching unique placements')
        # Inactive entries occupy places but cannot enlarge the denominator.
        active = {p for p in played if not ladder or (played[p] >= 20 and len(rivals[p]) >= 8)}
        field = len(active)
        counts[venue] = field
        ranks = Counter(standings.values())
        occupied, worst_place = 0, {}
        for value in sorted(ranks, reverse=ladder):
            need(ladder or value == occupied + 1, 'noncompetition placement')
            occupied += ranks[value]
            worst_place[value] = occupied
        for player in active:
            worst = worst_place[standings[player]]
            if ladder:
                passes = 10*worst <= field and wins[player] >= max(2, losses[player])
            else:
                passes = field >= 16 and 4*worst <= field and wins[player] >= 2
            if passes:
                if not ladder and player in final[:2]:
                    finals.add(player)
                support[player].append(dict(source=venue, worst_rank=worst, series=played[player],
                                            wins=wins[player], losses=losses[player], opponents=len(rivals[player])))
    need(venues, 'no sources')
    candidates = {p:dict(finalist=p in finals, evidence=support[p]) for p in sorted(support.keys()-excluded)}
    result = dict(manifest=expected, prior_days=180, as_of=data['as_of'], as_of_age_days=age,
                historical_only=historical, active_fields=counts,
                exposure=dict(development_people=len(dev), training_people=len(trained),
                              training_rosters=len(rosters), all_bot_replays=len(all_bot),
                              human_seats=seats, bot_seats=bots,
                              excluded_people=len(excluded), absent_from_sources=len(excluded-listed)),
                excluded_supported=len(excluded & support.keys()), candidates=candidates,
                finalist_count=sum(v['finalist'] for v in candidates.values()),
                status='arithmetic only; identity, completeness, independence and consent not verified')
    if historical:
        result['historical_candidates'] = result.pop('candidates')
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument('manifest', type=Path)
    cli.add_argument('--sha256', required=True)
    cli.add_argument('--historical', action='store_true', help='retrospective only, never for invitations')
    args = cli.parse_args()
    try:
        print(json.dumps(audit(args.manifest,args.sha256,historical=args.historical), sort_keys=True, indent=2))
    except (ValueError, OSError, TypeError, RecursionError) as e:
        cli.error(str(e))
