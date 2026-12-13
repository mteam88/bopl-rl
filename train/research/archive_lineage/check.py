"""Read-only replay checks. Compare fingerprints, not filenames or recorded winners."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys


def need(ok, label):
    if not ok:
        raise ValueError(label)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def unique(pairs):
    result = dict(pairs)
    need(len(pairs) == len(result), 'duplicate key')
    return result


def parse(blob):
    def invalid(_):
        raise ValueError('invalid constant')
    return json.loads(blob, object_pairs_hook=unique, parse_constant=invalid)


def replay_set(records):
    return sha(canonical(sorted(records)))


def snapshot(root, lengths):
    source = root/'games.jsonl'
    need(not source.is_symlink(), 'journal link')
    data = source.read_bytes()
    lines = data.splitlines(keepends=True)
    need(data.endswith(b'\n') and len(lines) >= max(lengths), 'short journal')
    sessions, names, records = set(), set(), {}
    counts, cuts = Counter(), {}
    for n, line in enumerate(lines, 1):
        row = parse(line)
        path = root/Path(row['replay']).name
        need(path.suffix == '.rep' and not path.is_symlink() and path.is_file() and path.name not in names,
             'invalid or repeated replay reference')
        names.add(path.name)
        raw = path.read_bytes()
        need(raw, 'empty replay')
        digest = sha(raw)
        need(digest == row['replay_sha256'] and digest not in records, 'replay hash mismatch or duplicate')
        need(type(row['failed']) is bool and isinstance(row['session'], str) and row['session'], 'journal flags')
        sessions.add(row['session'])
        players = row['players']
        need(type(players) is list and 2 <= len(players) <= 6 and all(type(p[k]) is bool for p in players
             for k in ('agent','keyboard')), 'seat flags')
        need(all(type(p['abilities']) is list and 1 <= len(p['abilities']) <= 3 and
                 all(type(a) is int for a in p['abilities']) for p in players), 'ability layout')
        roles = [[p['agent'], p['keyboard']] for p in players]
        records[digest] = sha(canonical([row['failed'], roles]))
        counts['players_'+str(len(players))] += 1
        counts['failed'] += row['failed']
        counts['keyboard_seats'] += sum(k for _,k in roles)
        counts['one_agent'] += sum(a for a,_ in roles) == 1
        if len(players) == 2 and not row['failed'] and any(not a and not k for a,k in roles):
            counts['duel_inputs'] += 1
            counts['duel_bot_2414'] += any(p['agent'] and sorted(p['abilities']) == [2,4,14] for p in players)
        if n in lengths or n == len(lines):
            cuts[str(n)] = dict(counts, sessions=len(sessions), journal_sha256=sha(b''.join(lines[:n])),
                                replay_set_sha256=replay_set(records))
    need(names == {p.name for p in root.glob('*.rep')}, 'unindexed top-level replay')
    need(data == source.read_bytes(), 'journal changed')
    return dict(cuts=cuts, records=records)


def local_files(roots):
    files = set()
    n = 0
    for root in roots:
        need(root.is_dir() and not root.is_symlink(), 'invalid local root')
        for path in root.rglob('*.rep'):
            need(path.is_file() and not path.is_symlink(), 'invalid local file')
            files.add(sha(path.read_bytes()))
            n += 1
    return n, files


def validate(report):
    need(type(report) is dict and set(report) == {'records','cuts'}, 'invalid snapshot')
    records, cuts = report['records'], report['cuts']
    def digest(v):
        return type(v) is str and bool(re.fullmatch('[0-9a-f]{64}', v))
    need(type(records) is dict and records and all(digest(k) and digest(v) for k,v in records.items()),
         'invalid replay fingerprints')
    need(type(cuts) is dict and str(len(records)) in cuts, 'invalid cut count')
    for length, cut in cuts.items():
        need(re.fullmatch('[1-9][0-9]*', length) and int(length) <= len(records) and type(cut) is dict,
             'invalid cut')
        n = int(length)
        keys = {'sessions','failed','one_agent','keyboard_seats','journal_sha256','replay_set_sha256'}
        sizes = {'players_'+str(i) for i in range(2,7)}
        need(keys <= cut.keys() <= keys | sizes | {'duel_inputs','duel_bot_2414'} and
             all(digest(v) if k.endswith('_sha256') else type(v) is int and v >= 0 for k,v in cut.items()),
             'invalid counters')
        need(sum(cut.get(k,0) for k in sizes) == n and 0 < cut['sessions'] <= n and
             max(cut['failed'],cut['one_agent']) <= n and
             cut.get('duel_bot_2414',0) <= cut.get('duel_inputs',0) <= cut.get('players_2',0), 'cut totals')
    need(cuts[str(len(records))]['replay_set_sha256'] == replay_set(records), 'invalid replay set')


def compare(remote, old, recent, inventory):
    for report in (remote,old,recent):
        validate(report)
    prior, extra, full = old['records'], recent['records'], remote['records']
    need(all(remote['cuts'].get(n) == cut for n,cut in old['cuts'].items()), 'archive is not a byte-identical prefix')
    need(not prior.keys() & extra.keys(), 'local archives overlap')
    def matches(subset):
        overlap = full.keys() & subset.keys()
        need(all(full[d] == subset[d] for d in overlap), 'role or failure flag conflict')
        return len(overlap)
    before = matches(prior)
    need(before == len(prior), 'missing prefix replays')
    files, digests = inventory
    need(prior.keys() | extra.keys() <= digests, 'local archive changed')
    remainder = full.keys()-prior.keys()-extra.keys()
    return dict(local_files=files, local_unique=len(digests), missing_locally=len(full.keys()-digests),
                missing_set_sha256=replay_set(full.keys()-digests), elsewhere_local=len(remainder & digests),
                mac=remote['cuts'], local_recent=recent['cuts'], prior_overlap=before,
                recent_overlap=matches(extra), outside_local_journals=len(remainder))


if __name__ == '__main__':
    if sys.argv[1:] == ['fingerprint']:
        # Stream to the local comparator, never publish the per-replay output.
        out = snapshot(Path('rl/human'), {559,788})
    else:
        need(sys.argv[1:] == ['compare'], 'expected fingerprint | compare')
        a = Path('native/artifacts/rl')
        roots = a/'human_reps', a/'human/20261211-204153'
        out = compare(parse(sys.stdin.buffer.read()), snapshot(roots[0]/'mac_human', {559,788}),
                      snapshot(roots[1], {14}), local_files(roots))
    print(canonical(out).decode(), end='')
