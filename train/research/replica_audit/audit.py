"""Read-only R02 reanalysis. No imports from runner, scorer, simulator or trainer."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PIN = 'fc90864d1e8a449a8cb60518a10f3d5a4399ae791fefab77289959f1cf0e4026'
BINDING = 'e99de62111b6ea5dd600cc2241bcfd09735240120898c93a9ea43728d94a3d3a'
RIVALS = ['close-brawl', 'magnet-pull', 'missile-curve']
METRICS = ['score', 'cutoff_draw', 'late', 'timeout']
BASE = 81452000


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fixtures():
    pool = json.loads((ROOT / 'league/train_pool_v5_h512.json').read_bytes())['members']
    kits = {name: next(m['loadouts']['kits'] for m in pool if m['name'] == f'v5-exp-{name}-w4-d9')
            for name in RIVALS}
    mix = [list(map(int, line.split('#')[0].split(','))) for line in
           (ROOT / 'native/data/lineups-human-mix.txt').read_text().splitlines() if line.split('#')[0].strip()]
    assert len(set(tuple(sorted(k)) for k in mix)) == len(mix) == 21
    allowed = sorted(set(range(2, 39)) - {12, 15})
    rng = np.random.default_rng(np.random.PCG64(BASE))
    stacks = defaultdict(list)

    def take(name, items):
        if not stacks[name]:
            stacks[name] = rng.permutation(len(items)).tolist()[::-1]
        return items[stacks[name].pop()]

    out = []
    for i, level in enumerate(rng.permutation(124).tolist()):
        for draw in (0, 1):
            j = (2*i + draw) % 21
            if j == 0:
                x, y = rng.permutation(21), rng.permutation(21)
                while any(x == y):
                    y = rng.permutation(21)
            seed = BASE + 4*i + 2*draw
            out.append(dict(seed=seed, level=level, draw=draw, track='generalist', opponent='generalist',
                            mine=rng.permutation(mix[x[j]]).tolist(), theirs=rng.permutation(mix[y[j]]).tolist()))
            rival = take('rivals', RIVALS)
            out.append(dict(seed=seed+1, level=level, draw=draw, track='stress', opponent=rival,
                            mine=rng.choice(allowed, 3).tolist(), theirs=take(rival, kits[rival])))
    assert Counter(f['opponent'] for f in out) == dict(zip(['generalist']+RIVALS, [248, 83, 82, 83]))
    assert all(len(k) == 3 and set(k) <= set(allowed) for f in out for k in (f['mine'], f['theirs']))
    return out


def read(path):
    # Do not touch the ledger or allocation if there is no complete, pinned receipt.
    done = json.loads((path/'done.json').read_bytes())
    assert 0 < done['cpu_seconds'] < 14400 and done['freeze'] == digest(path/'freeze.json')
    m = json.loads((path/'freeze.json').read_bytes())
    order, key_hash = m.pop('order'), m.pop('key')
    assert hashlib.sha256(json.dumps(m, sort_keys=True, separators=(',', ':')).encode()).hexdigest() == PIN
    assert m['binding'] == BINDING == digest(path/'rank.so')
    assert m['inputs']['numpy'] == np.__version__ and m['inputs']['python'] == sys.version
    for source, sha in m['inputs']['sha256'].items():
        assert digest(ROOT/source) == sha, source
    assert m['fixtures'] == fixtures()
    assert len(order) == len(set(order)) == 2976 and all(re.fullmatch('[0-9a-f]{32}', t) for t in order)
    assert done['records'] == digest(path/'games.jsonl') and key_hash == digest(path/'key.json')
    rows = [json.loads(line) for line in (path/'games.jsonl').read_bytes().splitlines()]
    assert [r['id'] for r in rows] == order
    key = json.loads((path/'key.json').read_bytes())
    assert set(order) == set(key)
    return done, check(m['fixtures'], rows, key)


def uniform(seed, decision, seat):
    # Reconstruct bytes by fields, independently of the runner's integer shifts.
    msg = seed.to_bytes(4, 'big') + decision.to_bytes(3, 'big') + bytes([64*seat])
    return hashlib.blake2s(msg, person=b'R02U-v1').digest()[0] % 4


def check_row(r, f, seat, arm):
    assert r['prefix_ok'] is True and r['delay'] == 0 and r['side'] == seat
    assert all(r[k] == f[k] for k in ('seed', 'level', 'opponent'))
    assert r['kits'][::1-2*seat] == [f['mine'], f['theirs']]
    assert re.fullmatch('[0-9a-f]{64}', r['history'])
    n, t = r['decisions'], r['ticks']
    assert 1 <= t <= 10800 and n == (t+3)//4 and r['flags'] == (7 if t == 10800 else 5)
    wins = [int(bool(x & 2)) for x in r['player_flags']]
    assert len(wins) == 2
    score2 = 1 if t == 10800 else 1 + wins[seat] - wins[1-seat]
    assert score2 == 2*r['score']
    assert 0 <= r['eligible'] <= n
    assert r['triggers'] == len(r['choices']) == (0 if arm == 'R' else r['eligible'])
    assert r['overrides'] == sum(k != 0 for _, k in r['choices'])
    last = -1
    for d, k in r['choices']:
        assert type(d) is type(k) is int and last < d < n and 0 <= k < 4
        assert arm != 'U' or k == uniform(f['seed'], d, seat)
        last = d
    forks, ends, steps = r['rollouts'], r['terminals'], r['steps']
    assert forks == 4*r['triggers'] and 0 <= ends <= forks and 6*forks - 5*ends <= steps <= 6*forks
    assert r['forward_rows'] == 2*(n + steps - ends) and r['rival_forwards'] == 2*n
    assert all(r[k] >= 0 for k in ('kills', 'deaths', 'overflow', 'shadow_overflow'))
    assert forks or not r['shadow_overflow']
    for k, limit in [('requested', n), ('activated', t)]:
        assert len(r[k]) == 3 and all(0 <= x <= limit for x in r[k])
    return np.array([score2, 1 if t >= 6960 else score2, 2*(t >= 6960), 2*(t == 10800)])


def common_prefix(trio):
    raw, d, u = (trio[a] for a in 'RDU')
    for r in (d, u):
        assert bool(r['eligible']) == bool(raw['eligible'])
        assert (r['history'] == raw['history']) == (r['overrides'] == 0)
        if not r['overrides']:
            for k in ('ticks', 'player_flags', 'eligible', 'requested', 'activated', 'kills', 'deaths', 'overflow'):
                assert r[k] == raw[k], k
    # On a shared trajectory, D and U see identical menus, each with four distinct tuples.
    for (i, a), (j, b) in zip(d['choices'], u['choices']):
        assert i == j
        if a != b:
            assert d['history'] != u['history']
            return 'D_raw' if not a else 'U_raw' if not b else 'both_nonraw'
    assert {k: v for k, v in d.items() if k != 'id'} == {k: v for k, v in u.items() if k != 'id'}
    return 'identical'


def check(panel, rows, key):
    assert len(rows) == 6*len(panel) == 2976
    cells, groups, first = {}, defaultdict(list), []
    for j in range(0, len(rows), 3):
        f, seat = panel[j//6], j//3 % 2
        trio = {key[r['id']]: r for r in rows[j:j+3]}
        assert set(trio) == set('RDU')
        for arm, r in trio.items():
            xy = (f['level'], f['draw'], f['track'], seat, arm)
            assert xy not in cells
            cells[xy] = check_row(r, f, seat, arm)
            groups[arm].append(r)
        first.append(common_prefix(trio))
    return panel, cells, groups, first


def summary(records):
    total = sum(r['decisions'] for r in records)
    return dict(games=len(records), wld=[sum(r['score'] == v for r in records) for v in (1, 0, .5)],
                timeout=sum(r['ticks'] == 10800 for r in records), late=sum(r['ticks'] >= 6960 for r in records),
                mean_ticks=np.mean([r['ticks'] for r in records]), median_ticks=np.median([r['ticks'] for r in records]),
                affected=sum(bool(r['overflow'] or r['shadow_overflow']) for r in records),
                indices=np.bincount([k for r in records for _, k in r['choices']], minlength=4).tolist(),
                activations_per_k=1000*sum(sum(r['activated']) for r in records)/total,
                **{k: np.sum([r[k] for r in records], axis=0).tolist() for k in
                   ('decisions', 'eligible', 'triggers', 'overrides', 'requested', 'activated', 'kills', 'deaths',
                    'overflow', 'shadow_overflow', 'steps', 'terminals')})


def report(panel, cells, groups, first):
    levels = list(dict.fromkeys(f['level'] for f in panel))
    assert sorted(levels) == list(range(124))
    draws = np.random.default_rng(np.random.PCG64(81452999)).integers(124, size=(10000, 124))
    weights = np.array([np.bincount(x, minlength=124) for x in draws])
    out = {}
    for label in ('all', 'generalist', 'stress'):
        subset = [f for f in panel if label == 'all' or label == f['track']]
        pos = [i for i in range(len(first)) if label == 'all' or panel[i//2]['track'] == label]
        arms = {a: [rs[i] for i in pos] for a, rs in groups.items()}
        effects = {}
        for a, b in ('DR', 'DU', 'UR'):
            # Integer twice-differences keyed by map, not an assumed array reshape.
            maps = defaultdict(list)
            for f in subset:
                for seat in (0, 1):
                    k = (f['level'], f['draw'], f['track'], seat)
                    maps[f['level']].append(cells[k+(a,)] - cells[k+(b,)])
            assert all(len(maps[m]) == len(pos)//124 for m in levels)
            sums = np.array([sum(maps[m]) for m in levels])
            bounds = np.percentile((weights @ sums)/(2*len(pos)), [2.5, 97.5], axis=0)
            point = sums.sum(axis=0)/(2*len(pos))
            e = effects[f'{a}-{b}'] = {k: dict(delta=point[j], ci95=bounds[:, j].tolist())
                                       for j, k in enumerate(METRICS)}
            diff = np.array([x['score'] - y['score'] for x, y in zip(arms[a], arms[b])])
            assert diff.mean() == point[0]
            e['better_equal_worse'] = [int(sum(np.sign(diff) == z)) for z in (1, 0, -1)]
            e['seat_delta'] = [diff[s::2].mean() for s in (0, 1)]
            e['adverse_overflow_delta'] = sum((0 if x['overflow'] or x['shadow_overflow'] else x['score']) -
                                              (1 if y['overflow'] or y['shadow_overflow'] else y['score'])
                                              for x, y in zip(arms[a], arms[b]))/len(pos)
            # Additive contributions using the FULL denominator. No conditional effects.
            tags = {'opponent': [r['opponent'] for r in arms[a]]}
            if a+b == 'DU':
                tags['first_split'] = [first[i] for i in pos]
            for name, values in tags.items():
                e[name] = {v: dict(n=values.count(v), contribution=diff[np.array(values) == v].sum()/len(pos))
                           for v in sorted(set(values))}
        out[label] = dict(arms={a: summary(rs) for a, rs in arms.items()}, effects=effects)
    primary = [out['all']['effects'][k] for k in ('D-R', 'D-U')]
    passed = all(e['score']['ci95'][0] > 0 and e['cutoff_draw']['delta'] > 0 for e in primary)
    clear = all(e['late']['ci95'][1] <= .05 and e['timeout']['delta'] <= .01 for e in primary)
    return dict(screen='replicated' if passed else 'not established', stall_guard='clear' if clear else 'caution', **out)


if __name__ == '__main__':
    if not __debug__ or len(sys.argv) != 2:
        raise SystemExit('usage: python -B audit.py COMPLETE_RUN (assertions required)')
    receipt, checked = read(Path(sys.argv[1]))
    print(json.dumps(dict(receipt=receipt, pin=PIN, **report(*checked)), allow_nan=False, indent=2))
