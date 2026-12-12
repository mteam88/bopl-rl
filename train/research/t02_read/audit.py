"""Independent readback of the two closed, privileged tactical experiments.

No native, runner or scorer imports. Use the CPU-only command in RESULTS.md.
"""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import statistics

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT / 'native/artifacts/rl'
PINS = ['efbb88f2a558e5ccb8c02bde374ee943cae9b643fd463f5388b57485adef870d',
        'c530d796575357a91888eb0c313dd8461b86d483045c67f29c03d91134f12c66']
BASES = [82461000, 82561000]
CLOSE = ['fb99d45232a0741b113bf76dcbeb26ba21bb2765b459f6ade830b9bf3c289c87',
         '0e931109c238e352b0e1e5ee08e2f73f8865885398f99b45de50446c7d31cfad']
ORDERS = list(itertools.permutations([1, 2, 3]))


def rng(key):
    return np.random.Generator(np.random.PCG64(key))


def checked(path, sha):
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == sha, path
    return data


def deals(base, n):
    # Reproduce the X01 schedule independently; no X01 outcomes or imported code.
    mix = []
    for line in (ROOT / 'native/data/lineups-human-mix.txt').read_text().splitlines():
        text = line.split('#')[0].strip()
        if text:
            mix.append(list(map(int, text.split(','))))
    members = json.loads((ROOT / 'league/train_pool_v5_h512.json').read_bytes())['members']
    specialists = 'blink-plat bow-zoning close-brawl drill-pin kickoff-blitz magnet-pull shrink-eat'.split()
    kits = {row['name']: row['loadouts']['kits'] for row in members if row['name'].endswith('-w5-d9')}
    assert len(mix) == 21
    concrete = sorted(set(range(2, 39)) - {12, 15})
    r, p = rng(base), rng([81562177, int(base == 81564000)])
    for i, level in enumerate(r.permutation(124).tolist()[:n]):
        if not i % 21:
            regular = iter(r.permutation(21))
        kit = mix[next(regular)]
        seed = base + 2*i
        yield dict(seed=seed, policy=int(p.integers(1, 2**32)), level=level, opponent='generalist',
                   track='generalist', mine=r.permutation(kit).tolist(), theirs=r.permutation(kit).tolist())
        if not i % 7:
            stress = iter(r.permutation(7))
        rival = specialists[next(stress)]
        options = kits[f'v5-exp-{rival}-w5-d9']
        yield dict(seed=seed+1, policy=int(p.integers(1, 2**32)), level=level, opponent=rival,
                   track='stress', mine=r.choice(concrete, 3).tolist(), theirs=options[r.integers(len(options))])


def schedules():
    seen = list(deals(81563000, 32)) + list(deals(81564000, 124))
    for trial, start in enumerate(BASES):
        accepted, fs = [], []
        key = lambda f: (f['level'], f['opponent'], tuple(f['mine']), tuple(f['theirs']))
        used = set(map(key, seen))
        p = rng([start, 100])
        for base in range(start, start+23000, 1000):
            block = list(deals(base, 124))
            keys = set(map(key, block))
            assert len(keys) == 248
            if trial and keys.intersection(used):
                continue
            accepted.append(base)
            used.update(keys)
            for f in block:
                f['policy'] = int(p.integers(1, 2**32))
                fs.append(f)
            if len(accepted) == 4:
                break
        if trial:
            assert accepted == [82561000, 82564000, 82568000, 82583000]
        seen += fs
        for field in ('policy', 'seed'):
            assert len({f[field] for f in seen}) == len(seen)
        assert len(fs) == 992
        yield fs


def half(r):
    if r['flags'] & 2:
        return 1
    a, b = [int(bool(v & 2)) for v in r['players']]
    return 1 + (a-b)*(1-2*r['side'])


def changes(r):
    return [entry for entry in r['losses'] if entry[2]]


def validate(g, f, side, base):
    assert sorted(g) == ['R', 'T', 'U']
    tape = rng([base, f['policy'], side, 917]).integers(6, size=2700)
    for arm, row in g.items():
        assert (row['seed'], row['level'], row['side']) == (f['seed'], f['level'], side)
        assert row['kits'][side] == f['mine'] and row['kits'][1-side] == f['theirs'] and len(row['kits']) == 2
        n, ticks, sd = row['decisions'], row['ticks'], row['sd']
        assert len(row['players']) == 2 and 0 < ticks <= 10800 and 4*(n-1) < ticks <= 4*n
        assert row['flags'] == (7 if ticks == 10800 else 5) and 0 <= sd <= ticks and (sd == ticks or sd % 4 == 0)
        assert row['overflow'] >= 0 and re.fullmatch('[0-9a-f]{64}', row['history'])
        losses = row['losses']
        assert arm != 'R' or not losses
        count = 0 if arm == 'R' else n + 3*len(losses)
        assert row['branches'] == count and count <= row['fork_ticks'] <= 24*count
        prev = -1
        for i, scores, pick in losses:
            assert prev < i < n and len(scores) == 4 and scores[0] == -1 and set(scores) <= {-1, 0, 1}
            prev = i
            order = ORDERS[tape[i]]
            expected = 0
            if max(scores) >= 0:
                expected = next(j for j in order if arm == 'U' or scores[j] == max(scores))
            assert pick == expected
    t, u = g['T'], g['U']
    if not changes(t):
        assert all(t[k] == g['R'][k] for k in ('ticks', 'sd', 'history', 'players', 'flags', 'overflow'))
    for a, b in itertools.zip_longest(t['losses'], u['losses']):
        assert a and b and a[:2] == b[:2]
        if a[2] != b[2]:
            break
    else:
        assert t == u


def summarize(rows, samples):
    totals, values = {}, {}
    for arm in 'RTU':
        games = [g[arm] for g in rows]
        score = [half(r) for r in games]
        ticks = [r['ticks'] for r in games]
        late = [t >= 6960 for t in ticks]
        sd = [bool(r['sd']) for r in games]
        timeout = [t == 10800 for t in ticks]
        n = len(rows)
        picks = [changes(r) for r in games]
        totals[arm] = dict(games=n, wld=[score.count(j) for j in (2, 0, 1)], score=sum(score)/(2*n),
                           timeout=sum(timeout), sudden=sum(sd), late=sum(late), mean_ticks=sum(ticks)/n,
                           median_ticks=statistics.median(ticks), overrides=sum(map(len, picks)),
                           flat_overrides=sum(a == b == c for game in picks for _, (_, a, b, c), _ in game),
                           games_changed=sum(map(bool, picks)), raw_losses=sum(len(r['losses']) for r in games),
                           **{k: sum(r[k] for r in games) for k in ('branches', 'decisions', 'overflow', 'fork_ticks')})
        values[arm] = dict(score=score, ticks=ticks, late=late, sd=sd, timeout=timeout,
                           late_draw=[1 if l else s for l, s in zip(late, score)],
                           sd_draw=[1 if l else s for l, s in zip(sd, score)])
    effects = {}
    for pair in ('T-R', 'T-U', 'U-R'):
        effects[pair] = {}
        for name, va in values[pair[0]].items():
            d = [int(a)-int(b) for a, b in zip(va, values[pair[2]][name])]
            unit = 2 if name in ('score', 'late_draw', 'sd_draw') else 1
            sums = np.zeros(124, dtype=np.int32)
            for g, delta in zip(rows, d):
                sums[g['R']['level']] += delta
            boots = sums[samples].sum(axis=1) / (n*unit)
            result = dict(delta=sum(d)/(n*unit), ci95=np.percentile(boots, [2.5, 97.5]).tolist())
            if name == 'score':
                result.update(better=sum(v > 0 for v in d), worse=sum(v < 0 for v in d),
                              seat_deltas=[sum(d[j::2])/n for j in range(2)])
            effects[pair][name] = result
    return dict(arms=totals, effects=effects)


def gate(report):
    effects = report['all']['effects']
    primary = effects['T-R']
    first = primary['score']['ci95'][0] > 0
    checks = dict(positive=first, rank=first and effects['T-U']['score']['ci95'][0] > 0,
                  tracks=min(report[t]['effects']['T-R']['score']['delta'] for t in ('generalist', 'stress')) > 0,
                  late=min(primary[s]['delta'] for s in ('sd_draw', 'late_draw')) > 0,
                  timeout=primary['timeout']['delta'] <= .01)
    return dict(checks=checks, replicate=all(checks.values()))


def timing(receipt, arms):
    for a, row in arms.items():
        full = receipt['latency'][a]
        assert full['n'] == row['decisions']
        buckets = [full]
        if a != 'R':
            trigger, ordinary = receipt['triggered'][a], receipt['ordinary'][a]
            assert trigger['n'] == row['raw_losses']
            assert all(trigger[k] + ordinary[k] == full[k] for k in ('n', 'over_16667us'))
            buckets += [trigger, ordinary]
        for b in buckets:
            assert 0 <= b['over_16667us'] <= b['n']
            p = b['percentiles_us_floor_capped']
            assert len(p) == 4 and sorted(p) == p and 0 <= min(p) <= max(p) <= 100000


def read(trial, fixtures, verifier):
    path = ART / f'tactical0{trial+1}'
    receipt = json.loads(checked(path / 'receipt.json', CLOSE[trial]))
    assert receipt['pin'] == receipt['inputs'] == PINS[trial]
    config = json.loads(checked(path / 'inputs.json', PINS[trial]))
    assert 0 < receipt['cpu'] < config['cap'] == 12600 and config['fixtures'] == fixtures
    for name, digest in config['sha256'].items():
        checked(ROOT / name, digest)
    if trial:
        assert config['parent'] == PINS[0] and config['base'] == BASES[1]
        for name, digest in config['sources'].items():
            checked(HERE.parent / 'tactical_replica' / name, digest)
    games = list(map(json.loads, checked(path / 'games.jsonl', receipt['games']).splitlines()))
    assert len(games) == 1984
    for i, g in enumerate(games):
        validate(g, fixtures[i//2], i % 2, BASES[trial])
    report = {}
    samples = rng(BASES[trial]+9999).integers(124, size=(20000, 124))
    for track in ('all', 'generalist', 'stress'):
        rows = [g for i, g in enumerate(games) if track == 'all' or fixtures[i//2]['track'] == track]
        assert len(rows) == (1984 if track == 'all' else 992)
        report[track] = summarize(rows, samples)
    report['gate'] = gate(report)
    timing(receipt, report['all']['arms'])
    result = dict(receipt=receipt, report=report)
    assert result == json.loads(verifier.read_bytes()), 'independent results differ from frozen verifier'
    return games, result


def diagnostics(games):
    """Descriptive only. Classify the first eligible root BEFORE any divergence.

    R kept playing its actor (not the forecast's release/neutral continuation).
    Here 'imminent' is an actual R loss within 24 ticks of that root. We cannot
    use this hindsight indicator as a selector, or infer isolated switch effects.
    """
    rows = []
    for g in games:
        r, t, u = (g[k] for k in 'RTU')
        tr, ur = changes(t), changes(u)
        if not tr:
            assert not ur and half(r) == half(t) == half(u)
            continue
        i, scores, pick = tr[0]
        assert ur[0][:2] == tr[0][:2] and i*4 < r['ticks']
        rows.append(dict(R=half(r), T=half(t), U=half(u),
                         imminent=half(r) == 0 and r['ticks'] - 4*i <= 24,
                         same=pick == ur[0][2], flat=len(set(scores[1:])) == 1,
                         repeated=len(tr) > 1, next_24=len(tr) > 1 and tr[1][0]-i < 6,
                         u_repeated=len(ur) > 1,
                         u_next_24=len(ur) > 1 and ur[1][0]-i < 6,
                         t_lost_24=half(t) == 0 and t['ticks'] - 4*i <= 24,
                         u_lost_24=half(u) == 0 and u['ticks'] - 4*i <= 24,
                         u_predicted_loss=scores[ur[0][2]] == -1,
                         predicted_win=scores[pick] == 1))

    def describe(subset):
        return dict(games=len(subset), raw_lost_24=sum(x['imminent'] for x in subset),
                    raw_losses=sum(x['R'] == 0 for x in subset), repeated=sum(x['repeated'] for x in subset),
                    change_again_24=sum(x['next_24'] for x in subset),
                    ranked_minus_raw_points=sum(x['T']-x['R'] for x in subset)/2,
                    ranked_minus_uniform_points=sum(x['T']-x['U'] for x in subset)/2)

    lo = sum((0 if x['repeated'] else x['T'])-x['R'] for x in rows)/2
    hi = lo + sum(x['repeated'] for x in rows)
    assert all(not x['same'] or x['repeated'] == x['u_repeated'] for x in rows)
    missing = sum(x['repeated'] + (not x['same'] and x['u_repeated']) for x in rows)
    # For S1 vs U1, a shared first choice implies identical outcomes even if
    # both multi-switch trajectories diverge later. Unknown outcomes range [0,1].
    diff = [x for x in rows if not x['same']]
    rank_lo = sum((0 if x['repeated'] else x['T']) - (2 if x['u_repeated'] else x['U']) for x in diff)/2
    rank_hi = rank_lo + sum(x['repeated']+x['u_repeated'] for x in diff)
    return dict(eligible=describe(rows), **{k: describe([x for x in rows if x[k]])
                for k in ('imminent', 'same', 'flat', 'repeated', 'next_24', 'predicted_win')},
                one_switch_minus_raw_bounds=[lo/len(games), hi/len(games)],
                one_switch_minus_uniform_bounds=[rank_lo/len(games), rank_hi/len(games)],
                unresolved_distinct_full_games=missing,
                ranked_24=dict(averted=sum(x['imminent'] and not x['t_lost_24'] for x in rows),
                               induced=sum(not x['imminent'] and x['t_lost_24'] for x in rows)),
                first_root_24={k: sum(x[k] for x in rows) for k in
                               ('imminent', 't_lost_24', 'u_lost_24', 'next_24', 'u_next_24', 'u_predicted_loss')},
                nonzero_overflow={k: sum(g[k]['overflow'] > 0 for g in games) for k in 'RTU'},
                late_sd_disagreements={k: sum((g[k]['ticks'] >= 6960) != bool(g[k]['sd']) for g in games)
                                       for k in 'RTU'})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('verified_t02', type=Path)
    args = parser.parse_args()
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '' or os.sched_getaffinity(0) != {6} or os.nice(0) != 19:
        raise RuntimeError('run with the CPU-only command in RESULTS.md')
    result = {}
    for trial, fixtures in enumerate(schedules()):
        verify = args.verified_t02 if trial else HERE.parent / 'tactical_audit/report.json'
        rows, official = read(trial, fixtures, verify)
        result[f'T0{trial+1}'] = dict(receipt_sha256=CLOSE[trial],
            verified_report_sha256=hashlib.sha256(verify.read_bytes()).hexdigest(),
            descriptive=diagnostics(rows))
        if trial:
            result['T02'].update(official)
        else:
            # Only plan the number of missing one-switch continuations, no RP outcome data.
            train_maps = set(rng(82481031).permutation(124)[:80])
            train = [g for g in rows if g['T']['level'] in train_maps]
            result['T01']['training_only_workload'] = dict(
                trios=len(train), ranked=sum(len(changes(g['T'])) > 1 for g in train),
                both=diagnostics(train)['unresolved_distinct_full_games'])
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
