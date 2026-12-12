"""Independent R01 check. No simulator, trainer, runner, schedule or official scorer imports."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'native/artifacts/rl/rank01'
FREEZE = 'd8264c8d56d83e9b034abbdd184d40afedb94882096ea3d856487aeda3b8a931'
BINDING = 'e99de62111b6ea5dd600cc2241bcfd09735240120898c93a9ea43728d94a3d3a'
RECORDS = '82f5f0c104197afbe86d27b9955765b48d3cb481b6c515295e1427513dc26ff9'
ARMS = 'RND'
TRACKS = ('generalist', 'stress')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check_schedule(fixtures):
    # Generate in the same PCG64 draw order from the protocol inputs, not runner functions.
    pool = json.loads((ROOT / 'league/train_pool_v5_h512.json').read_bytes())
    members = {m['name']: m for m in pool['members']}
    specialists = 'blink-plat bow-zoning close-brawl drill-pin kickoff-blitz magnet-pull shrink-eat'.split()
    lineups = [list(map(int, row.split('#')[0].split(','))) for row in
               (ROOT / 'native/data/lineups-human-mix.txt').read_text().splitlines() if row.split('#')[0].strip()]
    abilities = sorted(set(range(1, 39)) - {12, 15})
    rng = np.random.Generator(np.random.PCG64(81383000))
    assert len(fixtures) == 248
    for i, level in enumerate(rng.permutation(124)):
        a, b = fixtures[2*i:2*i+2]
        if i % len(lineups) == 0:
            mix = iter(rng.permutation(len(lineups)))
        kit = lineups[next(mix)]
        seed = 81383000 + 2*i
        assert a == dict(seed=seed, level=int(level), mine=rng.permutation(kit).tolist(),
                         theirs=rng.permutation(kit).tolist(), track='generalist', opponent='generalist')
        if i % len(specialists) == 0:
            stress = iter(rng.permutation(len(specialists)))
        opp = specialists[next(stress)]
        kits = members[f'v5-exp-{opp}-w5-d9']['loadouts']['kits']
        assert b == dict(seed=seed+1, level=int(level), mine=rng.choice(abilities, size=3).tolist(),
                         theirs=kits[rng.integers(len(kits))], track='stress', opponent=opp)


def check_row(g, fixture, seat):
    assert g['prefix_ok'] is True and g['delay'] == 0 and g['side'] == seat
    assert all(g[k] == fixture[k] for k in ('seed', 'level', 'opponent'))
    assert g['kits'][seat] == fixture['mine'] and g['kits'][1-seat] == fixture['theirs']
    assert len(bytes.fromhex(g['history'])) == 32
    n, t, forks, ends, steps = (g[k] for k in ('decisions', 'ticks', 'rollouts', 'terminals', 'steps'))
    assert 1 <= t <= 10800 and n == (t+3)//4
    assert g['flags'] == (7 if t == 10800 else 5)  # terminal, started, truncated iff at limit
    assert 0 <= g['overrides'] <= g['triggers'] <= g['eligible'] <= n
    assert forks == 4*g['triggers'] and 0 <= ends <= forks
    assert forks*6 - ends*5 <= steps <= forks*6
    assert g['rival_forwards'] == 2*n and g['forward_rows'] == 2*(n + steps - ends)
    assert all(g[k] >= 0 for k in ('kills', 'deaths', 'overflow', 'shadow_overflow'))
    for k in ('requested', 'activated'):
        assert len(g[k]) == 3 and all(0 <= z <= n for z in g[k])
    # Rust rollout sets bit 1 for each winning slot; a nonunique winner is a draw.
    assert len(g['player_flags']) == 2
    won = [(x >> 1) & 1 for x in g['player_flags']]
    value = 0.5 if t == 10800 else (1 + won[seat] - won[1-seat])/2
    assert g['score'] == value
    return value


def validate():
    done = json.loads((OUT / 'done.json').read_bytes())
    assert 0 < done['cpu_seconds'] < 10800
    assert done['records'] == digest(OUT / 'games.jsonl') == RECORDS
    assert done['freeze'] == digest(OUT / 'freeze.json') == FREEZE
    plan = json.loads((OUT / 'freeze.json').read_bytes())
    assert plan['binding'] == digest(OUT / 'rank.so') == BINDING
    assert plan['inputs']['numpy'] == np.__version__
    for src, expected in plan['inputs']['sha256'].items():
        assert digest(ROOT / src) == expected, src
    check_schedule(plan['fixtures'])
    rows = list(map(json.loads, (OUT / 'games.jsonl').read_text().splitlines()))
    assert len(rows) == len(set(plan['order'])) == 1488
    assert [g['id'] for g in rows] == plan['order']
    values = [check_row(g, plan['fixtures'][j//6], j//3 % 2) for j, g in enumerate(rows)]
    assert digest(OUT / 'key.json') == plan['key']
    key = json.loads((OUT / 'key.json').read_bytes())
    assert set(key) == set(plan['order'])
    cells = np.full((124, 2, 2, 3, 2), np.nan)  # map, track, candidate seat, arm, original/early
    by_arm = {k: [] for k in ARMS}
    for j in range(0, len(rows), 3):
        trio = {key[g['id']]: g for g in rows[j:j+3]}
        assert set(trio) == set(ARMS)
        ref = trio['R']
        for i in range(j, j+3):
            g = rows[i]
            label = key[g['id']]
            assert g['triggers'] == (0 if label == 'R' else g['eligible'])
            assert bool(g['eligible']) == bool(ref['eligible'])
            assert (g['history'] == ref['history']) == (g['overrides'] == 0)
            if not g['overrides']:
                for field in ('ticks', 'player_flags', 'score', 'eligible', 'requested', 'activated',
                              'kills', 'deaths', 'overflow'):
                    assert g[field] == ref[field], field
            by_arm[label].append(g)
            cells[g['level'], (i//6) % 2, g['side'], ARMS.index(label)] = (
                values[i], 0.5 if g['ticks'] >= 6960 else values[i])
    assert np.isfinite(cells).all()
    return by_arm, cells, [f['level'] for f in plan['fixtures'][::2]]


def results():
    groups, cells, shuffled = validate()
    out = {}
    for i, name in enumerate(ARMS):
        games = groups[name]
        vals = cells[..., i, 0]
        assert len(games) == 496
        out[name] = dict(wdl=[int((vals == z).sum()) for z in (1, .5, 0)],
                         timeout=sum(g['ticks'] == 10800 for g in games),
                         late=sum(g['ticks'] >= 6960 for g in games),
                         gates=sum(g['eligible'] > 0 for g in games),
                         writer_games=sum(g['overflow'] > 0 for g in games),
                         shadow_games=sum(g['shadow_overflow'] > 0 for g in games),
                         mean_ticks=sum(g['ticks'] for g in games)/len(games),
                         activations_per_k=1000*sum(sum(g['activated']) for g in games)/sum(g['decisions'] for g in games),
                         **{k: np.sum([g[k] for g in games], axis=0).tolist() for k in
                            ('ticks', 'decisions', 'eligible', 'triggers', 'overrides', 'requested', 'activated',
                             'kills', 'deaths', 'overflow', 'shadow_overflow')})
    # Reweight paired map means via bootstrap multiplicities (fixed map index order).
    draws = np.random.default_rng(81383999).integers(124, size=(10000, 124))
    weights = np.array([np.bincount(row, minlength=124) for row in draws]) / 124
    for a, b in ('DN', 'DR', 'NR'):
        diff = (cells[..., ARMS.index(a), :] - cells[..., ARMS.index(b), :]) * 100
        maps = diff.mean(axis=(1, 2))
        out[a+b] = dict(pp=maps[:, 0].mean(), early_pp=maps[:, 1].mean(),
                        ci=np.percentile(weights @ maps[:, 0], [2.5, 97.5]).tolist(),
                        se=maps[:, 0].std(ddof=1)/np.sqrt(124),
                        schedule_ci=np.percentile(weights @ maps[shuffled, 0], [2.5, 97.5]).tolist(),
                        tracks=diff.mean(axis=(0, 2)).tolist(), seats=diff.mean(axis=(0, 1)).tolist(),
                        better_equal_worse=[int((np.sign(diff[..., 0]) == z).sum()) for z in (1, 0, -1)])
    # Descriptive only: allow every run with a logged overflow to receive any score.
    # This bounds its contribution, not the effect of changing the writer/observation contract.
    worst = 0
    for label, sign in [('D', 1), ('N', -1)]:
        for g in groups[label]:
            affected = g['overflow'] or g['shadow_overflow']
            worst += sign * (int(sign < 0) if affected else g['score'])
    out['worst_writer_dn_pp'] = worst*100/496
    lo, hi = out['DN']['ci']
    out['replicate'] = bool(lo > 0 and hi >= 7 and out['DR']['pp'] > 0 and out['DN']['early_pp'] > 0)
    out['exclude_large'] = bool(hi < 7)
    return out


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('assertions required')
    print(json.dumps(results(), allow_nan=False))
