"""Independent full-panel check for the completed X01 ledger. No project imports."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / 'native/artifacts/rl/rank_transfer01'
LEDGER = '789316d26b12bb4b8efac40a2cc16fe863c0e7829fc4156a76a6546691b8d1b9'
FREEZE = 'd1ada4a4581ed4f588bab6d4081105e55f2071a22a7e965cdc825cd2a3569cd7'
ARMS = 'RPS'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def assignments(data):
    mix, pool = 'native/data/lineups-human-mix.txt', 'league/train_pool_v5_h512.json'
    for name in (mix, pool):
        assert digest(ROOT / name) == data['inputs']['sha256'][name]
    kits = [list(map(int, kit.split(','))) for line in (ROOT / mix).read_text().splitlines()
            if (kit := line.split('#')[0].strip())]
    rivals = 'blink-plat bow-zoning close-brawl drill-pin kickoff-blitz magnet-pull shrink-eat'.split()
    w5 = {r['name']: r['loadouts']['kits'] for r in json.loads((ROOT / pool).read_bytes())['members']
          if r['name'] in {f'v5-exp-{x}-w5-d9' for x in rivals}}
    assert len(kits) == 21 and len(w5) == 7
    rng = np.random.Generator(np.random.PCG64(81564000))
    streams = np.random.Generator(np.random.PCG64([81562177, 1]))
    assert len(data['test']) == 248 and len(data['dev']) == 64
    for field in ('seed', 'policy'):
        assert len({f[field] for f in data['dev'] + data['test']}) == 312
    for i, level in enumerate(rng.permutation(124)):
        if i % 21 == 0:
            lineup = rng.permutation(21)
        k = kits[lineup[i % 21]]
        general = ('generalist', rng.permutation(k).tolist(), rng.permutation(k).tolist())
        if i % 7 == 0:
            rotation = rng.permutation(7)
        name = rivals[rotation[i % 7]]
        mine = rng.choice([j for j in range(2, 39) if j not in (12, 15)], 3).tolist()
        options = w5[f'v5-exp-{name}-w5-d9']
        stress = (name, mine, options[rng.integers(len(options))])
        for t, (opponent, mine, theirs) in enumerate((general, stress)):
            j = 2*i + t
            f = data['test'][j]
            assert f == dict(level=int(level), seed=81564000+j, policy=int(streams.integers(1, 2**32)),
                             track=('generalist', 'stress')[t], opponent=opponent, mine=mine, theirs=theirs)


def check(g, f, side, arm, p):
    assert (g['level'], g['seed'], g['opponent']) == (f['level'], f['seed'], f['opponent'])
    assert g['side'] == side and g['kits'][side] == f['mine'] and g['kits'][1-side] == f['theirs']
    n = g['decisions']
    assert g['delay'] == g['rollouts'] == 0 and g['prefix_ok'] is True
    assert g['forward_rows'] == n and g['rival_forwards'] == 2*n
    assert 0 < g['ticks'] <= 10800 and (g['ticks'] + 3)//4 == n
    assert g['flags'] in (5, 7) and g['overflow'] >= 0
    timeout = g['flags'] == 7
    assert not timeout or g['ticks'] == 10800
    # Player bit 1 is won, not bit 0 (alive). Count co-winners as draws.
    winners = [s for s, flags in enumerate(g['player_flags']) if flags & 2]
    score = float(side in winners) if len(winners) == 1 and not timeout else .5
    assert g['score'] == score and len(g['player_flags']) == 2
    assert len(g['choices']) == g['triggers'] == (0 if arm == 'R' else g['eligible'])
    assert 0 <= g['eligible'] <= n
    prev, changes = -1, []
    for step, choice in g['choices']:
        assert prev < step < n and choice in range(4)
        prev = step
        if choice:
            changes.append((step, choice))
        if arm == 'P':
            rng = np.random.Generator(np.random.PCG64([f['policy'], 256*step + 64*side, 81560001]))
            assert choice == (1 + rng.integers(3) if rng.random() < p else 0)
    assert len(changes) == g['overrides']
    return changes, (score, .5 if g['ticks'] >= 6960 else score, timeout, g['ticks'] >= 6960,
                     g['overflow'] > 0, len(changes), g['eligible'])


def main():
    if not __debug__:
        raise RuntimeError('Requires assertions')
    done = json.loads((RUN / 'done.json').read_bytes())
    assert done['records'] == digest(RUN / 'games.jsonl') == LEDGER
    assert done['freeze'] == digest(RUN / 'freeze.json') == FREEZE and 0 < done['cpu_seconds'] < 5400
    freeze = json.loads((RUN / 'freeze.json').read_bytes())
    for name, expect in freeze['files'].items():
        assert digest(RUN / name) == expect
    data = json.loads((RUN / 'inputs.json').read_bytes())
    assert digest(RUN / 'x01.so') == data['binding']
    assignments(data)
    games = [json.loads(row) for row in (RUN / 'games.jsonl').read_text().splitlines()]
    key = json.loads((RUN / 'key.json').read_bytes())
    assert len(games) == len(key) == len(set(freeze['order'])) == 1488
    assert [g['id'] for g in games] == freeze['order'] and set(freeze['order']) == key.keys()
    p = json.loads((RUN / 'model.json').read_bytes())['p']
    panel = np.empty((3, 124, 2, 2, 7))  # arm, numeric map, track, seat, metric
    for i in range(0, len(games), 3):
        f, side = data['test'][i//6], (i//3) % 2
        trio = {key[g['id']]: g for g in games[i:i+3]}
        assert set(trio) == set(ARMS)
        changes = {}
        for a, arm in enumerate(ARMS):
            changes[arm], panel[a, f['level'], (i//6) % 2, side] = check(trio[arm], f, side, arm, p)
        for a, b in combinations(ARMS, 2):
            if changes[a] == changes[b]:
                assert trio[a]['history'] == trio[b]['history']
    print('Verified 496 paired triples; W/D/L score% timeout >=6960 overflow-games overrides/eligible')
    for arm, values in zip(ARMS, panel):
        scores = values[..., 0]
        print(arm, *(int((scores == s).sum()) for s in (1, .5, 0)), round(100*scores.mean(), 4),
              *values[..., 2:].sum(axis=(0, 1, 2)).astype(int))
    print('pp: estimate, family-adjusted interval, generalist, stress, cutoff, timeout change')
    idx = np.random.Generator(np.random.PCG64(81384999)).integers(124, size=(30000, 124))
    passed = {}
    for a, b in ('SR', 'PR', 'SP'):
        differences = (panel[ARMS.index(a)] - panel[ARMS.index(b)]) * 100
        by_map = differences[..., 0].mean(axis=(1, 2))
        lo, hi = np.quantile(by_map[idx].mean(axis=1), [1/120, 119/120])
        general, stress = differences[..., 0].mean(axis=(0, 2))
        cutoff, timeout = differences[..., 1:3].mean(axis=(0, 1, 2))
        print(a+'-'+b, *(round(float(v), 4) for v in (by_map.mean(), lo, hi, general, stress, cutoff, timeout)))
        if b == 'R':
            passed[a] = lo > 0 and by_map.mean() >= 4.5 and min(general, stress, cutoff) > 0 and timeout <= 1
        else:
            print('S advances:', bool(passed['S']), 'P advances:', bool(passed['P']),
                  'P competitive:', bool(passed['P'] and hi < 3))


if __name__ == '__main__':
    main()
