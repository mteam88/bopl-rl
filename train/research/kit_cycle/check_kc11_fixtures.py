"""Independent KC11 schedule and closed-panel row validation, CPU only."""
from itertools import permutations

import numpy as np

import check_kq02 as c
from check_kc09 import BRAWL
from check_kc10 import exclusions
from check_kq02 import task as task  # R2 writes 48, in the physical rival seat.


BASE = 632000000
FAMILIES = ('roll', 'bow', 'other', 'brawl')
ACTORS = ('founder', 'ordinary', 'mixed', 'roll', 'bow', 'kc05', 'student', 'prior', 'blend', 'pair')
RIVALS = ('dc', 'r2')
COUNT = 1120


def fixtures():
    blocked = exclusions()
    targets = {tuple(sorted(x)) for x in BRAWL + [a for a, _ in c.KITS.values()]}
    brawl = [list(permutations(kit)) for kit in BRAWL]
    for i, family in enumerate(FAMILIES):
        if family in c.KITS:
            partition = np.random.default_rng(BASE + 100000 + i).permutation(124).reshape(4, 31)
        for block in range((4, 4, 16, 8)[i]):
            seed = BASE + 1000 * (20*i + block)
            maps = np.random.default_rng(seed ^ 0x5a5a5a5a).permutation(124).tolist()
            rng = np.random.default_rng(seed)

            def sample(banned):
                while True:
                    triple = rng.choice(c.POOL, 3).tolist()
                    if tuple(sorted(triple)) not in banned:
                        return triple

            # Draw each world once. Only the learner's slot order changes across rotations.
            worlds = []
            for m in maps:
                if family in c.KITS:
                    orders = c.ORDERS[family]
                    enemy = c.KITS[family][1] if m in partition[block] else sample(blocked)
                elif family == 'brawl':
                    orders = brawl[(m + block//2) % 4]
                    enemy = sample(blocked)
                else:
                    orders = [sample(targets)]
                    enemy = sample(blocked)
                worlds.append((m, orders, enemy))
            for order in range(1 if family == 'other' else 6):
                rows = []
                for j, (m, choices, b) in enumerate(worlds):
                    a = list(choices[order])
                    for side in (0, 1):
                        rows.append(dict(seed_base=seed, pair=j, seed=seed+j, map=m, side=side,
                                         a_kit=a, kits=b+a if side else a+b))
                for pilot in ACTORS:
                    name = f'{family}_{block}_{order}_{pilot}'
                    yield name, family, pilot, RIVALS[block % 2], rows


def batches(root, plan, receipt):
    """Rebuild every assignment and check the game evidence before scoring it."""
    if not __debug__:
        raise RuntimeError('KC11 verification requires assertions')
    games = receipt['games']
    assert len(games) == len(plan['tasks']) == COUNT
    assert {p.name for p in root.glob('*.jsonl')} == {name+'.jsonl' for name in games}
    paths = plan['paths']
    assert set(paths) == set(ACTORS + RIVALS) and len(set(paths.values())) == len(paths)
    for fx, entry in zip(fixtures(), plan['tasks'], strict=True):
        name, family, pilot, rival, scheduled = fx
        assert c.canonical(task(*fx)) == c.canonical(entry), name
        stats = games[name]
        assert all(type(v) is int for k, v in stats.items() if k != 'sha256')
        raw = (root/(name+'.jsonl')).read_bytes()
        rows = c.validate(raw, scheduled, paths[pilot], paths[rival], stats)
        for row, want in zip(rows, scheduled, strict=True):
            assert c.canonical({k: row[k] for k in want}) == c.canonical(want)
            events = row['behavior']
            assert all(type(events[k]) is int and events[k] >= 0
                       for k in ('decisions', 'free_a', 'latched_a', 'free_b', 'latched_b'))
        yield family, pilot, rival, rows
