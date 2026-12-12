"""Proposed 992-leg phase challenge. No checkpoint selection or scoring."""
from collections import Counter
from hashlib import sha256
from itertools import permutations, product
import json
import sys

# Public triples as translated by ../transfer_panel/README.md, not a player sample.
KITS = ((26, 25, 7), (9, 27, 10), (18, 8, 28), (5, 2, 27))
ORDERS = tuple(permutations(range(3)))


def key(name):
    return sha256(f'phase-20261212-v1/{name}'.encode()).digest()


def blocks():
    levels = sorted(range(124), key=lambda m: key(f'map/{m}'))
    for i, level in enumerate(levels):
        j, k = divmod(i, 4)
        # 15 mirrors + 5 of each distinct rival per A kit. Split the last four
        # between mirrors and asymmetric, one early and one late in each.
        offset = 0 if j < 15 else 1 + (j - 15) // 5 if j < 30 else k // 2
        early = (k + j) % 2 == 0
        kits = []
        for role, idx in enumerate((k, (k + offset) % 4)):
            order = min(ORDERS, key=lambda p: key(f'{level}/{role}/order/{p}'))
            kits.append([KITS[idx][s] for s in order])
        yield dict(level=level, world=int.from_bytes(key(f'world/{level}')[:4], 'big'),
                   sampler=int.from_bytes(key(f'sampler/{level}')[:4], 'big'), kits=kits,
                   first=3 if early else 5)


def legs():
    for block in blocks():
        for seat, arm, first in product((0, 1), ('control', 'challenger'), (4, block['first'])):
            yield dict(block, seat=seat, arm=arm, first=first)


if __name__ == '__main__':
    rows = list(blocks())
    assert sorted(r['level'] for r in rows) == list(range(124))
    assert len({r[k] for r in rows for k in ('world', 'sampler')}) == 248
    strata = Counter((r['first'], set(r['kits'][0]) == set(r['kits'][1])) for r in rows)
    assert len(strata) == 4 and set(strata.values()) == {31}
    assert len(list(legs())) == 992
    for row in legs():
        sys.stdout.buffer.write((json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n').encode())
