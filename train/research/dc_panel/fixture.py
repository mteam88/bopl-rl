"""DC01: deterministic design, raw game validation and replay. No actor loads or launches."""

from collections import Counter
from hashlib import sha256
import itertools
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dc_panel import score as s
from dc_train import plan as training
from defense import panel as p, trial as audit
from response import run as rsp
from response.run import canonical, require
from transfer_panel import fixture as f

BASE, PILOT = 509_000_000, 510_000_000
PATHS = {
    'base': p.BASE,
    **{f'g{i}': f.A / 'dc01' / f'broad_{i}' / 'train' / rsp.FINAL for i in s.SEEDS},
    **{r: p.endpoint(r, 0) for r in s.R},
    **dict(zip(s.BROAD, p.BROAD, strict=True)),
}
N = p.N


def pilots():
    # A cycle on the roster: each actor is tested once per role, never against itself.
    keys = list(PATHS)
    for i, actor in enumerate(keys):
        yield actor, keys[(i + 1) % len(keys)], PILOT + 1000 * i


def _streams(base, n=N):
    return [*range(base, base + n), base ^ 0x5A5A5A5A, base * 13 + 1, base * 17 + 2]


def _reserved():
    # Schedule constants only. No import-time changes to simulator flags or reads of trials.
    # H01 (+ pilot), transfer, anchor, deshape, teacher, D01 (all stages),
    # TX01, KX01, bridge debug, KX02, Mx (+ pilot), B01/B02 (+ pilot).
    for start, count in (
        (68_100_000, 12),
        (78_200_000, 4),
        (86_910_000, 11),
        (92_000_000, 72),
        (96_000_000, 72),
        (393_210_000, 8),
        (472_000_000, 144),
        (483_000_000, 4),
        (487_000_000, 4),
        (493_000_000, 3),
        (497_000_000, 4),
        (184_000_000, 32),
        (185_000_000, 8),
        (192_000_000, 8),
        (193_000_000, 16),
    ):
        for j in range(count):
            yield from _streams(start + 1000 * j, 496 if start in (68_100_000, 78_200_000) else N)
    # CPU tactical cohorts and X01, including their independently generated policy tapes.
    for base in (81_563_000, 81_564_000, 82_461_000, 82_561_000):
        if base < 82_000_000:
            blocks, key = (0,), [81562177, int(base == 81564000)]
        else:
            blocks, key = (range(4) if base == 82_461_000 else (0, 3, 7, 22)), [base, 100]
        gen = f.gpu.np.random.default_rng(key)
        for j in blocks:
            yield from range(base + 1000 * j, base + 1000 * j + 248)
            yield from map(int, gen.integers(1, 2**32, size=248))
    # MD01 score plus a conservative superset for smoke. Mod 2^32 needs no rejection.
    for parts in itertools.product(
        ('score', 'smoke'), s.MAPS, ('iid', 'reordered'), range(4), ('world', 'sampler')
    ):
        key = '/'.join(map(str, parts))
        yield int.from_bytes(sha256(f'MD01-q32-20261212-v1/{key}/0'.encode()).digest()[-4:], 'big')


def check_streams(bases):
    fresh = [x for base in bases for x in _streams(base)]
    old = set(_reserved())
    # Equality mod 2^32 or in full width also implies equality mod 2^31.
    low = {x % 2**31 for x in fresh}
    require(
        len(low) == len(fresh) and 0 not in low and low.isdisjoint(x % 2**31 for x in old), 'stream collision'
    )
    return dict(
        streams=len(fresh), reserved_sha256=audit.checksum(sorted(old)), streams_sha256=audit.checksum(fresh)
    )


def _tables():
    tables = {i: training.lineups(i) for i in s.SEEDS}
    for seed, rows in tables.items():
        training.check_table(seed, rows)
    return [tuple(r) for rows in tables.values() for r in rows]


def _key(kit):
    return tuple(sorted(kit))


def scenarios():
    require(s.SEEDS == rsp.SEEDS and s.R == p.score.RESPONDERS and N == len(s.MAPS), 'training IDs')
    kits = rsp.pins()['kits'][p.FAMILY]
    authored = f.lineups(p.MIX)
    require(
        len(kits) == 4
        and len(authored) == len(set(map(_key, authored))) == 21
        and all(len(k) == 3 and set(k) <= set(rsp.IDS) for k in authored + kits),
        'kit catalogue',
    )
    excluded = {_key(row[3:]) for row in _tables()}
    require(len(excluded) == 512, 'training defender count')
    grid = [(panel, b) for panel, blocks in s.BLOCKS.items() for b in blocks]
    for index, (panel, b) in enumerate(grid):
        base = BASE + index * 1000
        rng = random.Random(f'DC01:panel:{base}')
        left, right = [], []
        seen = set(excluded)  # same D01 within-attack uniqueness, no cross-panel depletion
        for _ in s.MAPS:
            if panel == 'target':
                x = list(kits[b])
                while True:
                    y = rng.choices(rsp.IDS, k=3)
                    if _key(y) not in seen:
                        seen.add(_key(y))
                        break
            elif b < 4:
                x, y = rng.choices(rsp.IDS, k=3), rng.choices(rsp.IDS, k=3)
            else:
                a, c = rng.sample(authored, 2)
                x, y = rng.sample(a, 3), rng.sample(c, 3)
            left.append(x)
            right.append(y)
        yield (
            dict(panel=panel, block=b),
            dict(
                pairs=N,
                seed_base=base,
                maps=list(s.MAPS),
                swap_kits=False,
                a_kits=left,
                b_kits=right,
                n_slots=2 * N,
                n_threads=10,
                max_ticks=10800,
                delay_a=0,
                delay_b=0,
                use_bf16=False,
                temp_a=[1.0] * 3,
                temp_b=[1.0] * 3,
            ),
        )


def batches():
    for scene, kw in scenarios():
        for a, r in s.matchups(scene['panel']):
            label = dict(scene, pilot=a, rival=r)
            yield '{panel}_{block}_{pilot}_{rival}'.format(**label), label, a, r, kw


def _overlap(pairs, tables):
    # Count on unique worlds before expanding seats, actors or rivals. Never filter broad draws.
    a, b = zip(*pairs)
    metrics = dict(
        worlds=len(pairs),
        distinct_ordered_pairs=len(set(pairs)),
        same_unordered=sum(_key(x) == _key(y) for x, y in pairs),
        shared_ability=sum(bool(set(x) & set(y)) for x, y in pairs),
    )
    for label, rows in tables.items():
        train = set(rows)
        metrics[label + '_exact_pair'] = sum(x + y in train for x, y in pairs)
        for tag, role, offset in [('attacker', a, 0), ('defender', b, 3)]:
            known = {row[offset : offset + 3] for row in rows}
            unordered = set(map(_key, known))
            metrics[f'{label}_{tag}_ordered'] = sum(k in known for k in role)
            metrics[f'{label}_{tag}_unordered'] = sum(_key(k) in unordered for k in role)
    return metrics


def fingerprint():
    h, bases, counts, draws = sha256(), [], Counter(), {}
    for scene, kw in scenarios():
        rows, tasks = f.schedule(kw)
        base = kw['seed_base']
        bases.append(base)
        h.update(canonical([scene, kw, base * 13 + 1, base * 17 + 2, rows]))
        h.update(bytes(tasks))
        pkey = scene['panel']
        counts[pkey] += len(rows) * len(list(s.matchups(pkey)))
        tag = pkey + '/' + s.stratum(pkey, scene['block'])
        draws.setdefault(tag, []).extend(zip(map(tuple, kw['a_kits']), map(tuple, kw['b_kits']), strict=True))
    ids = [[name, label, a, b] for name, label, a, b, _ in batches()]
    require(
        len(ids) == len({x[0] for x in ids}) == 124
        and counts == {'broad': 19840, 'target': 10912}
        and sum(counts.values()) == s.GAMES
        and len(PATHS) == len(set(PATHS.values())) == 7,
        'allocation',
    )
    pilots_list = list(pilots())
    tables = dict(g=_tables(), r=[tuple(row) for i in s.SEEDS for row in rsp.lineups(p.FAMILY, i)])
    return dict(
        schedule_sha256=h.hexdigest(),
        batch_sha256=audit.checksum(ids),
        actors={k: str(v.relative_to(f.ROOT)) for k, v in PATHS.items()},
        pilots=[list(x) for x in pilots_list],
        games=s.GAMES,
        panels=dict(counts),
        worlds=len(bases) * N,
        collision_check=check_streams(bases + [seed for _, _, seed in pilots_list]),
        overlap={key: _overlap(pairs, tables) for key, pairs in draws.items()},
    )


def reconstruct(folder, allocation):
    """Use only with a complete receipt and externally authenticated plan and actor identities."""
    models = allocation['models']
    require(
        set(models) == set(PATHS)
        and all(models[k]['path'] == str(v.relative_to(f.ROOT)) for k, v in PATHS.items()),
        'participant drift',
    )
    require((folder / 'plan.json').read_bytes() == canonical(allocation), 'allocation drift')
    names = {name for name, *_ in batches()}
    require({x.stem for x in folder.glob('*.jsonl')} == names, 'incomplete or extra raw batches')
    receipt = folder / 'receipt.json'
    proof = rsp.read(receipt)
    require(
        proof['allocation'] == audit.checksum(allocation) and set(proof['blocks']) == names,
        'incomplete or mismatched receipt',
    )
    stream = sha256()

    def rows():
        for name, label, a, b, kw in batches():
            data = (folder / f'{name}.jsonl').read_bytes()
            batch = p.validated(data, PATHS[a], PATHS[b], kw)
            require(
                canonical(proof['blocks'][name]) == canonical(p.teacher.receipt(data, batch)),
                f'block receipt drift: {name}',
            )
            for raw in batch:
                row = p.compact(label, raw)
                stream.update(canonical(row))
                yield row

    result = s.score(rows())
    require(
        receipt.read_bytes()
        == canonical(dict(allocation=audit.checksum(allocation), blocks=proof['blocks'])),
        'receipt drift',
    )
    return dict(
        result,
        pin=allocation['pin'],
        models=models,
        scored_sha256=stream.hexdigest(),
        receipt_sha256=rsp.digest(receipt),
    )


if __name__ == '__main__':
    print(canonical(fingerprint()).decode(), end='')
