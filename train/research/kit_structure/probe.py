"""Offline kit prediction probe. Only the historical sources enumerated below are read."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from math import comb
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT / 'native/artifacts/rl'
LINEUPS = ROOT / 'native/data/lineups-human-mix.txt'
IDS = [i for i in range(2, 39) if i not in (12, 15)]
D = len(IDS)
SUDDEN = 6960

# Matchup names include evaluation delays. The two suffixes identify continuations,
# not independent training populations. Each group reuses the same fixture set.
GROUPS = {
    'confirm': ('confirm_base0-0_vs_base9-9', 'confirm_base0-0_vs_parent-9',
                'confirm_parent-0_vs_parent-9'),
    '70b': ('base0-0_vs_70b-9', 'base9-9_vs_70b-9', 'shared0-0_vs_70b-9'),
    'd0': ('base0-0_vs_parent-0', 'base0-0_vs_base9-0', 'shared0-0_vs_base0-0'),
}


def sources():
    for tag in ('null', 'h2h'):
        yield 'fit', [ART / f'investigate_142b/{tag}.jsonl']
    for group, matchups in GROUPS.items():
        for suffix in (12201, 12202):
            yield ('test' if group == 'd0' else 'fit'), [
                ART / f'zero_ab/{matchup}_{suffix}.jsonl' for matchup in matchups
            ]


def read_inputs():
    manifest = {}

    def read(path, split):
        data = path.read_bytes()
        lines = data.decode().splitlines()
        manifest[str(path.relative_to(ROOT))] = dict(
            sha256=sha256(data).hexdigest(), lines=len(lines), split=split)
        return lines

    authored = set()
    for row in read(LINEUPS, 'diagnostic'):
        if body := row.partition('#')[0].strip():
            kit = tuple(sorted(map(int, body.split(','))))
            assert len(kit) == 3 and set(kit) <= set(IDS)
            authored.add(kit)
    assert len(authored) == 21

    worlds = {'fit': {}, 'test': {}}
    seen = set()
    for split, paths in sources():
        group = {}
        for path in paths:
            legs = {}
            for r in map(json.loads, read(path, split)):
                k, s = tuple(r['kits']), r['side']
                assert len(k) == 6 and s in (0, 1) and 0 <= r['map'] < 124
                assert tuple(r['a_kit']) == k[3*s:3*s+3]
                assert r['seed_base'] + r['pair'] == r['seed']
                key = (r['seed'], r['map'], k)
                a = {'a': 1., 'b': 0., 'draw': .5}[r['outcome']]
                seat = a if s == 0 else 1 - a
                sides = legs.setdefault(key, {})
                assert s not in sides
                sides[s] = (seat, seat if r['ticks'] < SUDDEN else .5)
            assert legs and all(set(sides) == {0, 1} for sides in legs.values())
            if group:
                assert group.keys() == legs.keys(), path
            for key, sides in legs.items():
                group.setdefault(key, []).extend(sides.values())
        for key, games in group.items():
            assert key[0] not in seen, key
            seen.add(key[0])
            worlds[split][key] = games
    return manifest, authored, worlds


def seat_difference(index, width):
    """Sparse indicator counts (seat 0 minus seat 1), allowing repeats."""
    def counts(k):
        rows = np.arange(len(k)).repeat(k.shape[1])
        return sparse.csr_matrix((np.ones(k.size), (rows, k.ravel())), (len(k), width))
    return counts(index[:, 0]) - counts(index[:, 1])


def support(index, n):
    # Count appearances before differencing so mirrored occurrences aren't lost.
    count = np.bincount(index[:n].ravel(), minlength=int(index.max()) + 1)
    reps = count[index[n:].ravel()]
    return dict(test_occurrences=len(reps), unseen=int(sum(reps == 0)),
                at_most_twice=int(sum(reps <= 2)),
                fit_count_quantiles=np.quantile(reps, [0, .25, .5, .75, 1]).tolist())


def fit(x, y):
    """Fractional logistic regression. Columns scaled by 1/sqrt(ridge penalty)."""
    def loss(w):
        z = x @ w
        return (np.sum(np.logaddexp(0, z) - y * z) + .5 * (w @ w),
                x.T @ (expit(z) - y) + w)
    result = minimize(loss, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B',
                      options={'ftol': 1e-10})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def summarize(value, influence, maps, scale):
    assert len(set(maps)) == 124
    groups = np.bincount(maps, influence)
    half = 1.96 * np.sqrt(len(groups)) * groups.std(ddof=1)
    return dict(estimate=round(float(value * scale), 3),
                half95=round(float(half * scale), 3))


def diagnostic(author_counts, slot, target, maps):
    z = author_counts[:, 0] - author_counts[:, 1]
    x = np.column_stack((np.ones(len(z)), slot.toarray(), z))
    g = np.linalg.pinv(x.T @ x)
    b = g @ x.T @ target
    influence = (x @ g[:, -1]) * (target - x @ b)
    return dict(nonzero_worlds=int(np.count_nonzero(z)),
                **summarize(b[-1], influence, maps, 100))


def probe(worlds, authored, distinct):
    report, observations, kits, maps = {}, [], [], []
    for split, rows in worlds.items():
        counts = Counter()
        for (_, m, k), games in rows.items():
            if 1 in k:
                counts['excluded_random'] += 1
                continue
            assert set(k) <= set(IDS)
            if distinct and (len(set(k[:3])) < 3 or len(set(k[3:])) < 3):
                counts['excluded_repeat'] += 1
                continue
            counts['worlds'] += 1
            counts['games'] += len(games)
            observations.append(np.mean(games, axis=0))
            kits.append(k)
            maps.append(m)
        report[split] = dict(counts)
    n = report['fit']['worlds']
    maps = np.array(maps[n:])
    y = np.array(observations)
    raw = np.array(kits).reshape(-1, 2, 3)
    k = np.searchsorted(IDS, raw)
    ordered = np.sort(k, axis=-1)
    pairs = ordered[:, :, [0, 0, 1]] * D + ordered[:, :, [1, 2, 2]]
    triples = (ordered @ np.array([1, D, D**2]))[:, :, None]
    report['support'] = {'pair': support(pairs, n), 'triple': support(triples, n)}
    add = seat_difference(k, D) / np.sqrt(3)
    slot = seat_difference(k + np.arange(3) * D, 3 * D)
    pair = seat_difference(pairs, D**2)
    triple = seat_difference(triples, D**3)
    base = [add, slot / np.sqrt(60)]

    hp = set(p for kit in authored for p in combinations(kit, 2))
    assert len(hp) == 49
    test_kits = np.sort(raw[n:], axis=-1)
    authorship = {
        'triple': np.array([[int(tuple(x) in authored) for x in row] for row in test_kits]),
        'pair': np.array([[sum(p in hp for p in combinations(x, 2)) for x in row]
                          for row in test_kits]),
    }

    # Exploratory nuisance model: do broad diminishing returns explain pair gains?
    strength = []
    for label in (y[:, 0], y[:, 1], y[:, 0] - y[:, 1] + .5):
        weights = fit(add[:n], label[:n]) / np.sqrt(3)
        rank = np.sort(weights[k], axis=-1)
        for power in (1, 2):
            strength.append(rank[:, 0]**power - rank[:, 1]**power)
    ranked = sparse.csr_matrix(np.hstack(strength))

    for j, name in enumerate(('ordinary', 'late_as_draw')):
        target = y[n:, j]

        def predict(features):
            x = sparse.hstack(features, format='csr')
            return expit(x[n:] @ fit(x[:n], y[:n, j]))

        def gain(before, after):
            delta = (target - before)**2 - (target - after)**2
            return summarize(delta.mean(), (delta - delta.mean()) / len(delta), maps, 10000)

        ids = predict([add])
        slots = predict(base)
        both = predict(base + [pair / np.sqrt(90)])
        sensitivity = {}
        for penalty in (10, 30, 90, 300):
            p = both if penalty == 90 else predict(base + [pair / np.sqrt(penalty)])
            t = predict(base + [pair / np.sqrt(90), triple / np.sqrt(penalty)])
            sensitivity[str(penalty)] = {'pair': gain(slots, p), 'triple': gain(both, t)}
        report[name] = {
            'mse_reduction_x10000': {
                'id_over_constant': gain(.5, ids), 'slot_over_id': gain(ids, slots),
                'pair_over_id_slot': sensitivity['90']['pair'],
                'triple_over_id_slot_pair': sensitivity['90']['triple'],
                'pair_over_id_slot_ranked': gain(predict(base + [ranked]),
                                                predict(base + [ranked, pair / np.sqrt(90)])),
                'penalty_sensitivity': sensitivity,
            },
            'authorship_ols_pp': {label: diagnostic(h, slot[n:], target, maps)
                                  for label, h in authorship.items()},
        }
    return report


def designs():
    bases = {'balanced': [(0, 32, 34), (0, 29, 34), (0, 19, 31), (0, 18, 28),
                          (0, 14, 27), (0, 15, 26)],
             'concentrated': [(0, 2, z) for z in (5, 6, 9, 10, 13, 14)]}
    anchors = {tuple(sorted((i, (i + 2) % D))) for i in range(D)}
    result, selected = {}, set()
    for kind, rows in bases.items():
        triples = {tuple(sorted((x + i) % D for x in row)) for i in range(D) for row in rows}
        assert len(triples) == 210 and not selected.intersection(triples)
        selected.update(triples)
        assert Counter(x for t in triples for x in t) == Counter({i: 18 for i in range(D)})
        pairs = Counter(p for t in triples for p in combinations(t, 2))
        hist = Counter(pairs[p] for p in combinations(range(D), 2))
        per_anchor, = {pairs[p] for p in anchors}
        result[kind] = dict(bases=rows, pair_multiplicity=dict(hist), anchors=len(anchors),
                            anchor_multiplicity=per_anchor,
                            anchor_ratio=round(.7 + .3 * comb(D, 2) * per_anchor / 630, 6),
                            selected_triple_ratio=round(.7 + .3 * comb(D, 3) / 210, 6))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='compare with archived report')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Do not run with -O; validation uses assertions')
    manifest, authored, worlds = read_inputs()
    report = dict(versions=dict(python=platform.python_version(), numpy=np.__version__,
                                scipy=scipy.__version__), inputs=manifest, designs=designs(),
                  distinct=probe(worlds, authored, True),
                  repeats_allowed=probe(worlds, authored, False))
    serialized = json.dumps(report, sort_keys=True, indent=2) + '\n'
    if args.check:
        if serialized != (HERE / 'report.json').read_text():
            raise SystemExit('Reproduction differs; run without --check and diff against report.json')
        print('Exact match including versions, input identities, and rounded estimates.')
    else:
        print(serialized, end='')


if __name__ == '__main__':
    main()
