"""Secondary pilot overlap analysis on fully verified games only. See KC_RETENTION.md."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys

import numpy as np

from check_kc11_score import BRAWL, MAPS, TARGETS

TARGET = frozenset().union(*TARGETS.values())
SPLITS = {'target': TARGET, 'target_brawl': TARGET.union(*BRAWL)}
PAIRS = [('mixed', ref) for ref in ('ordinary', 'blend', 'founder')]
EXTRA = {'kc13': [], 'kc15': [('prior', 'oldblend'), ('prior', 'founder')],
         'kc16': [('mixed', 'standard')]}


def paired(stream, actors):
    """Join physical seats by world after the frozen reader validates schedules."""
    worlds, scores = {}, {}
    for family, actor, rival, rows in stream:
        if family != 'other' or actor not in actors:
            continue
        assert rival in ('dc', 'k2')
        for row in rows:
            seed, side = row['seed'], row['side']
            assert side in (0, 1)
            slots = tuple(row['kits'])
            kit, enemy = (slots[3:], slots[:3]) if side else (slots[:3], slots[3:])
            assert kit == tuple(row['a_kit'])
            world = row['map'], rival, kit, enemy
            assert worlds.setdefault(seed, world) == world
            cell = scores.setdefault((seed, side), {})
            assert actor not in cell
            cell[actor] = {'a': 100, 'draw': 50, 'b': 0}[row['outcome']]
    assert len(worlds) == 1984 and len(scores) == 3968
    for seed, (m, rival, kit, _) in sorted(worlds.items()):
        for side in (0, 1):
            points = scores[seed, side]
            assert points.keys() == actors
            yield m, rival, kit, points


def estimate(counts, totals):
    n = int(counts.sum())
    assert n > 0 and counts.shape == totals.shape == (MAPS,)
    mean = float(totals.sum()) / n
    return mean, (totals - counts*mean) / n


def interval(mean, residual):
    return [mean, float(1.96 * np.linalg.norm(residual) * np.sqrt(MAPS/(MAPS-1)))]


def summarize(starts, comparisons, official):
    results = {}
    for rival in ('all', 'dc', 'k2'):
        label = 'other' if rival == 'all' else 'other/' + rival
        rows = [(m, kit, p) for m, r, kit, p in starts if rival in ('all', r)]
        maps = np.array([m for m, _, _ in rows])
        diffs = {(a, b): np.array([p[a]-p[b] for _, _, p in rows]) for a, b in comparisons}
        panel = results[rival] = {}
        for split, abilities in SPLITS.items():
            hit = np.array([not abilities.isdisjoint(kit) for _, kit, _ in rows])
            cells = panel[split] = {}
            estimates = {}
            for group, mask in [('all', np.ones_like(hit)), ('none', ~hit), ('any', hit)]:
                counts = np.bincount(maps[mask], minlength=MAPS)
                assert not (counts % 2).any()
                if group == 'all':
                    assert (counts == (32 if rival == 'all' else 16)).all()
                effects = {}
                for (a, b), diff in diffs.items():
                    totals = np.bincount(maps[mask], weights=diff[mask], minlength=MAPS)
                    key = a + '-' + b
                    estimates[group, key] = estimate(counts, totals)
                    effects[key] = interval(*estimates[group, key])
                    if group == 'all':
                        np.testing.assert_allclose(effects[key], official[label][a]['minus_pp'][b],
                                                   atol=1e-10, rtol=0)
                cells[group] = dict(starts=int(counts.sum()), worlds=int(counts.sum()//2),
                                    maps=int(np.count_nonzero(counts)), effects_pp=effects)
            contrast = cells['none_minus_any_pp'] = {}
            for key in cells['all']['effects_pp']:
                x, u = estimates['none', key]
                y, v = estimates['any', key]
                contrast[key] = interval(x-y, u-v)
    return results


def report(panel, training, pin, receipt, score):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU only with assertions enabled')
    if panel == 'kc16':
        import check_kc16 as v
        context = nullcontext()
    elif panel in ('kc13', 'kc15'):
        if panel == 'kc13':
            import check_kc13 as audit
        else:
            import check_kc15 as audit
        v, context = audit.v, audit.bind()
    else:
        raise ValueError('unsupported panel')
    comparisons = PAIRS + EXTRA[panel]
    actors = set().union(*comparisons)
    with context:
        root = v.ROOT
        assert root.name == panel and v.c.sha(root/'score.json') == score
        v.verify(training, pin, receipt)
        plan, closure, result = [v.c.load(root/(k+'.json')) for k in ('plan', 'receipt', 'score')]
        starts = list(paired(v.batches(root, plan, closure), actors))
        groups = summarize(starts, comparisons, result['groups'])
        assert v.c.sha(root/'score.json') == score and v.c.sha(root/'receipt.json') == receipt
        assert v.c.sha(v.KS/'complete.json') == training
    return dict(panel=panel, training=training, pin=pin, receipt=receipt, score=score,
                source=v.c.sha(Path(__file__)), groups=groups)


if __name__ == '__main__':
    print(json.dumps(report(*sys.argv[1:]), indent=2, allow_nan=False))
