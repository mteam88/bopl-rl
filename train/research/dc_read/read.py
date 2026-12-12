"""Exploratory DC01 accounting. No simulator launches, selection or new tests of efficacy."""
from collections import Counter
from hashlib import sha256
from math import sqrt
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import nct

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dc_panel import score as s

PIN = '4b14178b59b984a84c7e7dc200f06f3b1ef3261a70ed8357683a3ca3f75ce6a1'
FIELDS = ('score', 'early', 'mid', 'late', 'early_win', 'early_loss', 'late_rate')


def parts(score, ticks):
    early, late = ticks <= 600, ticks >= 6960
    net = score - .5
    return (score, net * early, net * (not early and not late), net * late,
            early and score == 1, early and score == 0, late)


def overlap(kit, family):
    return max(sum((Counter(kit) & Counter(k)).values()) for k in family)


def precision(d):
    # Each entry is one map x stratum x kit draw, averaged over actors, rivals and seats.
    x = d.reshape(len(s.MAPS), 2, 4)
    within = x.var(axis=2, ddof=1).mean()
    observed = x.mean(axis=(1, 2)).var(ddof=1)
    persistent = observed - within / 8
    sensitivity = {}
    for k in (2, 4, 8, 16):
        sd = sqrt(max(0., persistent) + within / (2 * k))
        power = nct.sf(s.Z, len(s.MAPS)-1, .02 * sqrt(len(s.MAPS)) / sd) if sd else 1.
        sensitivity[str(k)] = dict(sd=sd, marginal_power=float(power))
    return dict(observed_sd=sqrt(observed), within_var=float(within), persistent_var=float(persistent),
                clipped_var=max(0., float(persistent)), by_draws_per_stratum=sensitivity)


def describe(rows, kits, family, reference):
    # Re-run frozen pairing/coverage checks, even on synthetic inputs. Kits keyed by map, not row order.
    replay = s.score(rows)
    if any(replay[k] != reference[k] for k in ('contrasts', 'reattack', 'decisions')):
        raise ValueError('reference drift')
    cubes = {(p, a, b): np.zeros((len(s.MAPS), len(blocks), len(FIELDS)))
             for p, blocks in s.BLOCKS.items() for a, b in s.matchups(p)}
    for r in rows:
        cube = cubes[r['panel'], r['pilot'], r['rival']]
        cube[r['map'], r['block']] += np.array(parts(r['score'], r['ticks'])) / 2

    def avg(p, pilots, rivals):
        return np.mean([cubes[p, a, b] for a in pilots for b in rivals], axis=0)

    def summarize(x):
        v = x.reshape(-1, len(FIELDS)).mean(axis=0)
        if not (np.isclose(v[0], v[1:4].sum()) and np.isclose(v[1], (v[4]-v[5])/2)):
            raise ValueError('nonadditive contrast')
        return dict(zip(FIELDS, map(float, v), strict=True))

    out = {}
    for panel, rivals in s.RIVALS.items():
        b, g, r = (avg(panel, aa, rivals) for aa in (s.BASE, s.G, s.R))
        deltas = {'g_minus_b': g-b, 'r_minus_g': r-g, 'r_minus_b': r-b}
        for name, x in deltas.items():
            if x[..., 0].mean(axis=1).tolist() != reference['contrasts'][panel][name]['map_deltas']:
                raise ValueError('wrong map weights')

        def group(mask):
            return dict(worlds=int(mask.sum()), maps=int(mask.any(axis=1).sum()),
                        **{k: summarize(v[mask]) for k, v in deltas.items()})

        out[panel] = {'all': group(np.ones(b.shape[:2], bool))}
        if panel == 'broad':
            levels = np.array([[overlap(kits[m, j], family) for j in range(8)] for m in s.MAPS])
            for tag, select in [('all', np.ones_like(levels, bool)), ('random', np.arange(8) < 4),
                                ('authored', np.arange(8) >= 4)]:
                for level, idx in [('all', levels >= 0), ('any', levels > 0),
                                   *((str(n), levels == n) for n in range(4))]:
                    mask = idx & select
                    if mask.any() and (tag, level) != ('all', 'all'):
                        out[panel][tag + '/' + level] = group(mask)
            out['planning'] = precision((r-g)[..., 0])
        else:
            dr = r - avg(panel, s.R, s.G)
            db = b - avg(panel, s.BASE, s.G)
            out['defense'] = {k: summarize(x) for k, x in
                              [('gain_vs_r', dr), ('gain_vs_b', db), ('interaction', dr-db)]}
            if any(v['score'] != reference['reattack'][k] for k, v in out['defense'].items()):
                raise ValueError('wrong reattack weights')
    return out


def main():
    if os.getenv('CUDA_VISIBLE_DEVICES') != '' or os.getenv('NVIDIA_TF32_OVERRIDE') != '0' or any(
            k.startswith('BOPL') for k in os.environ):
        raise ValueError('need clean CUDA-hidden environment, TF32 off')
    from dc_run import run as outer
    from dc_eval import run as ev
    from dc_panel import fixture as f
    if not (ev.OUT / 'summary.json').is_file():
        raise ValueError('panel not closed')
    report = ev.verify(outer.panel(outer.s.freeze()), PIN, outer.verify_train)
    digest = sha256()
    kits, rows = {}, []
    for name, label, a, b, kw in f.batches():
        data = (ev.OUT / f'{name}.jsonl').read_bytes()
        for raw in f.p.validated(data, f.PATHS[a], f.PATHS[b], kw):
            row = f.p.compact(label, raw)
            digest.update(f.canonical(row))
            rows.append(row)
            if row['panel'] == 'broad':
                slot = 3 * row['seat']
                kit = raw['kits'][slot:slot+3]
                if kit != raw['a_kit'] or kits.setdefault((row['map'], row['block']), kit) != kit:
                    raise ValueError('pilot kit drift')
    if digest.hexdigest() != report['scored_sha256']:
        raise ValueError('score stream changed')
    stats = describe(rows, kits, f.rsp.pins()['kits'][f.p.FAMILY], report)
    print(f.canonical(dict(scored_sha256=digest.hexdigest(), **stats)).decode(), end='')


if __name__ == '__main__':
    main()
