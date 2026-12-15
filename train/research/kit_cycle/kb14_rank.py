"""Exploratory ranking of closed KB14 edits. Run only after independent review."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import check_kb14 as audit
import kb13_history as history
import kb14 as study
from kb14 import h, k, need, torch

P = '26438da48fdaf4e6c775774d2731f8c0ca6ad0950b008c3a7197f2e2d78f8a04'
HISTORY = 'c3352d7bbb8178aac32c5914ff4e9d6660de6e024491f05bcaac2bec5c9314c9'
CUES = '3ec88c525ae5fd783bc27aeaefa514f0d4ce28afd2d74397e08467a0d8195a9d'
SCORE = {'a': 1., 'b': 0., 'draw': .5}
FIELDS = ('probability', 'immediate_base', 'immediate_early', 'later_base', 'delta')


def halves(p, eligible):
    """Last axis is rotation. Give tied rotations identical fractional weights."""
    n = eligible.sum(-1, keepdims=True)
    keep = eligible & (n >= 2)
    other = eligible[..., None, :]
    above = ((p[..., None, :] > p[..., :, None]) & other).sum(-1)
    same = ((p[..., None, :] == p[..., :, None]) & other).sum(-1)
    high = np.clip((n/2-above)/np.maximum(same, 1), 0, 1)*keep
    low = keep-high
    np.testing.assert_allclose(high.sum(-1), low.sum(-1), rtol=0, atol=1e-12)
    return high, low, int(((same > 1) & keep).any(-1).sum())


def ratio(d, n):
    """Map totals, including empty maps. Return percentage points and 1.96 SE."""
    need(d.shape == n.shape == (124,), 'maps')
    if not n.sum():
        return None
    mean = d.sum()/n.sum()
    width = 1.96*np.sqrt(124/123)*np.linalg.norm(d-mean*n)/n.sum()
    return [100*mean, 100*width]


def summarize(panel):
    # Rows outside the edit population are NaN, even if the archive placeholder is 0.
    p = panel[..., 0]
    eligible = np.isfinite(p)
    high, low, ties = halves(p, eligible)
    sizes = np.bincount(eligible.sum(-1).ravel(), minlength=7)
    result = dict(starts=p.size, edits=int(eligible.sum()), sets_by_size=sizes.tolist(),
                  tied_sets=ties, omitted_edits=int(sizes[1]), half_mass=float(high.sum()))
    assigned = np.full(124, p.size//124)
    mass = high.sum((1, 2, 3))
    for field, values in zip(FIELDS, np.moveaxis(panel, -1, 0), strict=True):
        x = np.where(eligible, values, 0)
        hi, lo = [(w*x).sum((1, 2, 3)) for w in (high, low)]
        result[field+'_pct'] = dict(high=ratio(hi, mass), low=ratio(lo, mass),
                                     difference=ratio(hi-lo, mass))
        if field == 'delta':
            result['per_start_pp'] = dict(high=ratio(hi, assigned), low=ratio(lo, assigned),
                                           difference=ratio(hi-lo, assigned),
                                           over_uniform=ratio((hi-lo)/2, assigned))
    return result


def score(records, queries):
    shape = (124, 2, 2, 6)
    data = np.full((*shape, len(FIELDS)), np.nan)
    seen = set()
    for row in records:
        m, rival, side, order = (row[f] for f in ('map', 'rival', 'side', 'order'))
        key = m, rival, side, order
        need(key in queries and key not in seen and tuple(row['kit']) == study.metrics.ORDERS[order],
             'lane mismatch')
        seen.add(key)
        root, p = queries[key]
        need(row['root'] == root and root in (-1, 31) and 0 <= p <= 1.000001, 'query')
        if root == -1:
            need(p == 0, 'ineligible')
            continue
        base, early = row['base'], row['early']
        j = 12+row['kit'].index(16)
        data[m, k.RIVALS.index(rival), side, order] = (
            p, base['tape'][31, j] > 0, early['tape'][31, j] > 0,
            (base['tape'][32:60, j] > 0).any(), SCORE[early['outcome']]-SCORE[base['outcome']])
    need(len(seen) == len(queries) == 2976, 'incomplete')
    return dict(all=summarize(data), **{r: summarize(data[:, i:i+1]) for i, r in enumerate(k.RIVALS)})


@torch.inference_mode()
def replay(plan, hashes):
    queries, arrays = {}, {}
    actor = k.actors(plan['paths'])['mixed']['actor']
    with TemporaryDirectory() as tmp, patch.object(history, 'TIMES', (31,)):
        lib = k.library(Path(tmp))
        for name, _, rival, order, kw, encoded in plan['tasks']:
            k.guard()
            meta, tasks = k.native(kw, rival)
            need(k.r.sha256(bytes(tasks)).hexdigest() == encoded, 'schedule')
            path = study.OUT/(name+'_base.npz')
            need(h.sha(path) == hashes[path.stem], 'archive')
            with np.load(path, allow_pickle=False) as archive:
                tape = archive['tape'][:32].copy()
            probe = history.Playback(tape, actor)
            game = k.play(lib, kw, rival, actors=(probe, history.Playback(tape)), steps=32)
            need(np.array_equal(tape, game['tape']) and tuple(probe.frames) == (31,), 'prefix')
            _, legal, _, raw = probe.frames[31]
            kit = study.metrics.ORDERS[order]
            roots, _ = study.roots(tape, kit)
            keep = roots == 31
            p = arrays[name] = np.zeros(248)
            if keep.any():
                p[keep] = history.probabilities(actor.policy, raw, legal, kit.index(16), keep)[:, 0]
            for lane, row in enumerate(meta):
                key = row['map'], rival, row['side'], order
                need(key not in queries and row['seed'] == kw['seed_base']+lane//2, 'world')
                queries[key] = int(roots[lane]), p[lane]
    return queries, arrays


def report(pin, seal, primary, target):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd() == h.ROOT
         and Path(sys.prefix) == study.A/'venv', 'python')
    need(pin == P and not any(x.startswith('BOPL') for x in os.environ)
         and os.getenv('NVIDIA_TF32_OVERRIDE') == '0', 'environment or pin')
    k.guard()
    torch.set_float32_matmul_precision('highest')
    path = Path(target).resolve()
    need(Path('/tmp') in path.parents and not path.exists(), 'fresh scratch')
    source = h.sha(Path(__file__))
    need(h.sha(Path(history.__file__)) == HISTORY and h.sha(Path(history.cues.__file__)) == CUES,
         'replay sources')
    done = study.OUT/'complete.json'
    need(h.sha(done) == seal and h.sha(study.OUT/'report.json') == primary, 'primary seals')
    need(audit.verify(pin, seal)['report'] == primary, 'primary reconstruction')
    plan = study.spec()
    need(study.digest(plan) == pin and h.read(study.OUT/'plan.json') == plan, 'plan')
    hashes = h.read(done)['batches']
    queries, arrays = replay(plan, hashes)
    groups = score(audit.records(hashes), queries)
    k.guard()
    need(study.spec() == plan and h.sha(done) == seal and h.sha(study.OUT/'report.json') == primary
         and source == h.sha(Path(__file__)), 'drift')
    with path.open('xb') as f:
        np.savez(f, **arrays)
    return dict(pin=pin, seal=seal, primary=primary, reader=source, queries=h.sha(path), groups=groups)


if __name__ == '__main__':
    print(json.dumps(report(*sys.argv[1:]), indent=2, allow_nan=False))
