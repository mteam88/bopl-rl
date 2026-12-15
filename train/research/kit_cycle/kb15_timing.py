"""Timing sensitivity on the sealed matched histories. No policy calls."""
from pathlib import Path
import json
import os
import sys

import numpy as np

import kb15_pairs as p
from kb15_pairs import h, k, need, q, study

DESIGN = '977b562f9ea4d4660dbaa22d8781a7c4d5f7ac3a4355e89bdd970f7291d3b9f8'
REPORT = '6ade9c46283c6e0d23771f2da17a9eb1b6e8942af581992f4ed954c7ccb26d21'


def summarize(pairs, prob):
    effects = p.effects(prob)
    delta = pairs[:, 7]-pairs[:, 6]
    values = {key:effects[key] for key in ('gap', 'aim', 'other', 'memory')}
    groups = {}
    for name, take in dict(all=np.ones(len(delta), bool), earlier=delta < 0,
                           equal=delta == 0, later=delta > 0).items():
        levels = pairs[take, 1]
        mean = q.estimate(levels, delta[take])
        groups[name] = dict(n=len(levels), maps=len(set(levels)),
                            decisions=[x/100 for x in q.display(mean)] if mean is not None else None,
                            pp={key:q.display(q.estimate(levels, x[take])) for key, x in values.items()})
    return groups


def report(prior, folder, seal):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd() == h.ROOT and Path(sys.prefix) == study.A/'venv'
         and not any(s.startswith('BOPL') for s in os.environ) and os.getenv('NVIDIA_TF32_OVERRIDE') == '0',
         'environment')
    k.guard()
    plan, meta = p.pins(prior)
    path = study.HERE/'kb15_pairs.json'
    close, queries = folder/'complete.json', folder/'pairs.npz'
    need(h.sha(study.HERE/'KB15_TIMING.md') == DESIGN and h.sha(path) == REPORT
         and h.sha(close) == seal, 'seals')
    original = h.read(path)
    receipt = h.read(close)
    need(original == dict(receipt, groups=original['groups'], replay=seal) and
         all(receipt[key] == val for key, val in meta.items()) and h.sha(queries) == receipt['query'], 'receipt')
    with np.load(queries, allow_pickle=False) as z:
        pairs, prob = z['pairs'], z['prob']
    need(p.summarize(pairs, prob) == original['groups'], 'summary')
    groups = summarize(pairs, prob)
    need(groups['equal']['n'] == 11 and h.sha(close) == seal and h.sha(queries) == receipt['query']
         and p.pins(prior) == (plan, meta), 'coverage or drift')
    return dict(design=DESIGN, source=h.sha(Path(__file__)), replay=seal, report=REPORT, groups=groups)


if __name__ == '__main__':
    print(json.dumps(report(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]), indent=2, allow_nan=False))
