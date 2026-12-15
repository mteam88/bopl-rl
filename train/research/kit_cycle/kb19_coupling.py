"""Supplement to KB19 feasibility. Check the actual noise and integrate over fresh aim noise."""
import json
from pathlib import Path
import sys

import numpy as np

from kb19_aim import EXPECTED, h, k, need, pins, prior, torch


def mismatch(prob):
    """Lorberbom et al., 2021, Proposition 1. Impossible in either arm means zero joint mass."""
    p, q = prob.astype(np.float64)
    need(np.isfinite(prob).all() and (prob >= 0).all() and min(p.sum(), q.sum()) > 0, 'mass')
    both = (p > 0) & (q > 0)
    ratios = np.maximum(p / p[both, None], q / q[both, None])
    same = (1/ratios.sum(1)).sum()
    tv = .5*np.abs(p/p.sum()-q/q.sum()).sum()
    need(tv-1e-12 <= 1-same <= 1, 'variation bound')
    return max(0., 1-same)


def check_noise(times, lanes, aims, prob, rng):
    # The number and position of other lanes matter, even when only one edit is tested.
    for t in np.unique(times[lanes]):
        at = times[lanes] == t
        need((rng[at] == rng[at][0]).all(), 'same draw')
        gen = torch.Generator().set_state(torch.from_numpy(rng[at][0]))
        noise = torch.empty(len(times), 256, dtype=torch.float32).exponential_(1, generator=gen)
        observed = (torch.from_numpy(prob[at])/noise[lanes[at], None]).argmax(-1)
        need(np.array_equal(observed.numpy(), aims[at]), 'exponential race')


def main(folder, seal, report, digest):
    k.guard()
    plan, source = pins()
    path = folder/'complete.json'
    need(h.sha(path) == seal and h.sha(report) == digest, 'external seals')
    receipt, scored = h.read(path), h.read(report)
    need(receipt == dict(**source, **EXPECTED, files=receipt['files']) and len(receipt['files']) == 12
         and scored == dict(**receipt, replay=seal, groups=scored['groups']), 'provenance')
    rows = []
    for _, _, rival, order, kw, encoded in plan['tasks']:
        meta, assignment = k.native(kw, rival)
        need(k.r.sha256(bytes(assignment)).hexdigest() == encoded, 'assignment')
        archive = folder/f'{rival}_{order}.npz'
        need(h.sha(archive) == receipt['files'][archive.name], 'archive')
        with np.load(archive, allow_pickle=False) as z:
            data = dict(z)
        check_noise(**data)
        for lane, (a, b), pair in zip(data['lanes'], data['aims'], data['prob'], strict=True):
            rows.append((meta[lane]['map'], a != b, mismatch(pair)))
    levels = np.array([row[0] for row in rows])
    actual, expected = np.array([row[1:] for row in rows]).T
    need(len(rows) == EXPECTED['edits'] and actual.sum() == scored['groups']['all']['changed'], 'coverage')
    result = {key:prior.display(prior.estimate(levels, value)) for key, value in
              [('actual_pp', actual), ('expected_pp', expected), ('actual_minus_expected_pp', actual-expected)]}
    need(h.sha(path) == seal and h.sha(report) == digest and pins() == (plan, source), 'drift')
    print(json.dumps(dict(replay=seal, report=digest, source=h.sha(Path(__file__)), edits=len(rows),
                          draws=2*len(rows), **result), indent=2, allow_nan=False))


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4])
