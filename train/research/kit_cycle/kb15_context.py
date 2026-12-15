"""Post hoc split of the KB15 companion response and a common-history comparison."""
import json
from pathlib import Path
import sys

import numpy as np

import kb15_history as q

REPORT = 'c67a34a6ae9906909ea286c0cee0e469f3cd3cbc778ba8ee0aa18afb05c276ef'


def explain(levels, jump, prob):
    # Holding the jump group fixed, off and on each give a companion effect.
    off = prob[:, 1]-prob[:, 0]
    on = prob[:, 3]-prob[:, 2]
    def by_group(x):
        return [q.estimate(levels[jump == j], x[jump == j]) for j in range(2)]
    def gap(x):
        lo, hi = by_group(x)
        return hi-lo
    response = sum(by_group(on-off))/2
    composition = gap((on+off)/2)
    total = gap(np.where(jump, on, off))
    np.testing.assert_allclose(response+composition, total, rtol=0, atol=1e-14)
    # Column 5 sets all prior three jump inputs to 0,0,1 (chronological),
    # and all ability bits to zero except Roll at the first request.
    lo, hi = by_group(prob[:, 5])
    return dict(n=len(levels), maps=len(np.unique(levels)), jump_on=int(jump.sum()),
                jump_off_maps=len(np.unique(levels[jump == 0])), jump_on_maps=len(np.unique(levels[jump == 1])),
                pp=dict(total=q.display(total), response=q.display(response), composition=q.display(composition),
                        common_off_group=q.display(lo), common_on_group=q.display(hi), common_gap=q.display(hi-lo)))


def report(folder, seal):
    q.k.guard()
    plan, meta = q.pins()
    path = q.study.HERE/'kb15_history.json'
    assert q.h.sha(path) == REPORT
    registered = q.h.read(path)
    manifest = folder/'complete.json'
    assert q.h.sha(manifest) == seal == registered['replay']
    data = q.h.read(manifest)
    assert all(data[key] == val for key, val in meta.items())
    assert data['files'] == registered['files']
    hashes = q.h.read(q.study.OUT/'complete.json')['batches']
    rows = []
    for name, _, rival, order, kw, _ in plan['tasks']:
        q.k.guard()
        tape = next(q.prefixes(name, hashes))
        levels = np.array([m['map'] for m in q.k.native(kw, rival)[0]])
        roots = q.study.roots(tape, q.study.metrics.ORDERS[order])[0]
        i = np.flatnonzero(roots >= 0)
        jump = tape[roots[i], i, 1] & 1
        src = folder/f'{rival}_{order}.npz'
        assert q.h.sha(src) == data['files'][src.name]
        with np.load(src, allow_pickle=False) as z:
            rows.append((rival, levels[i], jump, z['prob'][i]))
    groups = {}
    for group in ('all', *q.k.RIVALS):
        selected = [row[1:] for row in rows if group in ('all', row[0])]
        groups[group] = explain(*(np.concatenate(x) for x in zip(*selected, strict=True)))
        assert groups[group]['n'] == registered['groups'][group]['n']
    np.testing.assert_allclose(groups['all']['pp']['total'],
                               registered['groups']['jump1_minus_jump0']['pp']['observed'], atol=1e-12, rtol=0)
    assert q.h.sha(manifest) == seal and q.pins() == (plan, meta)
    return dict(source=q.h.sha(Path(__file__)), report=REPORT, replay=seal, groups=groups)


if __name__ == '__main__':
    assert __debug__ and sys.dont_write_bytecode and Path(sys.prefix) == q.study.A/'venv'
    assert q.os.getenv('NVIDIA_TF32_OVERRIDE') == '0' and not any(n.startswith('BOPL') for n in q.os.environ)
    print(json.dumps(report(Path(sys.argv[1]), sys.argv[2]), indent=2, allow_nan=False))
