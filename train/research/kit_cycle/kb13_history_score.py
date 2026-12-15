"""Paired probability changes for a complete KB13 fixed-history replay."""
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np

import kb13_history as study
from kb13_history import C, P, PILOTS, RIVALS, STAGES, TIMES, h, k, need, q

SOURCE = 'c3352d7bbb8178aac32c5914ff4e9d6660de6e024491f05bcaac2bec5c9314c9'
RESET = '6166e59f2f0f979f1fefec33246ee5ce5fb90c8a8343fb91efd7d76603e3f955'


def effects(values):
    """Bits 1, 2, 4 select opposing ability fields, other inputs and carry."""
    v = values.T
    pieces = np.zeros((3, len(values)))
    for order in permutations(range(3)):
        state = 0
        for bit in order:
            new = state | (1 << bit)
            pieces[bit] += (v[new]-v[state])/6
            state = new
    np.testing.assert_allclose(pieces.sum(0), v[7]-v[0], atol=1e-12, rtol=0)
    random, counter = v[1]-v[0], v[7]-v[6]
    return dict(random=v[0], counter=v[7], natural=v[7]-v[0],
                fixed_random=random, fixed_counter=counter, fixed=(random+counter)/2,
                fixed_abs=(np.abs(random)+np.abs(counter))/2,
                id_only=((v[8]-v[0])+(v[7]-v[9]))/2,
                share_abilities=pieces[0], share_other=pieces[1], share_memory=pieces[2])


def estimate(levels, v, counts):
    d = 100*np.bincount(levels, weights=v, minlength=124)
    mean = d.sum()/counts.sum()
    width = 1.96*np.sqrt(124/123)*np.linalg.norm(d-mean*counts)/counts.sum()
    return [float(mean), float(width)]


def summarize(levels, stages, values, samples):
    all_counts = np.bincount(levels, minlength=124)
    need(len(all_counts) == 124 and (all_counts == len(levels)//124).all(), 'panel balance')
    need((~stages[:, 1:5] | stages[:, :4]).all() and
         (~stages[:, 5:7] | stages[:, 4:5]).all() and
         np.array_equal(stages[:, 7], stages[:, 5] & stages[:, 6]), 'eligibility')
    result = dict(counts=dict(zip(STAGES, stages.sum(0).tolist(), strict=True)))
    for name in ('eligible', 'ready', 'quiet', 'ready_quiet'):
        keep = stages[:, STAGES.index(name)]
        if not keep.any():
            continue
        m = levels[keep]
        counts = np.bincount(m, minlength=124)
        draws = samples[keep].astype(int)
        row = result[name] = dict(maps=int(np.count_nonzero(counts)), roll_draws=draws.sum(0).tolist(),
                                  sampled_roll_pp=estimate(m, draws[:, 1]-draws[:, 0], counts))
        for j, ability in enumerate(('roll', 'any_ability')):
            changes = effects(values[keep, :, j])
            stats = row[ability] = {key: estimate(m, v, counts) for key, v in changes.items()}
            stats['fixed_per_start'] = estimate(m, changes['fixed'], all_counts)
    return result


def load_pair(folder, receipt, tasks, pilot, rival, index, kit):
    path = folder/f'{pilot}_{rival}_{index}.npz'
    need(h.sha(path) == receipt['files'][path.name], 'query archive')
    with np.load(path, allow_pickle=False) as data:
        levels, stages, values, samples, packets = (data[k] for k in
            ('levels', 'stages', 'probabilities', 'sampled', 'live_packets'))
    shape = len(TIMES), 248
    need(stages.shape == (*shape, len(STAGES)) and stages.dtype == bool and samples.dtype == bool
         and samples.shape == (*shape, 2) and values.shape == (*shape, 10, 2)
         and np.isfinite(values).all() and (values >= 0).all() and (values <= 1.000001).all()
         and (values[:, :, :, 0] <= values[:, :, :, 1]+1e-12).all()
         and not values[~stages[:, :, 4]].any(), 'query data')
    tapes = []
    for mode in q.metrics.CONDITIONS:
        name = f'{rival}_{mode}_{index}_{pilot}'
        task = tasks[name]
        want = np.array([r['map'] for r in k.native(task[4], rival)[0]])
        np.testing.assert_array_equal(levels, want)
        with np.load(q.OUT/(name+'.npz'), allow_pickle=False) as source:
            tapes.append(source['tape'][:60])
    x = np.stack(tapes)
    np.testing.assert_array_equal(packets, (x[:, :, :, 22] >= 0).sum((1, 2)))
    for j, t in enumerate(TIMES):
        buttons = x[:, t, :, 1].T
        np.testing.assert_array_equal(samples[j], (buttons & (2 << kit.index(16))) != 0)
        expected = study.stages(x, t, kit, stages[j, :, STAGES.index('eligible')])
        np.testing.assert_array_equal(stages[j], expected)
    return levels, stages, values, samples, int(packets.sum())


def report(folder, seal):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd() == h.ROOT and Path(sys.prefix) == q.A/'venv',
         'environment')
    k.guard()
    close = folder/'complete.json'
    need(h.sha(close) == seal and h.sha(Path(study.__file__)) == SOURCE, 'query seal')
    receipt = h.read(close)
    need((receipt['pin'], receipt['seal'], receipt['source']) == (P, C, SOURCE)
         and len(receipt['files']) == 36, 'query manifest')
    study.audit.verify(P, C)
    plan = q.spec()
    need(q.digest(plan) == P, 'plan')
    tasks = {row[0]: row for row in plan['tasks']}
    original = Path(__file__).with_name('kb13_cues.json')
    need(h.sha(original) == RESET, 'reset reference')
    reset = h.read(original)['groups']
    groups, total = {}, 0
    for pilot in PILOTS:
        k.guard()
        records = {(r, i): load_pair(folder, receipt, tasks, pilot, r, i, kit)
                   for r in RIVALS for i, kit in enumerate(q.metrics.ORDERS)}
        total += sum(row[-1] for row in records.values())
        for panel in ('all', *RIVALS):
            rows = [v for (r, _), v in records.items() if panel in ('all', r)]
            levels = np.concatenate([v[0] for v in rows])
            results = groups.setdefault(panel, {})[pilot] = {}
            for j, t in enumerate(TIMES):
                stats = summarize(levels, *(np.concatenate([v[f][j] for v in rows]) for f in (1, 2, 3)))
                if t == 0:
                    ref = reset[panel]['pilots'][pilot]['pp']
                    need(stats['counts']['eligible'] == len(levels), 'reset support')
                    for ability in ('roll', 'any_ability'):
                        for key in ('fixed', 'natural'):
                            np.testing.assert_allclose(stats['eligible'][ability][key], ref[ability],
                                                       atol=1e-10, rtol=0)
                results[t] = stats
    need(h.sha(close) == seal and h.sha(q.OUT/'complete.json') == C, 'drift')
    return dict(pin=P, seal=C, source=SOURCE, reader=h.sha(Path(__file__)), replay=seal,
                live_packets=total, groups=groups)


if __name__ == '__main__':
    print(json.dumps(report(Path(sys.argv[1]), sys.argv[2]), allow_nan=False, indent=2))
