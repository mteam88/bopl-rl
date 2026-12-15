"""Recompute KB13 memory under a different opposing kit on a fixed tape."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import kb13_history as s
from kb13_history import P, C, RIVALS, h, k, need, q, torch
from kb13_history_score import estimate, SOURCE

H = 'ef9a21d19abdc250840d06fd8703058a952ce9310d73808f56a3c0032bd65c23'
READER = '7ccd685f0f4a9d9904577e2626c006b9e043673fac4569c729cc21d775ce7c0f'
T = 31


@torch.inference_mode()
def query(policy, pair, kit):
    levels = pair[0][2]
    np.testing.assert_array_equal(levels, pair[1][2])
    slots = []
    valid = np.ones(len(levels), bool)
    for t in range(T+1):
        (ia, va), (ib, vb) = [s.slot_indices(frames[t][0], enemy) for _, frames, _, enemy in pair]
        valid &= va & vb
        slots.append((ia, ib))
    flags = s.stages(np.stack([v[0] for v in pair]), T, kit, valid)
    ready, quiet = flags[:, 5], flags[:, 7]
    probs = np.zeros((len(levels), 8))
    for b, (_, frames, _, _) in enumerate(pair):
        def swapped(t):
            return s.substitute(frames[t][0], pair[1-b][1][t][0], slots[t][b],
                                slots[t][1-b], ready, s.FIELDS)
        # The original carry already includes all natural observations. Recompute
        # the other one independently. Neither changed state enters the player.
        alt = policy.initial(len(levels))
        for t in range(T):
            _, alt = policy.step_raw(torch.from_numpy(swapped(t)), alt)
        obs, mask, orig, _ = frames[T]
        for past, mem in ((b, orig), (1-b, alt)):
            for current, x in ((b, obs), (1-b, swapped(T))):
                raw, _ = policy.step_raw(torch.from_numpy(x), mem)
                probs[ready, 4*b+2*past+current] = s.probabilities(
                    policy, raw, mask, kit.index(16), ready)[:, 0]
    return dict(levels=levels, ready=ready, quiet=quiet, probs=probs)


def check_overlap(row, prior, receipt, name):
    path = prior/f'mixed_{name}'
    need(h.sha(path) == receipt['files'][path.name], 'previous archive')
    with np.load(path, allow_pickle=False) as ref:
        np.testing.assert_array_equal(row['levels'], ref['levels'])
        t = s.TIMES.index(T)
        ready = row['ready']
        need((~ready | ref['stages'][t, :, 5]).all(), 'support')
        np.testing.assert_array_equal(row['quiet'], ready & ref['stages'][t, :, 7])
        for col in (0, 1, 6, 7):
            np.testing.assert_array_equal(row['probs'][ready, col], ref['probabilities'][t, ready, col, 0])


def run(prior, target):
    need(Path('/tmp') in target.resolve().parents and not target.exists(), 'fresh scratch')
    need(h.sha(prior/'complete.json') == H, 'previous seal')
    receipt = h.read(prior/'complete.json')
    need((receipt['pin'], receipt['seal'], receipt['source']) == (P, C, SOURCE), 'previous inputs')
    plan = q.spec()
    need(q.digest(plan) == P and plan == h.read(q.OUT/'plan.json'), 'KB13 plan')
    done = h.read(q.OUT/'complete.json')
    tasks = {row[0]: row for row in plan['tasks']}
    actor = k.actors({'mixed': plan['paths']['mixed']})['mixed']['actor']
    source = h.sha(Path(__file__))
    target.mkdir(mode=0o700)
    files = {}
    with TemporaryDirectory() as tmp:
        lib = k.library(Path(tmp))
        for rival in RIVALS:
            for i, kit in enumerate(q.metrics.ORDERS):
                k.guard()
                # Reuse the original parity checks at every frame in this process.
                with patch.object(s, 'TIMES', tuple(range(T+1))):
                    pair = [s.replay(lib, actor, tasks[f'{rival}_{mode}_{i}_mixed'], done)
                            for mode in q.metrics.CONDITIONS]
                row = query(actor.policy, pair, kit)
                del pair
                name = f'{rival}_{i}.npz'
                check_overlap(row, prior, receipt, name)
                np.savez(target/name, **row)
                files[name] = h.sha(target/name)
    need(len(files) == 12 and h.sha(Path(__file__)) == source and h.sha(prior/'complete.json') == H
         and h.sha(q.OUT/'complete.json') == C and q.spec() == plan, 'drift')
    with (target/'complete.json').open('x') as stream:
        json.dump(dict(pin=P, seal=C, prior=H, source=source, files=files), stream, sort_keys=True)
    print(h.sha(target/'complete.json'))


def contrasts(probs):
    p = probs.T
    natural = p[7]-p[0]
    fixed = ((p[1]-p[0])+(p[7]-p[6]))/2
    left, right = p[3]-p[0], p[7]-p[4]
    joint = (left+right)/2
    return dict(natural=natural, fixed=fixed, joint=joint, joint_random=left, joint_counter=right,
                earlier=joint-fixed, remainder=natural-joint,
                interaction=((p[3]-p[2]-p[1]+p[0])+(p[7]-p[6]-p[5]+p[4]))/2)


def summarize(rows, subset):
    levels, keep, probs = (np.concatenate([r[field] for r in rows])
                           for field in ('levels', subset, 'probs'))
    total = np.bincount(levels, minlength=124)
    need(len(total) == 124 and (total == len(rows)*2).all() and keep.any(), 'map counts')
    m = levels[keep]
    counts = np.bincount(m, minlength=124)
    effects = contrasts(probs[keep])
    stats = {key: estimate(m, values, counts) for key, values in effects.items()}
    return dict(n=len(m), maps=int(np.count_nonzero(counts)), **stats,
                joint_per_start=estimate(m, effects['joint'], total))


def report(folder, seal):
    path = folder/'complete.json'
    need(h.sha(path) == seal, 'sequence seal')
    receipt = h.read(path)
    need((receipt['pin'], receipt['seal'], receipt['prior'], receipt['source']) ==
         (P, C, H, h.sha(Path(__file__))) and len(receipt['files']) == 12, 'receipt')
    data = {rival: [] for rival in RIVALS}
    for rival in RIVALS:
        for i in range(6):
            batch = folder/f'{rival}_{i}.npz'
            need(h.sha(batch) == receipt['files'][batch.name], 'sequence archive')
            with np.load(batch, allow_pickle=False) as archive:
                row = dict(archive)
            x = row['probs']
            need(x.shape == (248, 8) and ((x >= 0) & (x <= 1.000001)).all()
                 and not x[~row['ready']].any() and (~row['quiet'] | row['ready']).all(), 'probabilities')
            data[rival].append(row)
    groups = {}
    for panel in ('all', *RIVALS):
        rows = [r for name, records in data.items() if panel in ('all', name) for r in records]
        groups[panel] = {key: summarize(rows, key) for key in ('ready', 'quiet')}
    need(h.sha(path) == seal and h.sha(q.OUT/'complete.json') == C, 'drift')
    print(json.dumps(dict(**receipt, replay=seal, groups=groups), indent=2, allow_nan=False))


if __name__ == '__main__':
    need(__debug__ and sys.dont_write_bytecode and Path.cwd() == h.ROOT and Path(sys.prefix) == q.A/'venv'
         and not any(x.startswith('BOPL') for x in os.environ)
         and os.getenv('NVIDIA_TF32_OVERRIDE') == '0', 'environment')
    k.guard()
    torch.set_float32_matmul_precision('highest')
    need(h.sha(Path(s.__file__)) == SOURCE and h.sha(Path(sys.modules[estimate.__module__].__file__)) == READER,
         'previous implementation')
    s.audit.verify(P, C)
    mode, directory, arg = sys.argv[1:]
    if mode == 'replay':
        run(Path(directory), Path(arg))
    elif mode == 'score':
        report(Path(directory), arg)
    else:
        raise ValueError(mode)
