"""Matched off/on Roll queries. No hybrid reaches a simulator or another decision."""
from itertools import permutations
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import kb15_history as q
from kb15_history import h, history, k, need, study, torch

DESIGN = 'f8952690c9fce8b64bd1b51a7f9029e487888ef5e61ba47959f1060096f943ac'
SOURCE = 'c9de59c55673253756a366f42142c33a17f70a7cbc58d3fbd2c234fde739ed94'
REPORT = 'c67a34a6ae9906909ea286c0cee0e469f3cd3cbc778ba8ee0aa18afb05c276ef'
H = '925c296122e7261a079e75576191c7d8b77872ecb91ef00f50c8f345b15d8569'
AIM = q.PREV + np.array([0, 1, 2, 12, 13, 14, 19, 20, 21])


def pins(folder):
    plan, meta = q.pins()
    report = study.HERE/'kb15_history.json'
    close = folder/'complete.json'
    need(meta['source'] == SOURCE and h.sha(study.HERE/'KB15_PAIRS.md') == DESIGN
         and h.sha(report) == REPORT and h.sha(close) == H, 'history seals')
    receipt = h.read(close)
    need(all(receipt[key] == val for key, val in meta.items()) and
         dict(receipt, replay=H, groups=h.read(report)['groups']) == h.read(report), 'history receipt')
    for name, sha in receipt['files'].items():
        need(h.sha(folder/name) == sha, 'history query')
    return plan, dict(pin=q.P, seal=q.C, report=q.S, history=H, history_report=REPORT,
                      design=DESIGN, source=h.sha(Path(__file__)))


def matching(rows):
    # order, map, rival, lane, root, jump. Cartesian product within each stratum.
    order, level, rival, lane, root, jump = rows.T
    need(len(set(zip(order, rival, lane))) == len(rows) and np.isin(jump, (0, 1)).all(), 'starts')
    off, on = np.nonzero((order[:, None] == order) & (level[:, None] == level)
                         & (jump[:, None] == 0) & (jump == 1))
    return np.column_stack((order[off], level[off], rival[off], lane[off],
                            rival[on], lane[on], root[off], root[on]))


def capture(lib, actor, kw, rival, tape, roots, slot, ref):
    keep = roots >= 0
    probe = q.Probe(tape, actor, roots)
    with patch.object(history, 'TIMES', tuple(np.unique(roots[keep]+1))):
        played = k.play(lib, kw, rival, actors=(probe, history.Playback(tape)), steps=61)
    need(np.array_equal(played['tape'], tape) and np.array_equal(probe.seen, keep), 'base replay')
    obs, legal, carry, raw, updated = probe.next
    run = q.inspect(obs, tape, roots)
    policy = actor.policy
    y, z = policy.step_raw(torch.from_numpy(obs), carry)
    need(torch.equal(y[keep], raw[keep]) and torch.equal(z[:, keep], updated[:, keep]), 'frame drift')
    np.testing.assert_array_equal(history.probabilities(policy, y, legal, slot, keep)[:, 0], ref[keep, 6])
    common = q.change(obs, keep, slot, run, 2, 1)
    y, _ = policy.step_raw(torch.from_numpy(common), carry)
    np.testing.assert_array_equal(history.probabilities(policy, y, legal, slot, keep)[:, 0], ref[keep, 5])
    return torch.from_numpy(common), legal, carry


def collect(plan, folder, playback=None):
    hashes = h.read(study.OUT/'complete.json')['batches']
    frames, ends, rows = {}, {}, []
    live = 0
    for name, _, rival, order, kw, encoded in plan['tasks']:
        k.guard()
        meta, tasks = k.native(kw, rival)
        need(k.r.sha256(bytes(tasks)).hexdigest() == encoded, 'assignment')
        levels = np.array([m['map'] for m in meta])
        np.testing.assert_array_equal([m['side'] for m in meta], np.arange(248) % 2)
        kit = study.metrics.ORDERS[order]
        tape = next(q.prefixes(name, hashes))
        roots, _ = study.roots(tape, kit)
        live += int((tape[:, :, 22] >= 0).sum())
        r = k.RIVALS.index(rival)
        with np.load(folder/f'{rival}_{order}.npz', allow_pickle=False) as z:
            ref = z['prob']
        for i in np.flatnonzero(roots >= 0):
            rows.append((order, levels[i], r, i, roots[i], tape[roots[i], i, 1] & 1))
            ends[order, r, i] = ref[i, 5]
        if playback:
            frames[order, r] = capture(*playback, kw, rival, tape, roots, kit.index(16), ref)
    need(len(rows) == len(ends) == 898, 'eligibility')
    pairs = matching(np.array(rows))
    need(pairs.shape == (154, 8), 'matched support')
    expected = np.array([[ends[o, a, i], ends[o, b, j]] for o, _, a, i, b, j, _, _ in pairs])
    return pairs, expected, frames, live


def hybrids(policy, frames, pairs):
    prob = np.empty((len(pairs), 8))
    for order in np.unique(pairs[:, 0]):
        sel = pairs[:, 0] == order
        block = pairs[sel]
        slot = study.metrics.ORDERS[order].index(16)
        # Keep the original batch dimensions. Unused padding repeats the first pair.
        need(len(block) <= 248, 'batch size')
        keep = np.arange(248) < len(block)
        obs, masks, carry = (torch.cat(xs, dim=axis) for xs, axis in
                             zip(zip(frames[order, 0], frames[order, 1]), (0, 0, 1), strict=True))
        off, on = [np.pad(248*block[:, col]+block[:, col+1], (0, 248-len(block)), mode='edge')
                   for col in (2, 4)]
        legal = masks[off]
        need(torch.equal(legal[:, 256:272], masks[on, 256:272])
             and legal[:, 256:272].all().item(), 'button legality')
        for cell in range(8):
            x = obs[on if cell & 2 else off].clone()
            x[:, AIM] = obs[on if cell & 1 else off][:, AIM]
            raw, _ = policy.step_raw(x, carry[:, on if cell & 4 else off])
            prob[sel, cell] = history.probabilities(policy, raw, legal, slot, keep)[:, 0]
    return prob


def effects(prob):
    need(prob.ndim == 2 and prob.shape[1] == 8 and prob.dtype == np.float64 and
         ((prob >= 0) & (prob <= 1.000001)).all(), 'probabilities')
    parts = np.zeros((3, len(prob)))
    for path in permutations(range(3)):
        state = 0
        for j in path:
            after = state | (1 << j)
            parts[j] += (prob[:, after]-prob[:, state])/6
            state = after
    gap = prob[:, 7]-prob[:, 0]
    np.testing.assert_allclose(parts.sum(0), gap, rtol=0, atol=1e-12)
    return dict({f'p{i}':v for i, v in enumerate(prob.T)}, gap=gap,
                aim=parts[0], other=parts[1], memory=parts[2],
                memory_off=prob[:, 4]-prob[:, 0], memory_on=prob[:, 7]-prob[:, 3])


def summarize(pairs, prob):
    values = effects(prob)
    same = pairs[:, 2] == pairs[:, 4]
    groups = dict(all=np.ones(len(pairs), bool), same=same)
    groups.update({r:same & (pairs[:, 2] == j) for j, r in enumerate(k.RIVALS)})
    groups.update({f'order{i}':pairs[:, 0] == i for i in range(6)})
    result = {}
    for name, take in groups.items():
        o, m, a, i, b, j, t, u = pairs[take].T
        result[name] = dict(n=len(m), starts=len(set(zip(o, a, i)) | set(zip(o, b, j))),
                            maps=len(set(m)), cells=len(set(zip(o, m))),
                            same_seat=int(((i % 2) == (j % 2)).sum()), same_time=int((t == u).sum()),
                            by_order=np.bincount(o, minlength=6).tolist(),
                            pp={key:q.display(q.estimate(m, x[take])) for key, x in values.items()})
    return result


@torch.inference_mode()
def main(mode, prior, target, *args):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd() == h.ROOT and Path(sys.prefix) == study.A/'venv'
         and not any(s.startswith('BOPL') for s in os.environ) and os.getenv('NVIDIA_TF32_OVERRIDE') == '0',
         'environment')
    k.guard()
    torch.set_float32_matmul_precision('highest')
    folder, dest = Path(prior).resolve(), Path(target).resolve()
    need(Path('/tmp') in dest.parents and folder not in dest.parents, 'fresh scratch only')
    plan, meta = pins(folder)
    need(q.audit.verify(q.P, q.C)['report'] == q.S, 'KB15 review')
    path, close = dest/'pairs.npz', dest/'complete.json'
    if mode == 'replay' and not args:
        dest.mkdir(mode=0o700)
        actor = k.actors(plan['paths'])['mixed']['actor']
        with TemporaryDirectory() as tmp:
            pairs, endpoints, frames, live = collect(plan, folder, (k.library(Path(tmp)), actor))
        k.guard()
        prob = hybrids(actor.policy, frames, pairs)
        np.testing.assert_array_equal(prob[:, [0, 7]], endpoints)
        with path.open('xb') as stream:
            np.savez(stream, pairs=pairs, prob=prob)
        need(pins(folder) == (plan, meta), 'drift')
        with close.open('x') as stream:
            json.dump(dict(meta, query=h.sha(path), live_packets=live), stream, sort_keys=True)
        print(h.sha(close))
    else:
        need(mode == 'score' and len(args) == 1 and h.sha(close) == args[0], 'manifest')
        pairs, endpoints, _, live = collect(plan, folder)
        receipt = h.read(close)
        need(receipt == dict(meta, query=h.sha(path), live_packets=live), 'query receipt')
        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(z['pairs'], pairs)
            prob = z['prob']
        np.testing.assert_array_equal(prob[:, [0, 7]], endpoints)
        groups = summarize(pairs, prob)
        all_pairs, same = groups['all'], groups['same']
        need((all_pairs['starts'], all_pairs['maps'], all_pairs['cells'], same['n'], same['maps'],
              same['same_seat']) == (227, 42, 79, 45, 26, 0), 'registered counts')
        need(h.sha(close) == args[0] and h.sha(path) == receipt['query'] and pins(folder) == (plan, meta), 'drift')
        print(json.dumps(dict(receipt, replay=args[0], groups=groups), indent=2, allow_nan=False))


if __name__ == '__main__':
    main(*sys.argv[1:])
