"""Nested allocation of the KB18 observation effect, on sealed tapes only."""
from itertools import permutations
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import kb18_context as ctx
from kb18_context import L, h, history, k, need, prior, ready, study, torch

J = '28314e2be858e975780227715875d5b1d3acd1af53b7797c83d71c3903f3c256'
REPORT = '548ace21029dd3bbffb9d1ae0e76fbc9f9fc7b41cc798c2048bfd11505ad7857'
DESIGN = '5eb9b36b93a08c8dfa4477eb44c8d78f73295e31f8618e4c1b3bde056b068137'
BLOCKS = ('own', 'players', 'clock', 'world')
# Context cell order when all four observation blocks move together.
CELLS = [t + scene + a for t in (0, 64) for scene in (0, 60) for a in range(4)]


def partition(x, y, kit, keep):
    """Assign a single bit to each observed coordinate. Bit 1 selects memory."""
    need((L.V4_SELF_OFFSET, L.V4_PREVIOUS_OFFSET, L.V4_PLAYER_OFFSET, L.V4_SLOT_OFFSET,
          L.V4_ENTITY_OFFSET, L.V4_PRIVILEGED_OFFSET, L.V4_OBS_GEO_OFFSET, L.V4_OBS_TOTAL) ==
         (66, 166, 492, 684, 1116, 4764, 4812, 4836), 'layout')
    _, _, valid = ready.swap(x, y, kit, keep)
    need(valid[keep].all(), 'owned slots')
    tag = np.full(x.shape, 32, dtype=np.uint8)
    tag[:, ctx.ACTIONS] = 1
    tag[:, 66:166] = tag[:, 492:684] = 8
    tag[:, [0,1,2,10,11,12,13]] = 16
    tag[:, 4764:4812] = 0
    lanes = np.flatnonzero(keep)
    for j, ability in enumerate(kit):
        def position(obs):
            rows = obs[keep, 684:1116].reshape(-1, 24, 18)
            return ((rows[:,:,0] == 1) & (rows[:,:,1] == 1) & (rows[:,:,3] == j/2)).argmax(1)
        row = position(x)
        np.testing.assert_array_equal(row, position(y))
        start = 684+18*row[:, None]
        tag[lanes[:, None], start+[4,5,6,7,8,9,10,13]] = 4
        if ability == 28:
            tag[lanes[:, None], start+ready.FIELDS] = 64
    need(not x[:, 4764:4812].any() and not y[:, 4764:4812].any(), 'private fields')
    changed = np.zeros((len(x), 4), bool)
    for j in range(4):
        changed[keep, j] = ((x != y) & (tag == 4 << j)).any(1)[keep]
    return tag, changed


def query(policy, frames, kit, keep):
    x, y = (f[0] for f in frames)
    tag, changed = partition(x, y, kit, keep)
    prob = np.zeros((len(x), 128, 2))
    for i in range(128):
        side = (i >> 5) & 1
        obs, mask, _, logits, updated = frames[side]
        need(mask[keep, 256:272].bool().all(), 'legal')
        hybrid = obs.copy()
        hybrid[keep] = np.where(tag[keep] & i, y[keep], x[keep])
        raw, state = policy.step_raw(torch.from_numpy(hybrid), frames[(i >> 1) & 1][2])
        if i in (0, 127):
            np.testing.assert_array_equal(hybrid, obs)
            need(torch.equal(raw[keep], logits[keep]) and
                 torch.equal(state[:, keep], updated[:, keep]), 'natural outputs')
        prob[keep, i] = history.probabilities(policy, raw, mask, kit.index(28), keep)
    return prob, changed


def allocate(p):
    need(p.shape[1:] == (128, 2) and p.dtype == np.float64, 'probabilities')
    parts = np.zeros((2, len(p), 4, 2))
    for timer in (0, 1):
        for pair, weight in enumerate((2, 1, 1, 2)):
            for order in permutations(range(4)):
                src = (timer << 6) + pair
                for j in order:
                    dst = src | (4 << j)
                    parts[timer, :, j] += (p[:, dst]-p[:, src])*(weight/144)
                    src = dst
    old, delta = ctx.decompose(p[:, CELLS])
    signed = parts.mean(0)
    for value, ref in [(parts[0], old-delta/2), (parts[1], old+delta/2), (signed, old)]:
        np.testing.assert_allclose(value.sum(1), ref[:, 2], atol=1e-14, rtol=0)
    return signed, parts[1]-parts[0]


def summarize(levels, p, changed):
    signed, interaction = allocate(p)
    g = dict(n=len(p), maps=len(np.unique(levels)), changed=dict(zip(BLOCKS, changed.sum(0).tolist())))
    for j, event in enumerate(('beam_pp', 'any_pp')):
        cells = g[event] = {}
        for b, name in enumerate(BLOCKS):
            v = signed[:, b, j]
            vals = dict(signed=v, absolute=np.abs(v), interaction=interaction[:, b, j])
            cells[name] = {key:prior.display(prior.estimate(levels, x)) for key, x in vals.items()}
    return g


def check(p, changed, keep, ref):
    need(p.shape == (len(keep),128,2) and p.dtype == np.float64 and not p[~keep].any(), 'shape')
    need(changed.shape == (len(keep),4) and changed.dtype == bool and not changed[~keep].any(), 'changes')
    need(((p >= 0) & (p <= 1.000001)).all() and (p[:,:,0] <= p[:,:,1]+1e-14).all(), 'mass')
    np.testing.assert_array_equal(p[:, CELLS], ref)
    for j in range(4):
        bit = 4 << j
        a = np.arange(128)
        a = a[(a & bit) == 0]
        unused = p[~changed[:,j]]
        np.testing.assert_array_equal(unused[:,a], unused[:,a+bit])


def batches(plan, old, parent, ref):
    hashes = h.read(study.OUT/'complete.json')['batches']
    for name, rival, kw, levels, kit, tape, times, original in ctx.batches(plan, old, hashes):
        need(h.sha(parent/name) == ref['files'][name], 'parent archive')
        with np.load(parent/name, allow_pickle=False) as f:
            np.testing.assert_array_equal(f['times'], times)
            p = f['prob']
        ctx.check_prob(p, original, times >= 0)
        yield name, rival, kw, levels, kit, tape, times, p


@torch.inference_mode()
def replay(plan, stream, folder):
    actor = k.actors(plan['paths'])['mixed']['actor']
    files, packets, analyzed = {}, 0, 0
    with TemporaryDirectory() as tmp:
        lib = k.library(Path(tmp))
        for name, rival, kw, _, kit, tape, times, ref in stream:
            pilot = ready.Adjacent(tape, actor, times)
            keep = times >= 0
            at = times[keep]
            with patch.object(history, 'TIMES', set(np.r_[at-1, at])):
                data = k.play(lib, kw, rival, actors=(pilot, history.Playback(tape)), steps=150)
            need(np.array_equal(data['tape'], tape) and (pilot.seen == keep).all(), 'prefix')
            for side, frame in enumerate(pilot.packed):
                ctx.check_actions(frame[0], tape, times-1+side)
            p, changed = query(actor.policy, pilot.packed, kit, keep)
            check(p, changed, keep, ref)
            packets += int((tape[:,:,22] >= 0).sum())
            analyzed += len(at)
            with (folder/name).open('xb') as f:
                np.savez(f, times=times, prob=p, changed=changed)
            files[name] = h.sha(folder/name)
    need((len(files), packets, analyzed) == (12, 417452, 486), 'coverage')
    return dict(files=files, live_packets=packets, analyzed=analyzed)


def score(stream, folder, files, parent):
    rows = []
    for name, rival, _, levels, _, _, times, ref in stream:
        need(h.sha(folder/name) == files[name], 'archive')
        with np.load(folder/name, allow_pickle=False) as f:
            np.testing.assert_array_equal(f['times'], times)
            p, changed = f['prob'], f['changed']
        keep = times >= 0
        check(p, changed, keep, ref)
        rows.append((rival, levels[keep], p[keep], changed[keep]))
    result = {}
    for label in ('all', *k.RIVALS):
        selected = [row[1:] for row in rows if label in ('all', row[0])]
        levels, p, changed = (np.concatenate(v) for v in zip(*selected, strict=True))
        assigned = 248*len(selected)
        need(dict(assigned=assigned, **ctx.summarize(levels,p[:,CELLS])) == parent['groups'][label], 'prior')
        result[label] = dict(assigned=assigned, **summarize(levels, p, changed))
    return result


def pins(old, parent):
    plan, original, meta = ctx.pins(old)
    path = study.HERE/'kb18_context.json'
    need(h.sha(path) == REPORT and h.sha(parent/'complete.json') == J and
         h.sha(study.HERE/'KB18_FIELDS.md') == DESIGN, 'input')
    ref, receipt = h.read(path), h.read(parent/'complete.json')
    need(ref == dict(**receipt, replay=J, groups=ref['groups']) and
         all(receipt[key] == v for key,v in meta.items()), 'parent provenance')
    hashes = h.read(study.OUT/'complete.json')['batches']
    need(ctx.score(ctx.batches(plan, old, hashes), parent, receipt['files'], original) == ref['groups'], 'context')
    return plan, ref, dict(pin=ctx.P, seal=ctx.C, report=ctx.S, readiness=ctx.H, context=REPORT,
                           parent=J, design=DESIGN, source=h.sha(Path(__file__)),
                           bits=['actions','memory',*BLOCKS,'timer'])


def main(mode, previous, context, target, *args):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd() == h.ROOT and Path(sys.prefix) == study.A/'venv'
         and not any(s.startswith('BOPL') for s in os.environ) and os.getenv('NVIDIA_TF32_OVERRIDE') == '0',
         'environment')
    k.guard()
    torch.set_float32_matmul_precision('highest')
    old, parent, folder = (Path(p).resolve() for p in (previous, context, target))
    need(Path('/tmp') in folder.parents and not {old, parent}.intersection(folder.parents), 'fresh scratch')
    need(ready.audit.verify(ctx.P, ctx.C)['report'] == ctx.S, 'primary')
    inputs = pins(old, parent)
    plan, ref, provenance = inputs
    stream = batches(plan, old, parent, ref)
    close = folder/'complete.json'
    if mode == 'replay' and not args:
        folder.mkdir(mode=0o700)
        result = replay(plan, stream, folder)
        k.guard()
        need(pins(old, parent) == inputs, 'drift')
        with close.open('x') as f:
            json.dump(dict(**provenance, **result), f, sort_keys=True)
        print(h.sha(close))
    else:
        need(mode == 'score' and len(args) == 1 and h.sha(close) == args[0], 'manifest')
        receipt = h.read(close)
        need(all(receipt[key] == val for key, val in provenance.items()) and
             len(receipt['files']) == 12 and receipt['live_packets'] == 417452 and receipt['analyzed'] == 486,
             'receipt')
        groups = score(stream, folder, receipt['files'], ref)
        need(h.sha(close) == args[0] and pins(old, parent) == inputs, 'drift')
        print(json.dumps(dict(**receipt, replay=args[0], groups=groups), indent=2, allow_nan=False))


if __name__ == '__main__':
    main(*sys.argv[1:])
