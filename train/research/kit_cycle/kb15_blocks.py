"""Nested attribution of the matched current observation. Replay only."""
from itertools import permutations
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

import kb15_pairs as p
from kb15_pairs import h, history, k, need, q, study, torch

DESIGN = '663bfa90a68d52b313cebc6f4216e7d2755fd6757beb53cc4ff6d2109d1954ee'
PAIR_SEAL = 'ea42feda5e99fbdf0d4142fa66a869dffeb3968a762cd9bd27c64fd66d77fcc3'
REPORT = '6ade9c46283c6e0d23771f2da17a9eb1b6e8942af581992f4ed954c7ccb26d21'
BLOCKS = dict(zip(('global', 'self', 'opponent', 'terrain', 'slots', 'rows'),
                  (np.r_[0:66], np.r_[66:110], np.r_[110:166], np.r_[192:492, 4812:4836],
                   np.r_[684:1116], np.r_[492:684, 1116:4764]), strict=True))


def pins(prior, matched):
    plan, original = p.pins(prior)
    report = study.HERE/'kb15_pairs.json'
    close = matched/'complete.json'
    need(h.sha(study.HERE/'KB15_BLOCKS.md') == DESIGN and h.sha(close) == PAIR_SEAL
         and h.sha(report) == REPORT, 'pair seals')
    receipt = h.read(close)
    record = h.read(report)
    need(all(receipt[key] == val for key, val in original.items())
         and dict(receipt, groups=record['groups'], replay=PAIR_SEAL) == record
         and h.sha(matched/'pairs.npz') == receipt['query'], 'pair receipt')
    return plan, dict(pairs=PAIR_SEAL, pair_report=REPORT, design=DESIGN, source=h.sha(Path(__file__)))


def endpoints(matched, pairs, expected):
    with np.load(matched/'pairs.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(z['pairs'], pairs)
        cells = z['prob']
    np.testing.assert_array_equal(cells[:, [0, 7]], expected)
    need(p.summarize(pairs, cells) == h.read(study.HERE/'kb15_pairs.json')['groups'], 'matched score')
    return cells


def inputs(frames, pairs, col):
    rows = [(*frames[o, r], i) for o, r, i in pairs[:, [0, col, col+1]]]
    need(0 < len(rows) <= 248, 'capacity')
    rows.extend([rows[0]]*(248-len(rows)))
    return (torch.stack([x[i] for x, _, _, i in rows]), torch.stack([m[i] for _, m, _, i in rows]),
            torch.stack([s[:, i] for _, _, s, i in rows], dim=1))


def selectors():
    np.testing.assert_array_equal(np.sort(np.concatenate(list(BLOCKS.values()))), np.r_[0:166, 192:4764, 4812:4836])
    flags = torch.zeros(4836, dtype=torch.int32)
    for bit, columns in enumerate(BLOCKS.values()):
        flags[columns] = 1 << bit
    return flags


def query(policy, frames, pairs):
    off, on = [inputs(frames, pairs, c) for c in (2, 4)]
    a, legal, _ = off
    b, mask, _ = on
    need(torch.equal(legal[:, 256:272], mask[:, 256:272]) and legal[:, 256:272].all().item(), 'legality')
    need(not a[:, 4764:4812].any() and not b[:, 4764:4812].any(), 'privileged')
    buttons = np.setdiff1d(np.arange(166, 192), p.AIM)
    need(torch.equal(a[:, buttons], b[:, buttons]), 'common buttons')
    slot = np.full(248, -1)
    slot[:len(pairs)] = [study.metrics.ORDERS[o].index(16) for o in pairs[:, 0]]
    out = np.empty((len(pairs), 4, 64))
    flags = selectors()
    for subset in range(64):
        if subset % 8 == 0:
            k.guard()
        x = torch.where((flags & subset) != 0, b, a)
        for bg in range(4):
            x[:, p.AIM] = (b if bg & 1 else a)[:, p.AIM]
            y, _ = policy.step_raw(x, (on if bg & 2 else off)[2])
            for i in range(3):
                keep = slot == i
                out[keep[:len(pairs)], bg, subset] = history.probabilities(policy, y, legal, i, keep)[:, 0]
    return out


def effects(prob, cells):
    need(prob.shape == (len(cells), 4, 64) and prob.dtype == np.float64
         and ((prob >= 0) & (prob <= 1.000001)).all(), 'probabilities')
    np.testing.assert_array_equal(prob[:, :, 0], cells[:, [0, 1, 4, 5]])
    np.testing.assert_array_equal(prob[:, :, 63], cells[:, [2, 3, 6, 7]])
    # Average marginal changes within each background, then use the original
    # observation's predecessor frequencies among the three top-level inputs.
    parts = np.zeros((len(cells), 4, 6))
    for path in permutations(range(6)):
        state = 0
        for j in path:
            after = state | (1 << j)
            parts[:, :, j] += prob[:, :, after]-prob[:, :, state]
            state = after
    parts /= 720
    np.testing.assert_allclose(parts.sum(2), prob[:, :, -1]-prob[:, :, 0], rtol=0, atol=1e-12)
    terms = np.average(parts, axis=1, weights=[2, 1, 1, 2])
    other = p.effects(cells)['other']
    np.testing.assert_allclose(terms.sum(1), other, rtol=0, atol=1e-12)
    return dict(zip(BLOCKS, terms.T, strict=True), other=other,
                self_first=prob[:, 0, 2]-prob[:, 0, 0], self_last=prob[:, 3, 63]-prob[:, 3, 61])


def summarize(pairs, prob, cells):
    values = effects(prob, cells)
    o, m, a, _, b, _, t, u = pairs.T
    masks = dict(all=np.ones(len(m), bool), same=a == b, earlier=u < t, equal=u == t, later=u > t)
    masks.update({r:(a == i) & (b == i) for i, r in enumerate(k.RIVALS)})
    masks.update({f'order{i}':o == i for i in range(6)})
    return {key:dict(n=int(sel.sum()), maps=len(set(m[sel])),
                     pp={name:q.display(q.estimate(m[sel], x[sel])) for name, x in values.items()})
            for key, sel in masks.items()}


@torch.inference_mode()
def main(mode, prior, matched, target, *args):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd() == h.ROOT and Path(sys.prefix) == study.A/'venv'
         and not any(s.startswith('BOPL') for s in os.environ) and os.getenv('NVIDIA_TF32_OVERRIDE') == '0',
         'environment')
    k.guard()
    torch.set_float32_matmul_precision('highest')
    prior, matched, dest = [Path(s).resolve() for s in (prior, matched, target)]
    need(Path('/tmp') in dest.parents and not {prior, matched}.intersection(dest.parents), 'scratch only')
    plan, meta = pins(prior, matched)
    need(q.audit.verify(q.P, q.C)['report'] == q.S, 'KB15 review')
    path, close = dest/'blocks.npz', dest/'complete.json'
    actor = k.actors(plan['paths'])['mixed']['actor']
    geo = bool(actor.policy.shape['geo_ext'])
    if mode == 'replay' and not args:
        dest.mkdir(mode=0o700)
        with TemporaryDirectory() as tmp:
            pairs, expected, frames, live = p.collect(plan, prior, (k.library(Path(tmp)), actor))
        cells = endpoints(matched, pairs, expected)
        prob = query(actor.policy, frames, pairs)
        effects(prob, cells)
        with path.open('xb') as stream:
            np.savez(stream, pairs=pairs, prob=prob)
        need(pins(prior, matched) == (plan, meta), 'drift')
        with close.open('x') as stream:
            json.dump(dict(meta, query=h.sha(path), geo_ext=geo, live_packets=live), stream, sort_keys=True)
        print(h.sha(close))
    else:
        need(mode == 'score' and len(args) == 1 and h.sha(close) == args[0], 'manifest')
        pairs, expected, _, live = p.collect(plan, prior)
        receipt = h.read(close)
        need(receipt == dict(meta, query=h.sha(path), geo_ext=geo, live_packets=live), 'query receipt')
        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(pairs, z['pairs'])
            groups = summarize(pairs, z['prob'], endpoints(matched, pairs, expected))
        need(h.sha(close) == args[0] and h.sha(path) == receipt['query']
             and pins(prior, matched) == (plan, meta), 'drift')
        print(json.dumps(dict(receipt, replay=args[0], groups=groups), indent=2, allow_nan=False))


if __name__ == '__main__':
    main(*sys.argv[1:])
