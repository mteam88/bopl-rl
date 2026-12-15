"""KB15 fixed-input queries. Only recorded actions are played."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import check_kb15 as audit
import kb13_history as history
import kb15 as study
from kb15 import h, k, need, torch

P = '11ddba3681d90730fbb9c169603c36f5551efa2a4c9dfac5beacfaa1ac351afc'
C = '7faaddfe26774febe2fabec48f144c9dba8c28fa46b36c6e0c4898a97957b8b9'
S = '55f669c48b227decdf8617545af4d70d03308f8dfdf7f51a9a9ee7f2400cada2'
DESIGN = '8c7b1d97c746df9c16295ef04d2103d4ae4d9347a790bd93c4be72513060bb2a'
PREV = history.L.V4_PREVIOUS_OFFSET
MATCHES = ('input', 'mask', 'logits', 'updated', 'probability')


def inspect(obs, tape, roots):
    """Check the full 26-value action history and recover the jump run if pressed."""
    lanes = np.flatnonzero(roots >= 0)
    t = roots[lanes]
    need(((31 <= t) & (t <= 59)).all() and (tape[t+1, lanes, 22] == 65535).all(), 'root or mask')
    rows = tape[t[:, None]-np.arange(16), lanes[:, None]]
    bits = (rows[:, :, 1, None] >> np.arange(4)) & 1
    prev = obs[lanes, PREV:PREV+26]
    for age, start in enumerate((0, 12, 19)):
        angle = rows[:, age, 0]
        theta = (angle-1)*(2*np.pi/255)
        np.testing.assert_array_equal(prev[:, start], angle == 0)
        np.testing.assert_allclose(prev[:, start+1:start+3], np.stack((np.cos(theta), np.sin(theta)), 1)
                                   * (angle != 0)[:, None], atol=1e-7, rtol=0)
        np.testing.assert_array_equal(prev[:, start+3:start+7], bits[:, age])
    need(not rows[:, 0, 2].any() and not prev[:, 7].any() and not bits[:, 1:, 1:].any(), 'hold or prior')
    np.testing.assert_array_equal(prev[:, 8:12], bits.cumprod(1).sum(1)/16)
    return (1 + bits[:, 1:, 0].cumprod(1).sum(1))/16


def change(obs, keep, slot, run, jump, strip):
    x = obs.copy()
    x[keep, PREV+3] = jump != 0
    x[keep, PREV+8] = (0, run, 1/16)[jump]
    if jump == 2:
        x[keep, PREV+15] = x[keep, PREV+22] = 0
    if strip:
        for i in range(3):
            if i != slot:
                x[keep, PREV+4+i] = x[keep, PREV+9+i] = 0
    return x


class Probe(history.Playback):
    """Pack each lane's actual next frame in its original batch position."""
    def __init__(self, tape, actor, roots):
        super().__init__(tape, actor)
        self.roots = roots
        self.next = None
        self.seen = np.zeros(len(roots), bool)

    def act(self, *args, **kwargs):
        t = self.t
        packet, updated = super().act(*args, **kwargs)
        if t in self.frames:
            obs, legal, carry, raw = self.frames.pop(t)
            keep = self.roots == t-1
            if self.next is None:
                self.next = obs, legal, carry, raw, updated.clone()
            else:
                x, mask, before, logits, after = self.next
                x[keep], mask[keep], before[:, keep] = obs[keep], legal[keep], carry[:, keep]
                logits[keep], after[:, keep] = raw[keep], updated[:, keep]
            self.seen |= keep
        return packet, updated


def query(policy, roots, slot, tapes, frames):
    keep = roots >= 0
    lanes = np.flatnonzero(keep)
    jump = tapes[0][roots[keep], lanes, 1] & 1
    prob = np.zeros((len(keep), 8))
    same = np.zeros((len(keep), len(MATCHES)), bool)
    obs, legal, carry, raw, updated = frames[0]
    other, mask, memory, logits, after = frames[1]
    need(torch.equal(carry[:, keep], memory[:, keep]), 'incoming memory')
    run = inspect(obs, tapes[0], roots)
    np.testing.assert_array_equal(run, inspect(other, tapes[1], roots))
    for i, (x, m, state, y, z) in enumerate(frames):
        actual, hidden = policy.step_raw(torch.from_numpy(x), state)
        need(torch.equal(actual[keep], y[keep]) and torch.equal(hidden[:, keep], z[:, keep]), 'repack drift')
        prob[keep, 6+i] = history.probabilities(policy, y, m, slot, keep)[:, 0]
    for j in range(3):
        for strip in (0, 1):
            x = change(obs, keep, slot, run, j, strip)
            y, z = policy.step_raw(torch.from_numpy(x), carry)
            col = 2*j+strip
            prob[keep, col] = history.probabilities(policy, y, legal, slot, keep)[:, 0]
            idx = lanes[jump == j]
            if not strip:
                np.testing.assert_array_equal(x[idx], obs[idx])
                need(torch.equal(y[idx], raw[idx]) and torch.equal(z[:, idx], updated[:, idx]), 'cell drift')
                np.testing.assert_array_equal(prob[idx, col], prob[idx, 6])
            else:
                same[idx, 0] = (x[idx] == other[idx]).all(1)
                same[idx, 1] = (legal[idx] == mask[idx]).all(1).numpy()
                same[idx, 2] = (y[idx] == logits[idx]).all(1).numpy()
                same[idx, 3] = (z[:, idx] == after[:, idx]).all((0, 2)).numpy()
                same[idx, 4] = prob[idx, col] == prob[idx, 7]
    return dict(prob=prob, same=same)


def prefixes(name, hashes):
    for arm in ('base', 'early'):
        path = study.OUT/(name+'_'+arm+'.npz')
        need(h.sha(path) == hashes[path.stem], 'archive')
        with np.load(path, allow_pickle=False) as z:
            yield z['tape'][:61].copy()


@torch.inference_mode()
def replay(plan, hashes, folder):
    actor = k.actors(plan['paths'])['mixed']['actor']
    files, packets = {}, 0
    with TemporaryDirectory() as tmp:
        lib = k.library(Path(tmp))
        for name, _, rival, order, kw, encoded in plan['tasks']:
            k.guard()
            need(k.r.sha256(bytes(k.native(kw, rival)[1])).hexdigest() == encoded, 'assignment')
            kit = study.metrics.ORDERS[order]
            base, early = prefixes(name, hashes)
            roots, bits = study.roots(base, kit)
            lanes = np.flatnonzero(roots >= 0)
            at = (roots[lanes], lanes)
            frames = []
            for tape in (base, early):
                k.guard()
                expected = tape.copy()
                expected[at] = base[at]
                probe = Probe(expected, actor, roots)
                player = probe if tape is base else study.runner.prior.Choose(probe, base, roots, bits)
                with patch.object(history, 'TIMES', tuple(np.unique(roots[lanes]+1))):
                    game = k.play(lib, kw, rival, actors=(player, history.Playback(tape)), steps=61)
                need(np.array_equal(tape, game['tape']) and np.array_equal(probe.seen, roots >= 0), 'prefix')
                packets += int((tape[:, :, 22] >= 0).sum())
                frames.append(probe.next)
            arrays = query(actor.policy, roots, kit.index(16), (base, early), frames)
            dest = folder/f'{rival}_{order}.npz'
            with dest.open('xb') as stream:
                np.savez(stream, **arrays)
            files[dest.name] = h.sha(dest)
    need(len(files) == 12, 'coverage')
    return dict(files=files, live_packets=packets)


def batch(base, early, kit, levels, prob, same):
    roots = study.roots(base, kit)[0]
    keep = roots >= 0
    lanes = np.flatnonzero(keep)
    t = roots[keep]
    need(prob.shape == (248, 8) and prob.dtype == np.float64 and not prob[~keep].any()
         and ((prob >= 0) & (prob <= 1.000001)).all(), 'probability range')
    need(same.shape == (248, len(MATCHES)) and same.dtype == bool and not same[~keep].any(), 'matches')
    jump = base[t, lanes, 1] & 1
    prior = base[t-1, lanes, 1] & 1
    bit = 2 << kit.index(16)
    off, on, fresh = (prob[keep, 1:6:2]-prob[keep, :6:2]).T
    np.testing.assert_array_equal(prob[keep, 6], prob[lanes, jump*2])
    return dict(levels=levels[keep], jump=jump, prior=prior, same=same[keep],
                off=off, on=on, fresh=fresh, interaction=on-off, observed=np.where(jump, on, off),
                residual=prob[keep, 7]-prob[lanes, jump*2+1], base=prob[keep, 6], early=prob[keep, 7],
                base_draw=(base[t+1, lanes, 1] & bit) != 0, early_draw=(early[t+1, lanes, 1] & bit) != 0,
                fresh_minus_on=np.where(prior, fresh-on, np.nan))


def estimate(levels, x):
    valid = ~np.isnan(x)
    if not valid.any():
        return None
    mean = x[valid].mean()
    resid = np.bincount(levels[valid], x[valid]-mean, minlength=124)/valid.sum()
    need(resid.shape == (124,), 'levels')
    return np.r_[mean, resid]


def display(stat):
    if stat is None:
        return None
    return [100*stat[0], 196*np.linalg.norm(stat[1:])*np.sqrt(124/123)]


def summarize(rows):
    values = {key: np.concatenate([row[key] for _, _, row in rows]) for key in rows[0][2]}
    levels, jump, prior, same = (values.pop(key) for key in ('levels', 'jump', 'prior', 'same'))
    masks = dict(all=np.ones(len(levels), bool))
    for axis, labels in enumerate([k.RIVALS, range(6)]):
        for label in labels:
            key = f'order{label}' if axis else label
            masks[key] = np.concatenate([np.full(len(row['levels']), pair[axis] == label)
                                         for *pair, row in rows])
    masks.update(jump0=jump == 0, jump1=jump == 1, prior0=prior == 0, prior1=prior == 1)
    groups, stats = {}, {}
    for name, take in masks.items():
        subset = take & (prior == 1)
        stats[name] = {key:estimate(levels[take], x[take]) for key, x in values.items()}
        groups[name] = dict(n=int(take.sum()), maps=len(np.unique(levels[take])),
                            prior_n=int(subset.sum()), prior_maps=len(np.unique(levels[subset])),
                            base_draws=int(values['base_draw'][take].sum()),
                            early_draws=int(values['early_draw'][take].sum()),
                            matches=dict(zip(MATCHES, same[take].sum(0).tolist(), strict=True)),
                            pp={key:display(x) for key, x in stats[name].items()})
    hi, lo = stats['jump1'], stats['jump0']
    groups['jump1_minus_jump0'] = dict(pp={
        key:display(hi[key]-lo[key]) if hi[key] is not None and lo[key] is not None else None
        for key in values})
    return groups


def score(plan, hashes, folder, files):
    rows = []
    for name, _, rival, order, kw, _ in plan['tasks']:
        k.guard()
        path = folder/f'{rival}_{order}.npz'
        need(h.sha(path) == files[path.name], 'query seal')
        levels = np.array([row['map'] for row in k.native(kw, rival)[0]])
        with np.load(path, allow_pickle=False) as z:
            need(set(z.files) == {'prob', 'same'}, 'arrays')
            data = batch(*prefixes(name, hashes), study.metrics.ORDERS[order], levels, z['prob'], z['same'])
        rows.append((rival, order, data))
    groups = summarize(rows)
    for key, ref in h.read(study.OUT/'report.json')['groups'].items():
        if key in groups:
            got = groups[key]
            need((got['n'], got['base_draws'], got['early_draws']) ==
                 (ref['edits'], ref['keep2_base'], ref['keep2_early']), 'KB15 totals')
    need(groups['jump1']['n'] == 549 and groups['jump0']['n'] == 349, 'KB15 jump')
    return groups


def pins():
    need(h.sha(Path(history.__file__)) == 'c3352d7bbb8178aac32c5914ff4e9d6660de6e024491f05bcaac2bec5c9314c9'
         and h.sha(Path(history.cues.__file__)) == '3ec88c525ae5fd783bc27aeaefa514f0d4ce28afd2d74397e08467a0d8195a9d'
         and h.sha(study.HERE/'KB15_HISTORY.md') == DESIGN, 'source')
    need(h.sha(study.OUT/'complete.json') == C and h.sha(study.OUT/'report.json') == S, 'KB15')
    plan = study.spec()
    need(study.digest(plan) == P and h.read(study.OUT/'plan.json') == plan, 'plan')
    return plan, dict(pin=P, seal=C, report=S, design=DESIGN, source=h.sha(Path(__file__)))


def main(mode, target, *args):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd() == h.ROOT and Path(sys.prefix) == study.A/'venv'
         and not any(s.startswith('BOPL') for s in os.environ) and os.getenv('NVIDIA_TF32_OVERRIDE') == '0',
         'environment')
    k.guard()
    torch.set_float32_matmul_precision('highest')
    folder = Path(target).resolve()
    need(Path('/tmp') in folder.parents, 'scratch only')
    plan, provenance = pins()
    need(audit.verify(P, C)['report'] == S, 'reconstruction')
    hashes = h.read(study.OUT/'complete.json')['batches']
    close = folder/'complete.json'
    if mode == 'replay' and not args:
        folder.mkdir(mode=0o700)
        result = replay(plan, hashes, folder)
        k.guard()
        need(pins() == (plan, provenance), 'drift')
        with close.open('x') as stream:
            json.dump(dict(**provenance, **result), stream, sort_keys=True)
        print(h.sha(close))
    else:
        need(mode == 'score' and len(args) == 1 and h.sha(close) == args[0], 'manifest')
        receipt = h.read(close)
        need(all(receipt[key] == v for key, v in provenance.items()) and len(receipt['files']) == 12, 'receipt')
        groups = score(plan, hashes, folder, receipt['files'])
        need(h.sha(close) == args[0] and pins() == (plan, provenance), 'drift')
        print(json.dumps(dict(**receipt, replay=args[0], groups=groups), indent=2, allow_nan=False))


if __name__ == '__main__':
    main(*sys.argv[1:])
