"""Within-opening KB18 attribution. Only natural packets and states enter replay."""
from itertools import permutations
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import kb18_readiness as ready
from kb18_readiness import L, P, h, history, k, need, prior, study, torch

C = '5d006e6c76d2d5cc143b6bc5a67ecb5046797da3f417f470126e9b0c3eca971d'
S = '9ad90cc6904c06d1850b1f1a770a71274ab9d129883bb2d1ecfedc9d7d46c535'
H = '3ba1b5bbb82ab5bf1209b3bf567377a9548885e547af1174b2fc2858c35c0ec1'
REPORT = '2828535ffd64306bcac415eba9df192d44da4c163c868f351a8267e622fb4587'
SOURCE = '9629d469dae06932616dbba59efdef72e1f02c1d781879c2b4780795c29d394e'
DESIGN = '05a3a60c20f40e58b88cdaf2779c45262842ebf8093d5eb277f2c1b342913146'
ACTIONS = slice(L.V4_PREVIOUS_OFFSET, L.V4_PREVIOUS_OFFSET+26)
BLOCKS = ('actions', 'memory', 'observation')
ABCD = (0, 8, 7, 15)


def decompose(p):
    """Average the six paths at each timer, then compare the two allocations."""
    need(p.ndim == 3 and p.shape[1:] == (16, 2) and np.isfinite(p).all(), 'cells')
    parts = np.zeros((2, len(p), 3, 2))
    for timer in (0, 1):
        for order in permutations(range(3)):
            src = timer << 3
            for j in order:
                dst = src | (1 << j)
                parts[timer, :, j] += (p[:, dst]-p[:, src])/6
                src = dst
    signed, interaction = parts.mean(0), parts[1]-parts[0]
    a, b, c, d = (p[:, i] for i in ABCD)
    np.testing.assert_allclose(signed.sum(1), ((c-a)+(d-b))/2, atol=1e-14, rtol=0)
    np.testing.assert_allclose(interaction.sum(1), (d-c)-(b-a), atol=1e-14, rtol=0)
    return signed, interaction


def summarize(levels, prob):
    signed, interaction = decompose(prob)
    need(len(levels) == len(prob) > 0, 'support')
    result = dict(n=len(levels), maps=len(np.unique(levels)))
    for j, event in enumerate(('beam_pp', 'any_pp')):
        cells = result[event] = {}
        for i, block in enumerate(BLOCKS):
            x = signed[:, i, j]
            values = dict(signed=x, absolute=np.abs(x), interaction=interaction[:, i, j])
            cells[block] = {name:prior.display(prior.estimate(levels, v)) for name, v in values.items()}
    return result


def check_actions(x, tape, times):
    """Rebuild the 26 displayed values from sampled packets before each decision."""
    lanes = np.flatnonzero(times >= 0)
    rows = tape[times[lanes, None]-np.arange(1, 17), lanes[:, None]]
    bits = (rows[:, :, 1, None] >> np.arange(4)) & 1
    prev = x[lanes, ACTIONS]
    for age, start in enumerate((0, 12, 19)):
        aim = rows[:, age, 0]
        theta = (aim-1)*(2*np.pi/255)
        np.testing.assert_array_equal(prev[:, start], aim == 0)
        np.testing.assert_allclose(prev[:, start+1:start+3], np.stack((np.cos(theta), np.sin(theta)), 1)
                                   * (aim != 0)[:, None], atol=1e-7, rtol=0)
        np.testing.assert_array_equal(prev[:, start+3:start+7], bits[:, age])
    need(not rows[:, :, 2].any() and not prev[:, 7].any(), 'hold')
    np.testing.assert_array_equal(prev[:, 8:12], bits.cumprod(1).sum(1)/16)


def query(policy, frames, kit, keep):
    # Bits 0..3 choose later actions, memory, observation and timer respectively.
    obs = [f[0] for f in frames]
    left, right, valid = ready.swap(*obs, kit, keep)
    need(valid[keep].all(), 'owned slots')
    prob = np.zeros((len(keep), 16, 2))
    for i in range(16):
        actions, memory, scene, timer = [(i >> j) & 1 for j in range(4)]
        x, mask, _, logits, updated = frames[scene]
        hybrid = (x if scene == timer else (left, right)[scene]).copy()
        hybrid[keep, ACTIONS] = obs[actions][keep, ACTIONS]
        need(not hybrid[:, L.V4_PRIVILEGED_OFFSET:L.V4_OBS_GEO_OFFSET].any(), 'privileged')
        raw, state = policy.step_raw(torch.from_numpy(hybrid), frames[memory][2])
        if i in (0, 15):
            np.testing.assert_array_equal(hybrid, x)
            need(torch.equal(raw[keep], logits[keep]) and
                 torch.equal(state[:, keep], updated[:, keep]), 'natural actor')
        prob[keep, i] = history.probabilities(policy, raw, mask, kit.index(28), keep)
    return prob


def check_prob(prob, expected, keep):
    need(prob.shape == (len(keep), 16, 2) and prob.dtype == np.float64 and not prob[~keep].any(), 'layout')
    need(((prob >= 0) & (prob <= 1.000001)).all() and (prob[:, :, 0] <= prob[:, :, 1]+1e-14).all(), 'mass')
    np.testing.assert_array_equal(prob[:, ABCD], expected)


def batches(plan, old, hashes):
    for name, _, rival, order, kw, encoded in plan['tasks']:
        k.guard()
        meta, assignment = k.native(kw, rival)
        need(k.r.sha256(bytes(assignment)).hexdigest() == encoded, 'assignment')
        levels = np.array([m['map'] for m in meta])
        need(len(levels) == 248 and (np.bincount(levels, minlength=124) == 2).all(), 'levels')
        kit = study.metrics.ORDERS[order]
        tape = ready.prefix(name, hashes)
        times, code, fail = ready.selection(tape, kit)
        path = old/f'{rival}_{order}.npz'
        with np.load(path, allow_pickle=False) as ref:
            np.testing.assert_array_equal(ref['times'], times)
            np.testing.assert_array_equal(ref['code'], code)
            need(not (fail.any() or ref['mask_fail'].any() or ref['row_fail'].any()), 'exclusions')
            expected = ref['prob']
        yield path.name, rival, kw, levels, kit, tape, times, expected


@torch.inference_mode()
def replay(plan, stream, folder):
    actor = k.actors(plan['paths'])['mixed']['actor']
    files, packets, analyzed = {}, 0, 0
    with TemporaryDirectory() as tmp:
        lib = k.library(Path(tmp))
        for name, rival, kw, _, kit, tape, times, expected in stream:
            pilot = ready.Adjacent(tape, actor, times)
            keep = times >= 0
            at = times[keep]
            with patch.object(history, 'TIMES', set(np.r_[at-1, at])):
                data = k.play(lib, kw, rival, actors=(pilot, history.Playback(tape)), steps=150)
            need(np.array_equal(data['tape'], tape) and (pilot.seen == keep).all(), 'prefix')
            for side, frame in enumerate(pilot.packed):
                check_actions(frame[0], tape, times-1+side)
            prob = query(actor.policy, pilot.packed, kit, keep)
            check_prob(prob, expected, keep)
            packets += int((tape[:, :, 22] >= 0).sum())
            analyzed += len(at)
            with (folder/name).open('xb') as f:
                np.savez(f, times=times, prob=prob)
            files[name] = h.sha(folder/name)
    need((len(files), packets, analyzed) == (12, 417452, 486), 'coverage')
    return dict(files=files, live_packets=packets, analyzed=analyzed)


def score(stream, folder, files, reference):
    rows = []
    for name, rival, _, levels, _, _, times, expected in stream:
        path = folder/name
        need(h.sha(path) == files[name], 'archive')
        keep = times >= 0
        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(z['times'], times)
            prob = z['prob']
        check_prob(prob, expected, keep)
        rows.append((rival, levels, keep, prob))
    groups = {}
    for label in ('all', *k.RIVALS):
        selected = [(m, keep, p) for r, m, keep, p in rows if label in ('all', r)]
        m, keep, p = (np.concatenate(values) for values in zip(*selected, strict=True))
        group = groups[label] = dict(assigned=len(m), **summarize(m[keep], p[keep]))
        ref = reference['groups'][label]
        need((len(m), group['n'], group['maps']) ==
             (ref['assigned'], ref['analyzed']['n'], ref['analyzed']['maps']), 'population')
        for j, key in enumerate(('beam_pp', 'any_pp')):
            need(ready.effects(m[keep], p[keep][:, ABCD, j]) == ref['analyzed'][key], 'old estimates')
    return groups


def pins(old):
    plan, parent = ready.pins(C, S)
    report = study.HERE/'kb18_readiness.json'
    need(parent['source'] == SOURCE and h.sha(report) == REPORT and h.sha(old/'complete.json') == H
         and h.sha(study.HERE/'KB18_CONTEXT.md') == DESIGN, 'source or replay')
    ref, receipt = h.read(report), h.read(old/'complete.json')
    need(ref == dict(**receipt, replay=H, groups=ref['groups']) and
         all(receipt[key] == val for key, val in parent.items()), 'provenance')
    need(len(receipt['files']) == 12 and all(h.sha(old/f) == v for f, v in receipt['files'].items()), 'old files')
    return plan, ref, dict(pin=P, seal=C, report=S, readiness=REPORT, parent=H, design=DESIGN,
                           source=h.sha(Path(__file__)), bits=[*BLOCKS, 'timer'])


def main(mode, previous, target, *args):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd() == h.ROOT and Path(sys.prefix) == study.A/'venv'
         and not any(s.startswith('BOPL') for s in os.environ) and os.getenv('NVIDIA_TF32_OVERRIDE') == '0',
         'environment')
    k.guard()
    torch.set_float32_matmul_precision('highest')
    old, folder = Path(previous).resolve(), Path(target).resolve()
    need(Path('/tmp') in folder.parents and old not in folder.parents, 'fresh scratch only')
    inputs = pins(old)
    plan, ref, provenance = inputs
    need(ready.audit.verify(P, C)['report'] == S, 'primary')
    stream = batches(plan, old, h.read(study.OUT/'complete.json')['batches'])
    close = folder/'complete.json'
    if mode == 'replay' and not args:
        folder.mkdir(mode=0o700)
        result = replay(plan, stream, folder)
        k.guard()
        need(pins(old) == inputs, 'drift')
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
        need(h.sha(close) == args[0] and pins(old) == inputs, 'drift')
        print(json.dumps(dict(**receipt, replay=args[0], groups=groups), indent=2, allow_nan=False))


if __name__ == '__main__':
    main(*sys.argv[1:])
