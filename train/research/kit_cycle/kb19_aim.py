"""KB19 feasibility. Replay only natural KB18 prefixes, never apply an edit."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from kb18_readiness import L, P, h, history, k, need, prior, study, torch
import kb18_readiness as ready

C = '5d006e6c76d2d5cc143b6bc5a67ecb5046797da3f417f470126e9b0c3eca971d'
S = '9ad90cc6904c06d1850b1f1a770a71274ab9d129883bb2d1ecfedc9d7d46c535'
DESIGN = '677dba56806699752cd262374bd605c60c9607f18d5ca487b6f2fe870daf5ccc'
EXPECTED = dict(live_packets=417452, assigned=2976, eligible=486, beam=104, edits=382)


def pins():
    need(h.sha(Path(ready.__file__)) == '9629d469dae06932616dbba59efdef72e1f02c1d781879c2b4780795c29d394e'
         and h.sha(study.HERE/'KB19_DESIGN.md') == DESIGN, 'source')
    plan, _ = ready.pins(C, S)
    return plan, dict(pin=P, seal=C, report=S, design=DESIGN, source=h.sha(Path(__file__)))


def dual(actor, obs, mask, state, gen, edit, bit):
    """Keep the original stream. Verify both native calls against a direct decoder."""
    before, legal, carry = obs.clone(), mask.clone(), state.clone()
    branch = torch.Generator().set_state(gen.get_state())
    original = k.gpu._sample_categorical

    def call(stream, change, x, m, u):
        draws = []

        def capture(logits, allowed, temp, gen):
            i = len(draws)
            need(gen is stream and temp == 1 and logits.shape == (len(edit), (16, 5, 256)[i]), 'draw order')
            rng = gen.get_state()
            sampled = original(logits, allowed, temp, gen)
            draws.append((rng, sampled, logits, allowed))
            if change and i == 0:
                need((sampled[edit] < 2).all() and allowed[edit, sampled[edit] | bit].all(), 'Beam edit')
                return torch.where(edit, sampled | bit, sampled)
            return sampled

        with patch.object(k.gpu, '_sample_categorical', capture):
            packet, hidden = actor.act(x, m, u, temperature=(1., 1., 1.), gen=stream)
        need(len(draws) == 3, 'three draws')
        return packet, hidden, draws

    tap = k.gate._Tap(actor.w_actor_t)
    with patch.object(actor, 'w_actor_t', tap):
        packet, hidden, draws = call(gen, False, obs, mask, state)
    alt, other, second = call(branch, True, before.clone(), legal.clone(), carry.clone())
    for i, ((s, a, _, _), (t, b, _, _)) in enumerate(zip(draws, second, strict=True)):
        need(torch.equal(s, t) and (i == 2 or torch.equal(a, b)), 'stream before draw')
    need(torch.equal(branch.get_state(), gen.get_state()) and torch.equal(hidden, other)
         and torch.equal(packet[~edit], alt[~edit]) and torch.equal(packet[:, 2], alt[:, 2])
         and torch.equal(alt[edit, 1].long(), packet[edit, 1].long() | bit), 'non-aim parity')
    before[:, L.V4_PRIVILEGED_OFFSET:L.V4_OBS_GEO_OFFSET] = 0
    raw, updated = actor.policy.step_raw(before, carry)
    width = actor.policy.width
    need(torch.equal(hidden, updated) and torch.equal(raw[:, :width], tap.raw[:, :width])
         and actor.aim_ar and (actor.aim_blocks, actor.aim_block_w) == (16, 9), 'actor parity')
    pre = draws[2][0]
    probs = []
    for y, trace in ((packet, draws), (alt, second)):
        coeff = raw[:, :144].reshape(len(edit), 16, 9)[torch.arange(len(edit)), y[:, 1].long()]
        logits = coeff @ actor.fourier_t
        need(torch.equal(trace[2][2], logits) and torch.equal(trace[2][3], legal[:, :256] != 0),
             'native aim logits and mask')
        p = torch.softmax(logits.masked_fill(legal[:, :256] == 0, -torch.inf), dim=1)
        clone = torch.Generator().set_state(pre)
        aim = torch.multinomial(p, 1, generator=clone).flatten()
        need(p.dtype == torch.float32 and torch.equal(aim, y[:, 0])
             and torch.equal(clone.get_state(), gen.get_state()) and (legal[edit, aim[edit]] != 0).all(),
             'direct aim draw')
        probs.append(p[edit])
    return packet, hidden, torch.stack((packet[edit, 0], alt[edit, 0]), 1).int(), torch.stack(probs, 1), pre


class Pilot:
    def __init__(self, actor, tape, times, lanes, bit):
        self.actor, self.tape, self.times, self.lanes, self.bit = actor, tape, times[lanes], lanes, bit
        self.t = 0
        self.seen = np.zeros(len(lanes), bool)
        self.aims = np.empty((len(lanes), 2), np.int32)
        self.prob = np.empty((len(lanes), 2, 256), np.float32)
        self.rng = np.empty((len(lanes), torch.Generator().get_state().numel()), np.uint8)

    def init_state(self, n):
        self.carry = self.actor.policy.initial(n)
        return self.actor.init_state(n)

    def act(self, obs, mask, state, *, temperature, gen):
        need(torch.equal(self.carry, state) and temperature == (1., 1., 1.), 'incoming memory or temperature')
        at = self.times == self.t
        if at.any():
            edit = torch.zeros(len(obs), dtype=torch.bool)
            edit[self.lanes[at]] = True
            y, hidden, aims, prob, rng = dual(self.actor, obs, mask, state, gen, edit, self.bit)
            self.aims[at], self.prob[at], self.rng[at] = aims.numpy(), prob.numpy(), rng.numpy()
            self.seen[at] = True
        else:
            clean = obs.clone()
            clean[:, L.V4_PRIVILEGED_OFFSET:L.V4_OBS_GEO_OFFSET] = 0
            _, expected = self.actor.policy.step_raw(clean, self.carry)
            y, hidden = self.actor.act(obs, mask, state, temperature=temperature, gen=gen)
            need(torch.equal(hidden, expected), 'recurrent transition')
        row = self.tape[self.t]
        live = row[:, 22] >= 0
        need(np.array_equal(y.numpy()[live], row[live, :3]), 'pilot packet')
        self.carry = hidden.clone()
        self.t += 1
        return y, hidden


def inputs(task, hashes):
    name, _, rival, order, kw, encoded = task
    meta, assignment = k.native(kw, rival)
    need(k.r.sha256(bytes(assignment)).hexdigest() == encoded, 'assignment')
    kit = study.metrics.ORDERS[order]
    bit = 2 << kit.index(28)
    tape = ready.prefix(name, hashes)
    times, code, _ = ready.selection(tape, kit)
    eligible = times >= 0
    lanes = np.flatnonzero(eligible & (code < 2))
    beam = eligible & ((code & bit) != 0)
    need(eligible.sum() == len(lanes)+beam.sum(), 'other ability')
    return meta, tape, times, lanes, bit


def validate(times, lanes, tape, data):
    need(set(data) == {'times', 'lanes', 'aims', 'prob', 'rng'}, 'arrays')
    need(np.array_equal(data['times'], times) and np.array_equal(data['lanes'], lanes), 'selection')
    n = len(lanes)
    aims, p, rng = data['aims'], data['prob'], data['rng']
    need(aims.dtype == np.int32 and aims.shape == (n, 2) and ((aims >= 0) & (aims < 256)).all()
         and np.array_equal(aims[:, 0], tape[times[lanes], lanes, 0]), 'aims')
    need(p.dtype == np.float32 and p.shape == (n, 2, 256) and (p >= 0).all() and (p <= 1).all()
         and np.allclose(p.sum(2, dtype=np.float64), 1, rtol=0, atol=1e-6)
         and (np.take_along_axis(p, aims[:, :, None], 2) > 0).all(), 'probabilities')
    need(rng.dtype == np.uint8 and rng.shape == (n, torch.Generator().get_state().numel()), 'generator')
    for t in np.unique(times[lanes]):
        at = times[lanes] == t
        need((rng[at] == rng[at][0]).all(), 'shared pre-aim state')
    return dict(live_packets=int((tape[:, :, 22] >= 0).sum()), assigned=len(times),
                eligible=int((times >= 0).sum()), beam=int((times >= 0).sum())-n, edits=n)


def summarize(levels, eligible, edited, aims, tv):
    a, b = aims[edited].astype(np.int64).T
    direction = (a != 0) & (b != 0)
    gap = np.abs(a[direction]-b[direction])
    changed = (aims[:, 0] != aims[:, 1]).astype(float)
    need(not changed[~edited].any() and not tv[~edited].any(), 'unedited')
    def stat(x, use):
        return prior.display(prior.estimate(levels[use], x[use]))
    dist = prior.display(prior.estimate(levels[edited][direction], np.minimum(gap, 255-gap)))
    return dict(assigned=len(levels), eligible=int(eligible.sum()), beam=int(eligible.sum()-edited.sum()),
                edits=len(a), maps=len(np.unique(levels[edited])), changed=int(changed.sum()),
                to_neutral=int(((a != 0) & (b == 0)).sum()), from_neutral=int(((a == 0) & (b != 0)).sum()),
                both_neutral=int(((a == 0) & (b == 0)).sum()), directional=int(direction.sum()),
                tv_edits_pp=stat(tv, edited), tv_assigned_pp=stat(tv, slice(None)),
                changed_edits_pp=stat(changed, edited), changed_assigned_pp=stat(changed, slice(None)),
                distance_bins=None if dist is None else [v/100 for v in dist])


@torch.inference_mode()
def process(plan, folder, provenance, receipt=None):
    hashes = h.read(study.OUT/'complete.json')['batches']
    files, rows, counts = {}, [], dict.fromkeys(EXPECTED, 0)
    with TemporaryDirectory() as tmp:
        if receipt is None:
            actor = k.actors(plan['paths'])['mixed']['actor']
            lib = k.library(Path(tmp))
        for task in plan['tasks']:
            k.guard()
            _, _, rival, order, kw, _ = task
            dest = folder/f'{rival}_{order}.npz'
            meta, tape, times, lanes, bit = inputs(task, hashes)
            if receipt is None:
                pilot = Pilot(actor, tape, times, lanes, bit)
                game = k.play(lib, kw, rival, actors=(pilot, history.Playback(tape)), steps=150)
                need(np.array_equal(tape, game['tape']) and pilot.seen.all(), 'prefix including both masks')
                data = dict(times=times, lanes=lanes, aims=pilot.aims, prob=pilot.prob, rng=pilot.rng)
                batch = validate(times, lanes, tape, data)
                with dest.open('xb') as stream:
                    np.savez(stream, **data)
                files[dest.name] = h.sha(dest)
                with dest.with_suffix('.json').open('x') as stream:
                    json.dump(dict(**provenance, file=dest.name, sha=files[dest.name], **batch), stream, sort_keys=True)
            else:
                files[dest.name] = h.sha(dest)
                need(files[dest.name] == receipt['files'][dest.name], 'batch seal')
                with np.load(dest, allow_pickle=False) as z:
                    data = dict(z)
                batch = validate(times, lanes, tape, data)
                need(h.read(dest.with_suffix('.json')) ==
                     dict(**provenance, file=dest.name, sha=files[dest.name], **batch), 'batch receipt')
                levels, seats = (np.array([m[key] for m in meta]) for key in ('map', 'side'))
                need(sorted(zip(levels, seats)) == [(m, s) for m in range(124) for s in range(2)], 'strata')
                aims, tv = np.zeros((248, 2), np.int32), np.zeros(248)
                aims[lanes] = data['aims']
                p, q = data['prob'].astype(np.float64).transpose(1, 0, 2)
                tv[lanes] = np.abs(p-q).sum(1)/2
                rows.append((np.full(248, rival), np.full(248, order), seats, levels, times >= 0,
                             np.isin(np.arange(248), lanes), aims, tv))
            for key in counts:
                counts[key] += batch[key]
    need(len(files) == 12 and counts == EXPECTED, 'coverage')
    complete = dict(**provenance, files=files, **counts)
    if receipt is None:
        return complete
    need(complete == receipt, 'closure')
    rivals, orders, seats, *columns = map(np.concatenate, zip(*rows, strict=True))
    masks = dict(all=np.ones(len(seats), bool), dc=rivals == 'dc', r2=rivals == 'r2',
                 seat0=seats == 0, seat1=seats == 1)
    masks.update({f'order{i}': orders == i for i in range(6)})
    return {key:summarize(*(x[use] for x in columns)) for key, use in masks.items()}


def main(mode, target, *args):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd() == h.ROOT and Path(sys.prefix) == study.A/'venv'
         and not any(s.startswith('BOPL') for s in os.environ) and os.getenv('NVIDIA_TF32_OVERRIDE') == '0',
         'environment')
    k.guard()
    torch.set_float32_matmul_precision('highest')
    folder = Path(target).resolve()
    need(Path('/tmp') in folder.parents, 'scratch only')
    plan, provenance = pins()
    close = folder/'complete.json'
    if mode == 'replay' and not args:
        folder.mkdir(mode=0o700)
        result = process(plan, folder, provenance)
        k.guard()
        need(pins() == (plan, provenance), 'drift')
        with close.open('x') as stream:
            json.dump(result, stream, sort_keys=True)
        print(h.sha(close))
    else:
        need(mode == 'score' and len(args) == 1 and h.sha(close) == args[0], 'manifest')
        receipt = h.read(close)
        groups = process(plan, folder, provenance, receipt)
        need(h.sha(close) == args[0] and pins() == (plan, provenance), 'drift')
        print(json.dumps(dict(**receipt, replay=args[0], groups=groups), indent=2, allow_nan=False))


if __name__ == '__main__':
    main(*sys.argv[1:])
