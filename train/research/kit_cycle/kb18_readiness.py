"""KB18 adjacent Beam timer queries. Only unmodified base play enters the simulator."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import check_kb18 as audit
import kb15_history as prior
import kb18 as study
from kb15_history import history
from kb18 import h, k, need, torch

P = 'eaedd435d1ef8d2cc2e63fcd1388e1bc433f537dfb7b0cb43783c8366523bc50'
DESIGN = 'fb99ec00062d395a1b4b219321dae5c568614898e40f3a6ba8ec8ecde55f52c4'
FIELDS = np.array([4, 6, 7, 13])
L = history.L


def candidate(tape, kit):
    """Stop at the first readiness, without selecting on this draw or activation."""
    r = audit.parent.trigger(tape, kit)
    roll, beam, platform = map(kit.index, (16, 28, 14))
    if r < 0 or tape[r, 12+roll] <= 0:
        return -1
    for t in range(r+1, min(len(tape), 150)):
        row = tape[t]
        if tape[t-1, 12+beam] or tape[t-1, 12+platform] or tuple(row[6:9]) != tuple(kit):
            return -1
        if row[9+beam]:
            if row[9+roll] or row[9+platform] or row[2] or row[22] != 65535:
                return -1
            need(row[9+beam] == 1 and tape[t-1, 9+beam] == 0, 'timer transition')
            return t
    return -1


def selection(tape, kit):
    times = np.array([candidate(lane, kit) for lane in tape.transpose(1, 0, 2)])
    lanes = np.arange(len(times))
    code = np.where(times >= 0, tape[times, lanes, 1], -1)
    need(((code[times >= 0] >= 0) & (code[times >= 0] < 16)).all(), 'buttons')
    np.testing.assert_array_equal(np.where(code < 2, times, -1), study.roots(tape, kit)[0])
    mask_fail = (times >= 0) & (tape[times-1, lanes, 22] != 65535)
    return times, code, mask_fail


class Adjacent(history.Playback):
    """Pack each candidate at its original batch index, retaining both incoming states."""
    def __init__(self, tape, actor, times):
        super().__init__(tape, actor)
        self.times, self.packed = times, [None, None]
        self.seen = np.zeros((2, len(times)), bool)

    def act(self, *args, **kwargs):
        t = self.t
        packet, updated = super().act(*args, **kwargs)
        if t in self.frames:
            x, mask, state, logits = self.frames.pop(t)
            for side in (0, 1):
                use = self.times == t+1-side
                if not use.any():
                    continue
                if self.packed[side] is None:
                    self.packed[side] = x.copy(), mask.clone(), state.clone(), logits.clone(), updated.clone()
                else:
                    a, m, u, y, z = self.packed[side]
                    a[use], m[use], u[:, use] = x[use], mask[use], state[:, use]
                    y[use], z[:, use] = logits[use], updated[:, use]
                self.seen[side] |= use
        return packet, updated


def locate(x, kit):
    rows = x[:, L.V4_SLOT_OFFSET:L.V4_ENTITY_OFFSET].reshape(len(x), 24, 18)
    owned = (rows[:, :, 0] == 1) & (rows[:, :, 1] == 1)
    valid = owned.sum(1) == 3
    for j, ability in enumerate(kit):
        hit = owned & (rows[:, :, 3] == j/2)
        valid &= (hit.sum(1) == 1) & (hit & (rows[:, :, 17] == ability)).any(1)
        if ability == 28:
            offset = L.V4_SLOT_OFFSET + 18*hit.argmax(1)
    return offset, valid


def swap(x, y, kit, eligible):
    a, before = locate(x, kit)
    b, after = locate(y, kit)
    valid = before & after
    lanes = np.flatnonzero(eligible & valid)
    i, j = a[lanes], b[lanes]
    need((x[lanes, i+7] == 0).all() and (y[lanes, j+7] == 1).all(), 'feature transition')
    np.testing.assert_array_equal(x[lanes, i+5], y[lanes, j+5])
    left, right = x.copy(), y.copy()
    first = (lanes[:, None], i[:, None]+FIELDS)
    second = (lanes[:, None], j[:, None]+FIELDS)
    left[first], right[second] = y[second], x[first]
    return left, right, valid


def query(policy, frames, kit, times, mask_fail):
    prob = np.zeros((len(times), 4, 2), np.float64)
    candidates = times >= 0
    if not candidates.any():
        return prob, candidates
    eligible = candidates & ~mask_fail
    left, right, valid = swap(frames[0][0], frames[1][0], kit, eligible)
    take = eligible & valid
    for (x, m, u, y, z), hybrid, observed, changed in zip(frames, (left, right), (0, 3), (1, 2), strict=True):
        raw, updated = policy.step_raw(torch.from_numpy(x), u)
        need(torch.equal(raw[candidates], y[candidates]) and
             torch.equal(updated[:, candidates], z[:, candidates]), 'repacked actor')
        if take.any():
            alternate = policy.step_raw(torch.from_numpy(hybrid), u)[0]
            for col, logits in ((observed, raw), (changed, alternate)):
                prob[take, col] = history.probabilities(policy, logits, m, kit.index(28), take)
    return prob, candidates & ~valid


def prefix(name, hashes):
    path = study.OUT/(name+'_base.npz')
    need(h.sha(path) == hashes[path.stem], 'archive')
    with np.load(path, allow_pickle=False) as archive:
        return archive['tape'][:150].copy()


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
            tape = prefix(name, hashes)
            times, code, mask_fail = selection(tape, kit)
            pilot = Adjacent(tape, actor, times)
            at = times[times >= 0]
            with patch.object(history, 'TIMES', set(np.r_[at-1, at])):
                game = k.play(lib, kw, rival, actors=(pilot, history.Playback(tape)), steps=150)
            need(np.array_equal(tape, game['tape']) and (pilot.seen == (times >= 0)).all(), 'prefix')
            packets += int((tape[:, :, 22] >= 0).sum())
            prob, row_fail = query(actor.policy, pilot.packed, kit, times, mask_fail)
            dest = folder/f'{rival}_{order}.npz'
            with dest.open('xb') as stream:
                np.savez(stream, times=times, code=code, mask_fail=mask_fail, row_fail=row_fail, prob=prob)
            files[dest.name] = h.sha(dest)
    need(len(files) == 12, 'coverage')
    return dict(files=files, live_packets=packets)


def effects(levels, values):
    a, b, c, d = values.T
    timer = ((d-c)+(b-a))/2
    rest = ((c-a)+(d-b))/2
    np.testing.assert_allclose(timer+rest, d-a, rtol=0, atol=1e-14)
    data = dict(A=a, B=b, C=c, D=d, D_minus_C=d-c, B_minus_A=b-a, D_minus_A=d-a,
                timer=timer, remaining=rest, absolute_D_minus_C=np.abs(d-c))
    return {key:prior.display(prior.estimate(levels, x)) for key, x in data.items()}


def summarize(levels, code, beam, mask_fail, row_fail, prob):
    candidate = code >= 0
    take = candidate & ~mask_fail & ~row_fail
    quiet = candidate & (code < 2)
    need(not (row_fail & ~candidate).any() and not prob[~take].any(), 'excluded')
    need(((prob >= 0) & (prob <= 1.000001)).all() and (prob[:, :, 0] <= prob[:, :, 1]+1e-14).all(), 'mass')

    def group(use):
        return dict(n=int(use.sum()), maps=len(np.unique(levels[use])),
                    beam_pp=effects(levels[use], prob[use, :, 0]), any_pp=effects(levels[use], prob[use, :, 1]))

    return dict(assigned=len(code), candidates=int(candidate.sum()), candidate_maps=len(np.unique(levels[candidate])),
                any=int((code >= 2).sum()), beam=int((candidate & ((code & beam) != 0)).sum()),
                no_ability=int(quiet.sum()), mask_fail=int(mask_fail.sum()), row_fail=int(row_fail.sum()),
                both_fail=int((row_fail & mask_fail).sum()), analyzed=group(take), missed=group(take & quiet))


def score(plan, hashes, folder, files):
    rows = []
    for name, _, rival, order, kw, _ in plan['tasks']:
        k.guard()
        path = folder/f'{rival}_{order}.npz'
        need(h.sha(path) == files[path.name], 'query seal')
        levels = np.array([m['map'] for m in k.native(kw, rival)[0]])
        need((np.bincount(levels, minlength=124) == 2).all() and len(levels) == 248, 'maps')
        kit = study.metrics.ORDERS[order]
        times, code, mask_fail = selection(prefix(name, hashes), kit)
        with np.load(path, allow_pickle=False) as z:
            need(set(z.files) == {'times','code','mask_fail','row_fail','prob'}, 'arrays')
            for field, data in zip(('times', 'code', 'mask_fail'), (times, code, mask_fail), strict=True):
                np.testing.assert_array_equal(z[field], data)
            fail, prob = z['row_fail'], z['prob']
            need(fail.dtype == bool and fail.shape == (248,) and prob.dtype == np.float64
                 and prob.shape == (248, 4, 2), 'shape')
            rows.append((rival, (levels, code, np.full(248, 2 << kit.index(28)), mask_fail, fail, prob)))
    ref = h.read(study.OUT/'report.json')['groups']
    result = {}
    for label in ('all', *k.RIVALS):
        batches = [row for rival, row in rows if label in ('all', rival)]
        group = summarize(*(np.concatenate(col) for col in zip(*batches, strict=True)))
        need((group['assigned'], group['no_ability']) == (ref[label]['starts'], ref[label]['edits']), 'edits')
        result[label] = group
    return result


def pins(seal, report):
    need(h.sha(Path(history.__file__)) == 'c3352d7bbb8178aac32c5914ff4e9d6660de6e024491f05bcaac2bec5c9314c9'
         and h.sha(Path(history.cues.__file__)) == '3ec88c525ae5fd783bc27aeaefa514f0d4ce28afd2d74397e08467a0d8195a9d'
         and h.sha(Path(prior.__file__)) == 'c9de59c55673253756a366f42142c33a17f70a7cbc58d3fbd2c234fde739ed94'
         and h.sha(study.HERE/'KB18_READINESS.md') == DESIGN, 'source')
    need(h.sha(study.OUT/'complete.json') == seal and h.sha(study.OUT/'report.json') == report, 'KB18')
    plan = study.spec()
    need(study.digest(plan) == P and h.read(study.OUT/'plan.json') == plan, 'plan')
    return plan, dict(pin=P, seal=seal, report=report, design=DESIGN, source=h.sha(Path(__file__)))


def main(mode, seal, report, target, *args):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd() == h.ROOT and Path(sys.prefix) == study.A/'venv'
         and not any(s.startswith('BOPL') for s in os.environ) and os.getenv('NVIDIA_TF32_OVERRIDE') == '0',
         'environment')
    k.guard()
    torch.set_float32_matmul_precision('highest')
    folder = Path(target).resolve()
    need(Path('/tmp') in folder.parents, 'scratch only')
    plan, provenance = pins(seal, report)
    need(audit.verify(P, seal)['report'] == report, 'reconstruction')
    hashes = h.read(study.OUT/'complete.json')['batches']
    close = folder/'complete.json'
    if mode == 'replay' and not args:
        folder.mkdir(mode=0o700)
        result = replay(plan, hashes, folder)
        k.guard()
        need(pins(seal, report) == (plan, provenance), 'drift')
        with close.open('x') as stream:
            json.dump(dict(**provenance, **result), stream, sort_keys=True)
        print(h.sha(close))
    else:
        need(mode == 'score' and len(args) == 1 and h.sha(close) == args[0], 'manifest')
        receipt = h.read(close)
        need(all(receipt[key] == v for key, v in provenance.items()) and len(receipt['files']) == 12, 'receipt')
        groups = score(plan, hashes, folder, receipt['files'])
        need(h.sha(close) == args[0] and pins(seal, report) == (plan, provenance), 'drift')
        print(json.dumps(dict(**receipt, replay=args[0], groups=groups), indent=2, allow_nan=False))


if __name__ == '__main__':
    main(*sys.argv[1:])
