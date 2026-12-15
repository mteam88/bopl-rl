"""Fixed-history button queries on KB14. Only recorded actions reach the simulator."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import kb14_rank as rank
from kb14_rank import P, audit, h, history, k, need, study, torch

C = 'd41df0b63707b922402e023d59de35abb6d03dbf32b09c8c9b6566d92c4eb29e'
S = '9b8a253c5f316f8d1ea9a25e8c395a33d823efef29e2d4121e85f0e9e2d042e2'
RANK = '26b1ccbfe91f481300814114c9b7d4ceeb3ebb4886866ffe98a0f311d1c908d4'
DESIGN = 'b647b77d6af84a4c84acc7bb4e4fb1052268126090f49d277f28df6f16fab2db'
PREV = history.L.V4_PREVIOUS_OFFSET
ARMS = ('natural', 'edited')


def populations(base, early, kit):
    slot = kit.index(16)
    row = base[31]
    free = ((row[:, 22] == 65535) & (row[:, 2] == 0) & (row[:, 6:9] == kit).all(1)
            & (row[:, 9+slot] == 1) & ~(base[:31, :, 1] & 14).any(0)
            & ~base[:31, :, 12:15].any((0, 2)))
    natural = free & ((row[:, 1] & (2 << slot)) != 0) & (row[:, 12+slot] > 0)
    edited = free & ((row[:, 1] & 14) == 0)
    roots, bits = study.roots(base, kit)
    need(np.array_equal(edited, roots == 31) and (early[31, edited, 12+slot] > 0).all(), 'roots')
    expected = row.copy()
    expected[edited, 1] |= bits[edited]
    need(np.array_equal(base[:31], early[:31]) and np.array_equal(expected[:, :12], early[31, :, :12])
         and np.array_equal(expected[:, 22:], early[31, :, 22:]), 'archived edit')
    return natural, edited


def other_slots(slot):
    return [i for i in range(3) if i != slot]


def column(codes, slot):
    a, b = other_slots(slot)
    return ((codes >> (1+a)) & 1) + 2*((codes >> (1+b)) & 1)


def verify_history(obs, tape, keep):
    """The last action is present immediately even in the recurrent actor."""
    prev = obs[keep, PREV:PREV+12]
    row = tape[31, keep]
    need((tape[32, keep, 22] == 65535).all() and (row[:, 2] == 0).all(), 'mask or hold')
    angle = row[:, 0]
    theta = (angle-1)*(2*np.pi/255)
    np.testing.assert_array_equal(prev[:, 0], angle == 0)
    np.testing.assert_allclose(prev[:, 1:3], np.stack([np.cos(theta), np.sin(theta)], 1)
                               * (angle != 0)[:, None], atol=1e-7, rtol=0)
    bits = (tape[16:32, keep, 1, None] >> np.arange(4)) & 1
    np.testing.assert_array_equal(prev[:, 3:7], bits[-1])
    np.testing.assert_array_equal(prev[:, 7], 0)
    np.testing.assert_array_equal(prev[:, 8:12], np.cumprod(bits[::-1], axis=0).sum(0)/16)


def modified(obs, keep, slot, combination):
    x = obs.copy()
    for j, other in enumerate(other_slots(slot)):
        bit = (combination >> j) & 1
        x[keep, PREV+4+other] = bit
        x[keep, PREV+9+other] = bit*obs[keep, PREV+9+slot]
    return x


class Probe(history.Playback):
    def act(self, *args, **kwargs):
        packet, carry = super().act(*args, **kwargs)
        if self.t == 33:
            self.updated = carry.clone()
        return packet, carry


def query(probe, tape, keep, slot):
    obs, legal, carry, raw = probe.frames[32]
    out = np.zeros((len(keep), 4))
    if not keep.any():
        return out
    verify_history(obs, tape, keep)
    need((obs[keep, PREV+9+slot] == 1/16).all(), 'one Roll press')
    policy = probe.actor.policy
    actual = column(tape[31, :, 1], slot)
    for j in range(4):
        x = modified(obs, keep, slot, j)
        same = keep & (actual == j)
        np.testing.assert_array_equal(x[same], obs[same])
        logits, updated = policy.step_raw(torch.from_numpy(x), carry)
        need(torch.equal(logits[same], raw[same]) and
             torch.equal(updated[:, same], probe.updated[:, same]), 'observed query drift')
        out[keep, j] = history.probabilities(policy, logits, legal, slot, keep)[:, 0]
    np.testing.assert_array_equal(out[keep, actual[keep]],
                                  history.probabilities(policy, raw, legal, slot, keep)[:, 0])
    return out


def prefixes(name, hashes):
    for arm in ('base', 'early'):
        path = study.OUT/(name+'_'+arm+'.npz')
        need(h.sha(path) == hashes[path.stem], 'archive')
        with np.load(path, allow_pickle=False) as z:
            yield z['tape'][:33].copy()


@torch.inference_mode()
def replay(plan, hashes, folder):
    actor = k.actors(plan['paths'])['mixed']['actor']
    files, packets = {}, 0
    with TemporaryDirectory() as tmp, patch.object(history, 'TIMES', (31, 32)):
        lib = k.library(Path(tmp))
        for name, _, rival, order, kw, encoded in plan['tasks']:
            k.guard()
            need(k.r.sha256(bytes(k.native(kw, rival)[1])).hexdigest() == encoded, 'assignment')
            kit = study.metrics.ORDERS[order]
            base, early = prefixes(name, hashes)
            masks = populations(base, early, kit)
            arrays = {}
            for arm, tape, keep in zip(ARMS, (base, early), masks, strict=True):
                # At 31 check the unmodified sample on both arms. At 32 each
                # pilot must sample its own recorded continuation.
                expected = tape.copy()
                expected[31, :, :3] = base[31, :, :3]
                probe = Probe(expected, actor)
                player = probe if arm == 'natural' else study.runner.prior.Choose(
                    probe, base, *study.roots(base, kit))
                game = k.play(lib, kw, rival, actors=(player, history.Playback(tape)), steps=33)
                need(np.array_equal(tape, game['tape']) and tuple(probe.frames) == (31, 32), 'prefix')
                packets += int((tape[:, :, 22] >= 0).sum())
                if arm == 'natural':
                    shared = probe.frames[32][2].clone()
                else:
                    need(torch.equal(shared, probe.frames[32][2]), 'edited carry')
                arrays[arm] = query(probe, tape, keep, kit.index(16))
            dest = folder/f'{rival}_{order}.npz'
            with dest.open('xb') as stream:
                np.savez(stream, **arrays)
            files[dest.name] = h.sha(dest)
    need(len(files) == 12, 'coverage')
    return dict(files=files, live_packets=packets)


def batch(tape, kit, levels, keep, values):
    slot = kit.index(16)
    need(values.shape == (248, 4) and values.dtype == np.float64
         and ((values >= 0) & (values <= 1.000001)).all() and not values[~keep].any(), 'probabilities')
    row = tape[31, keep]
    other = other_slots(slot)
    x = values[keep]
    none, both = x[:, 0], x[:, 3]
    beam, platform = [x[:, 1 << other.index(kit.index(ability))] for ability in (28, 14)]
    observed = x[np.arange(len(row)), column(row[:, 1], slot)]
    return dict(levels=levels[keep], ready_other=(row[:, 9:12][:, other] == 1).any(1),
                drawn=(tape[32, keep, 1] & (2 << slot)) != 0, observed=observed,
                neither=none, both=both, both_minus_neither=both-none,
                beam=beam-none, platform=platform-none, interaction=both-beam-platform+none,
                observed_minus_neither=observed-none)


def summarize(rows):
    data = {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}
    levels = data.pop('levels')
    counts = np.bincount(levels, minlength=124)
    need(len(counts) == 124 and counts.sum(), 'support')
    ready = int(data.pop('ready_other').sum())
    return dict(n=len(levels), maps=int(np.count_nonzero(counts)), ready_other=ready,
                draws=int(data['drawn'].sum()), pp={
                    key: rank.ratio(np.bincount(levels, x, minlength=124), counts)
                    for key, x in data.items()})


def score(plan, hashes, folder, files):
    rows = {arm: {r: [] for r in k.RIVALS} for arm in ARMS}
    for name, _, rival, order, kw, _ in plan['tasks']:
        k.guard()
        path = folder/f'{rival}_{order}.npz'
        need(h.sha(path) == files[path.name], 'query seal')
        kit = study.metrics.ORDERS[order]
        levels = np.array([row['map'] for row in k.native(kw, rival)[0]])
        pair = list(prefixes(name, hashes))
        with np.load(path, allow_pickle=False) as z:
            need(set(z.files) == set(ARMS), 'arms')
            for arm, tape, keep in zip(ARMS, pair, populations(*pair, kit), strict=True):
                rows[arm][rival].append(batch(tape, kit, levels, keep, z[arm]))
    groups = {arm: {key: summarize([b for r in k.RIVALS if key in ('all', r) for b in rows[arm][r]])
                    for key in ('all', *k.RIVALS)} for arm in ARMS}
    for arm, n, maps, draws in [('natural', 50, 20, 45), ('edited', 2875, 124, 911)]:
        result = groups[arm]['all']
        need((result['n'], result['maps'], result['draws']) == (n, maps, draws), 'KB14 continuation')
    return groups


def pins():
    need(h.sha(Path(rank.__file__)) == RANK and h.sha(Path(history.__file__)) == rank.HISTORY
         and h.sha(Path(history.cues.__file__)) == rank.CUES
         and h.sha(study.HERE/'KB14_BUTTONS.md') == DESIGN, 'source')
    need(h.sha(study.OUT/'complete.json') == C and h.sha(study.OUT/'report.json') == S, 'KB14')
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
