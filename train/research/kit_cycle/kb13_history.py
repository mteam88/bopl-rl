"""Reproduce KB13 pilot histories and query alternate inputs without applying them."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import kb13_cues as cues
from kb13_cues import L, P, PILOTS, RIVALS, audit, h, k, need, q, torch

C = 'aefdd5c2a7ebde0460fb3221167035d219b554c0efb136ef86a725a1aeb306e1'
TIMES = (0, 30, 31, 45, 59)
FIELDS = (4, 5, 6, 7, 8, 9, 10, 13, 17)
STAGES = ('live', 'unrequested', 'legal', 'own', 'eligible', 'ready', 'quiet', 'ready_quiet')


def slot_indices(obs, enemy):
    """Identify one assigned enemy body, including kits with repeated IDs."""
    rows = obs[:, L.V4_SLOT_OFFSET:L.V4_ENTITY_OFFSET].reshape(len(obs), 24, 18)
    selected = (rows[:, :, 0] == 1) & (rows[:, :, 1] == 0) & (rows[:, :, 15] == 1)
    valid = selected.sum(1) == 3
    indices = []
    for j in range(3):
        where = selected & (rows[:, :, 3] == j/2)
        valid &= (where.sum(1) == 1) & (where & (rows[:, :, 17] == enemy[:, j, None])).any(1)
        indices.append(where.argmax(1))
    return np.stack(indices, axis=1), valid


def substitute(a, b, ia, ib, keep, fields):
    """Only copy ability information. Never copy visibility, ownership or position."""
    x = a.copy()
    def index(indices):
        return (L.V4_SLOT_OFFSET + indices[keep, :, None]*18 + np.array(fields))
    lane = np.flatnonzero(keep)[:, None, None]
    x[lane, index(ia)] = b[lane, index(ib)]
    return x


class Playback:
    def __init__(self, tape, actor=None):
        self.tape, self.actor, self.t = tape, actor, 0
        self.frames = {}

    def init_state(self, n):
        return self.actor.init_state(n) if self.actor is not None else None

    def act(self, obs, mask, state, *, temperature, gen):
        t = self.t
        self.t += 1
        row = self.tape[t]
        if self.actor is None:
            return torch.from_numpy(row[:, 3:6].copy()), None
        actor = self.actor
        if t in TIMES:
            before, legal, carry = obs.clone(), mask.clone(), state.clone()
            before[:, L.V4_PRIVILEGED_OFFSET:L.V4_OBS_GEO_OFFSET] = 0
            tap = k.gate._Tap(actor.w_actor_t)
            with patch.object(actor, 'w_actor_t', tap):
                packet, updated = actor.act(obs, mask, state, temperature=temperature, gen=gen)
            raw, hidden = actor.policy.step_raw(before, carry)
            need(torch.equal(hidden, updated) and
                 torch.equal(raw[:, :actor.policy.width], tap.raw[:, :actor.policy.width]), 'actor parity')
            self.frames[t] = before.numpy(), legal, carry, raw
        else:
            packet, updated = actor.act(obs, mask, state, temperature=temperature, gen=gen)
        live = row[:, 22] >= 0
        need(np.array_equal(packet.numpy()[live], row[live, :3]), 'pilot packet')
        return packet, updated


def replay(lib, actor, task, done):
    name, _, rival, _, kw, _ = task
    path = q.OUT/(name+'.npz')
    need(h.sha(path) == done['batches'][name], 'archive')
    with np.load(path, allow_pickle=False) as archive:
        tape = archive['tape'][:max(TIMES)+1].copy()
    probe = Playback(tape, actor)
    data = k.play(lib, kw, rival, actors=(probe, Playback(tape)), steps=len(tape))
    need(np.array_equal(data['tape'], tape) and tuple(probe.frames) == TIMES, 'prefix replay')
    meta, _ = k.native(kw, rival)
    levels = np.array([m['map'] for m in meta])
    enemy = np.repeat(kw['b_kits'], 2, axis=0)
    return tape, probe.frames, levels, enemy


def stages(tapes, t, kit, valid):
    current = tapes[:, t]
    live = (current[:, :, 22] >= 0).all(0)
    clean = live & ~(tapes[:, :t, :, 1] & 14).any((0, 1))
    legal = clean & (current[:, :, 22] == 65535).all(0)
    own = legal & (current[:, :, 6:9] == kit).all((0, 2))
    eligible = own & valid
    ready = eligible & (current[:, :, 9+kit.index(16)] == 1).all(0)
    quiet = eligible & ~tapes[:, :t, :, 17:20].any((0, 1, 3))
    return np.stack((live, clean, legal, own, eligible, ready, quiet, ready & quiet), axis=1)


def probabilities(policy, raw, legal, slot, keep):
    off = L.decoder_buttons_offset(policy.aim_fourier, policy.aim_ar)
    need((legal[keep, 256:272] != 0).all().item(), 'full mask')
    p = torch.softmax(raw[keep, off:off+16], dim=-1).double().numpy()
    need(np.isfinite(p).all() and np.allclose(p.sum(1), 1), 'probabilities')
    return np.stack([p[:, (cues.CODES & (2 << slot)) != 0].sum(1), p[:, 2:].sum(1)], axis=1)


@torch.inference_mode()
def compare(actor, left, right, kit):
    ta, fa, levels, ea = left
    tb, fb, other, eb = right
    need(np.array_equal(levels, other) and (np.bincount(levels, minlength=124) == 2).all(), 'maps')
    tapes = np.stack((ta, tb))
    masks, values = [], []
    slot = kit.index(16)
    for t in TIMES:
        obs, legal, carry, raw = zip(fa[t], fb[t], strict=True)
        ia, va = slot_indices(obs[0], ea)
        ib, vb = slot_indices(obs[1], eb)
        mask = stages(tapes, t, kit, va & vb)
        keep = mask[:, STAGES.index('eligible')]
        out = np.zeros((248, 10, 2))
        for base, dest, source in ((0, ia, ib), (1, ib, ia)):
            x, y = obs[base], obs[1-base]
            # Factor bits 1,2,4 select counter abilities, remaining observation, memory.
            for fields in ((), FIELDS, (17,)):
                hybrid = substitute(x, y, dest, source, keep, fields) if fields else x
                for memory in ((base,) if fields == (17,) else (0, 1)):
                    col = 8+base if fields == (17,) else (base ^ bool(fields)) + 2*base + 4*memory
                    logits = raw[base] if col in (0, 7) else actor.policy.step_raw(
                        torch.from_numpy(hybrid), carry[memory])[0]
                    out[keep, col] = probabilities(actor.policy, logits, legal[base], slot, keep)
        if t == 0:
            need(keep.all() and np.array_equal(out[:, 1], out[:, 7])
                 and np.array_equal(out[:, 6], out[:, 0]), 'reset exchange')
        masks.append(mask)
        values.append(out)
    sampled = ((tapes[:, :, :, 1][:, TIMES] & (2 << slot)) != 0).transpose(1, 2, 0)
    need(sampled.shape == (len(TIMES), 248, 2), "sample axes")
    return dict(levels=levels, stages=np.stack(masks), probabilities=np.stack(values),
                sampled=sampled, live_packets=(tapes[:, :, :, 22] >= 0).sum((1, 2)))


def run(pin, seal, target):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd() == h.ROOT
         and Path(sys.prefix) == q.A/'venv', 'python')
    need((pin, seal) == (P, C) and not any(x.startswith('BOPL') for x in os.environ)
         and os.getenv('NVIDIA_TF32_OVERRIDE') == '0', 'environment or seal')
    k.guard()
    torch.set_float32_matmul_precision('highest')
    audit.verify(pin, seal)
    plan = q.spec()
    need(q.digest(plan) == pin and plan == h.read(q.OUT/'plan.json'), 'plan')
    done = h.read(q.OUT/'complete.json')
    actors = k.actors(plan['paths'])
    tasks = {row[0]: row for row in plan['tasks']}
    path = Path(target).resolve()
    need(Path('/tmp') in path.parents and not path.exists(), 'fresh scratch')
    path.mkdir(mode=0o700)
    source = h.sha(Path(__file__))
    hashes = {}
    with TemporaryDirectory() as tmp:
        lib = k.library(Path(tmp))
        for pilot in PILOTS:
            actor = actors[pilot]['actor']
            for rival in RIVALS:
                for order, kit in enumerate(q.metrics.ORDERS):
                    k.guard()
                    pair = [replay(lib, actor, tasks[f'{rival}_{mode}_{order}_{pilot}'], done)
                            for mode in q.metrics.CONDITIONS]
                    output = path/f'{pilot}_{rival}_{order}.npz'
                    np.savez(output, **compare(actor, *pair, kit))
                    hashes[output.name] = h.sha(output)
    need(len(hashes) == 36 and h.sha(q.OUT/'complete.json') == C and q.spec() == plan
         and h.sha(Path(__file__)) == source, 'drift')
    receipt = dict(pin=pin, seal=seal, source=source, files=hashes)
    with (path/'complete.json').open('x') as f:
        json.dump(receipt, f, sort_keys=True)
    print(h.sha(path/'complete.json'))


if __name__ == '__main__':
    run(*sys.argv[1:])
