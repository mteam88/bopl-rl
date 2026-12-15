"""KB13 decision-zero sensitivity. Reset only. Never step a game or edit a tape."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import kb13 as q
import check_kb13 as audit
from kb13 import k, need, h, PILOTS, RIVALS
from kb04 import torch

L = k.gpu.layout
P = '5714795d44c2d99f90f98ab8ac5aa20a6e4648cc9979b62cc45d6e922810fdff'
CODES = np.arange(16)
DIFFS = ('ability_bits', 'jump_bit', 'angle', 'hold', 'other_features', 'mask')


def reset(lib, kw, rival):
    meta, task = k.native(kw, rival)
    with k.pool_for(lib, task) as pool:
        def copy(fn, width):
            return np.ctypeslib.as_array(fn(pool), shape=(248, width)).copy()
        x = copy(lib.gpu_eval_obs_a, L.V4_OBS_TOTAL)
        mask = copy(lib.gpu_eval_mask_a, L.LOGITS)
    need((x[:, 2] == 0).all() and (x[:, 13] == 1).all(), 'clock')
    # Discard the critic-only features before any comparison or model query.
    x[:, L.V4_PRIVILEGED_OFFSET:L.V4_OBS_GEO_OFFSET] = 0
    # Use the physical seat assignment. Both members of each pair see the same rival kit.
    enemy = np.array([m['kits'][:3] if m['side'] else m['kits'][3:] for m in meta])
    need(np.array_equal(enemy, np.repeat(kw['b_kits'], 2, axis=0)), 'seat assignment')
    return x, mask, np.array([m['map'] for m in meta]), enemy


def positions(obs, enemy):
    rows = obs[:, L.V4_SLOT_OFFSET:L.V4_ENTITY_OFFSET].reshape(len(obs), 24, 18)
    owner = (rows[:, :, 0] == 1) & (rows[:, :, 1] == 0) & (rows[:, :, 15] == 1)
    need((owner.sum(1) == 3).all() and np.shape(enemy) == (len(obs), 3), 'rival slots')
    lane, index = np.nonzero(owner)
    by_slot = np.argsort(rows[lane, index, 3].reshape(-1, 3), axis=1)
    index = np.take_along_axis(index.reshape(-1, 3), by_slot, axis=1)
    where = np.arange(len(obs))[:, None], index
    selected = rows[where]
    need((selected[:, :, 3] == [0., .5, 1.]).all() and
         np.array_equal(selected[:, :, 17], enemy), 'rival IDs')
    return rows, where


def exchange(a, b, enemy_a, enemy_b):
    # Both hybrids inherit row positions and the legal action mask of the recipient.
    x, y = a.copy(), b.copy()
    rx, ix = positions(x, enemy_a)
    ry, iy = positions(y, enemy_b)
    rx[ix], ry[iy] = ry[iy], rx[ix]
    return x, y


@torch.inference_mode()
def query(actor, obs, mask, seed, recorded=None):
    n = len(obs)
    x, legal = torch.from_numpy(obs), torch.from_numpy(mask)
    policy = actor.policy
    raw, state = policy.step_raw(x, policy.initial(n))
    if recorded is not None:
        tap = k.gate._Tap(actor.w_actor_t)
        with patch.object(actor, 'w_actor_t', tap):
            packet, updated = actor.act(x, legal, actor.init_state(n),
                                        gen=torch.Generator().manual_seed(seed*13+1))
        need(torch.equal(state, updated) and torch.equal(raw[:, :policy.width], tap.raw[:, :policy.width]),
             'actor parity')
        need(np.array_equal(packet.numpy(), recorded), 'decision-zero packet')
    off = L.decoder_buttons_offset(policy.aim_fourier, policy.aim_ar)
    logits = raw[:, off:off+16].masked_fill(legal[:, 256:272] == 0, -torch.inf)
    probs = torch.softmax(logits, -1).double().numpy()
    need(np.isfinite(probs).all() and np.allclose(probs.sum(1), 1), 'button probabilities')
    return probs


def measures(kit, a, x, y, b):
    # a=random, x=random with counter slots, y=counter with random slots, b=counter.
    def tv(d):
        return np.abs(d).sum(1)*.5
    slot = ((x-a)+(b-y))*.5
    rest = ((y-a)+(b-x))*.5
    np.testing.assert_allclose(slot+rest, b-a, atol=1e-12, rtol=0)
    random_tv, counter_tv = tv(x-a), tv(b-y)
    result = dict(tv=tv(b-a), slots_tv=(random_tv+counter_tv)*.5,
                  slots_tv_random=random_tv, slots_tv_counter=counter_tv)
    choices = dict(jump=(CODES & 1) != 0, any_ability=CODES >= 2,
                   multi=np.array([(int(c) >> 1).bit_count() > 1 for c in CODES]))
    for i, ability in enumerate(kit):
        choices[q.metrics.NAMES[ability]] = (CODES & (2 << i)) != 0
    for name, keep in choices.items():
        for prefix, effect in [('', b-a), ('slots_', slot), ('rest_', rest)]:
            result[prefix+name] = effect[:, keep].sum(1)
    return result


def evaluate(actor, left, right, kit, seed, packets):
    a, ma, levels, enemy_a = left
    b, mb, other, enemy_b = right
    need(np.array_equal(levels, other) and (np.bincount(levels, minlength=124) == 2).all(), 'map pairs')
    x, y = exchange(a, b, enemy_a, enemy_b)
    pa, pb = packets
    values = measures(kit, query(actor, a, ma, seed, pa), query(actor, x, ma, seed),
                      query(actor, y, mb, seed), query(actor, b, mb, seed, pb))
    changed = pa ^ pb
    values.update(ability_bits=(changed[:, 1] & 14) != 0, jump_bit=(changed[:, 1] & 1) != 0,
                  angle=changed[:, 0] != 0, hold=changed[:, 2] != 0, mask=(ma != mb).any(1),
                  other_features=(x != b).any(1) | (y != a).any(1))
    return {key: np.bincount(levels, weights=v, minlength=124) for key, v in values.items()}


def estimate(values):
    need(values.shape == (124,), 'maps')
    return [float(values.mean()), float(1.96*values.std(ddof=1)/124**.5)]


def summarize(data):
    result = {}
    for label, rivals in [('all', RIVALS), *((r, (r,)) for r in RIVALS)]:
        n = 12*len(rivals)
        pilots, maps = {}, {}
        for pilot in PILOTS:
            rows = [data[pilot, r, j] for r in rivals for j in range(6)]
            totals = {key: sum(row[key] for row in rows) for key in rows[0]}
            maps[pilot] = {key: 100*v/n for key, v in totals.items()}
            pilots[pilot] = dict(counts={key: int(totals[key].sum()) for key in DIFFS},
                                 pp={key: estimate(v) for key, v in maps[pilot].items()})
        gaps = {ref: {key: estimate(v-maps[ref][key]) for key, v in maps['mixed'].items()}
                for ref in ('ordinary', 'blend')}
        result[label] = dict(pairs=124*n, pilots=pilots, mixed_minus_pp=gaps)
    return result


def run(pin, seal):
    need(sys.dont_write_bytecode and Path.cwd() == h.ROOT and Path(sys.prefix) == q.A/'venv', 'python')
    need(__debug__ and pin == P and not any(x.startswith('BOPL') for x in os.environ)
         and os.getenv('NVIDIA_TF32_OVERRIDE') == '0', 'environment or pin')
    k.guard()
    torch.set_float32_matmul_precision('highest')
    audit.verify(pin, seal)
    plan = q.spec()
    need(q.digest(plan) == P and plan == h.read(q.OUT/'plan.json'), 'plan')
    done = h.read(q.OUT/'complete.json')
    actors = k.actors(plan['paths'])
    tasks = {row[0]: row for row in plan['tasks']}
    data = {}
    with TemporaryDirectory() as tmp:
        lib = k.library(Path(tmp))
        for rival in RIVALS:
            for order, kit in enumerate(q.metrics.ORDERS):
                k.guard()
                inputs = []
                for mode in q.metrics.CONDITIONS:
                    kw = tasks[f'{rival}_{mode}_{order}_ordinary'][4]
                    inputs.append(reset(lib, kw, rival))
                for pilot in PILOTS:
                    packets = []
                    for mode in q.metrics.CONDITIONS:
                        name = f'{rival}_{mode}_{order}_{pilot}'
                        path = q.OUT/(name+'.npz')
                        need(h.sha(path) == done['batches'][name], 'archive')
                        with np.load(path, allow_pickle=False) as archive:
                            packets.append(archive['tape'][0, :, :3].copy())
                    data[pilot, rival, order] = evaluate(actors[pilot]['actor'], *inputs,
                                                         kit, kw['seed_base'], packets)
    need(h.sha(q.OUT/'complete.json') == seal and h.sha(q.OUT/'report.json') == done['report']
         and q.spec() == plan, 'drift')
    return dict(pin=pin, seal=seal, source=h.sha(Path(__file__)), groups=summarize(data))


if __name__ == '__main__':
    print(json.dumps(run(*sys.argv[1:]), indent=2, allow_nan=False))
