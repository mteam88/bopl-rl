"""X01 policy boundary. No world, opponent, search handle or actual critic input."""
import numpy as np

import fit
import layout
from proxy import THRESHOLD

TRUTH = slice(layout.V4_PRIVILEGED_OFFSET, layout.V4_OBS_SIZE)


def own_slots(obs):
    kit = [0]*3
    ready = [[0, 0] for _ in kit]
    for r in obs[layout.V4_SLOT_OFFSET:layout.V4_ENTITY_OFFSET].reshape(24, 18):
        if not r[0] or not r[1]:  # own controller precedes the opposing controller
            break
        slot = int(r[3]*2)
        assert 0 <= slot < 3 and r[3]*2 == slot and 1 <= r[-1] <= 39 and int(r[-1]) == r[-1]
        if kit[slot]:  # repeated slot: don't replace with a clone's ID
            break
        kit[slot] = int(r[-1])
        ready[slot] = r[6:8].astype(int).tolist()
    return kit, ready


def placebo(model, key):
    rng = np.random.default_rng([key >> 32, key & 0xffffffff, 81560001])
    return fit.placebo(model, rng.random(), rng.integers(3))


def decide(proxy, menu, model, arm, obs, mask, state, rng, key):
    """Stateless except for explicit own-seat recurrence and three raw draws."""
    assert arm in ('R','P','S') and not obs[TRUTH].any()
    row, nxt, y, _ = proxy.step(obs, state)
    raw, rng = menu.raw(row, mask, rng)
    raw = raw.tolist()
    v = float(row[-1])
    choices, idx = None, 0
    if arm != 'R' and v <= THRESHOLD:
        options, _ = menu.build(row, mask, raw, key)
        choices = options.tolist()
        assert choices[0] == raw and len(set(map(tuple, choices))) == 4
        idx = placebo(model, key) if arm == 'P' else fit.choose(model, y, own_slots(obs)[0], options)
    return nxt, rng, raw, v, choices, idx
