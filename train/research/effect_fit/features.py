"""E00 single-seat inputs. NumPy only; no actor, critic, labels or simulator.

Layout: train/bopl_{layout,rows,rays}_v4.h. Uses the structured E00 observation,
not pixels. Dropping hidden controller rows does NOT sanitize precomputed scene
features (e.g. rays and counts), or the proposing actor's history / probabilities.
"""
import numpy as np


# E00 forks.py: past observations, not necessarily previous eligible menus.
LAGS = (1, 3, 6)
COLS = np.r_[66:204, 684:792, 4812:4836]
# Slot fields: presence, timer ratio/duration, two flags, active, charge, time left.
# The strict cooldown flag (7) is NOT a simulator prediction of castability.
SLOT_FIELDS = (0, 4, 5, 6, 7, 8, 9, 13)
ID = np.eye(40, dtype=np.float32)[:, 1:]  # zero means absent / no source
ANGLE = np.arange(255) * (2 * np.pi / 255)
AIM = np.vstack(([0, 0], np.column_stack((np.cos(ANGLE), np.sin(ANGLE))))).astype('f')
BUTTONS = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype('f')
HOLD = np.eye(5, dtype=np.float32)
RAY = np.rint((np.arange(256) - 1) * 32 / 255).astype(int) % 32


def _ids(values, minimum):
    if not ((values >= minimum) & (values < 40) & (values == np.floor(values))).all():
        raise ValueError('invalid active ability ID')
    return values.astype(np.intp)


def _slots(rows, rival_visible):
    """Compact first controller prefixes by (owner, slot), keeping gaps zero.

    Writer prioritizes own controller, then rival, then clones. No per-slime
    identifier: stop at a duplicate or return to self. An unmarked clone filling
    an otherwise missing slot before a duplicate remains ambiguous.
    """
    b = len(rows)
    out = np.zeros((b, 6, len(SLOT_FIELDS)), 'f')
    ids = np.zeros((b, 6), np.intp)
    active = np.ones(b, bool)
    passed_self = np.zeros(b, bool)
    for r in rows.transpose(1, 0, 2):
        own = r[:, 1] == 1
        rival = (r[:, 15] == 1) & (r[:, 14] == 1) & rival_visible
        active &= (r[:, 0] == 1) & ((own & ~passed_self) | (~own & rival))
        passed_self |= ~own
        i = np.flatnonzero(active)
        slot = 2 * r[i, 3]
        if not np.isin(slot, (0, 1, 2)).all():
            raise ValueError('invalid controller slot')
        j = slot.astype(np.intp) + 3 * passed_self[i]
        fresh = ids[i, j] == 0
        active[i] = fresh
        i, j = i[fresh], j[fresh]
        out[i, j] = r[i][:, SLOT_FIELDS]
        ids[i, j] = _ids(r[i, 17], 1)
    return out, ids


def _motion(x):
    # In the 66:204 slice: opponent player at 44, position-known at 44+16.
    x = x.copy()
    x[x[:, 60] != 1, 44:100] = 0
    return x


def _context(obs, lag):
    b = len(obs)
    motion = _motion(obs[:, 66:204])
    flat = np.concatenate((obs[:, :66], motion, obs[:, 204:492], obs[:, 4812:]), axis=1)
    state, ids = _slots(obs[:, 684:792].reshape(b, 6, 18), motion[:, 60] == 1)
    slots = np.concatenate((state, ID[ids]), axis=-1)
    parts = [flat, slots.reshape(b, 6 * slots.shape[-1])]
    for past in lag.transpose(1, 0, 2):
        valid = past[:, :1] == 1
        old = np.where(valid, past[:, 1:], np.float32(0))
        body = _motion(old[:, :138])
        signals, keys = _slots(old[:, 138:246].reshape(b, 6, 18), body[:, 60] == 1)
        # Changes in cooldown fields only meaningful for the same ability.
        same = keys == ids
        delta = np.concatenate((motion - body, flat[:, -24:] - old[:, -24:],
                                (ids != keys), ((state - signals) * same[..., None]).reshape(b, 48)), axis=1)
        parts.extend((valid, np.where(valid, delta, np.float32(0))))
    return np.concatenate(parts, axis=1), flat, slots[:, :3]


def _action(flat, own, menu, logp):
    """No raw/alternative indicator or positional feature. Same map for all four."""
    aim, buttons, hold = menu.transpose(2, 0, 1)
    dirs, bits = AIM[aim], BUTTONS[buttons]
    x, y = dirs.transpose(2, 0, 1)
    # Along and perpendicular to aim: direction to rival, both velocities,
    # relative velocity, previous aim and own body right vector (cos, sin).
    vec = flat[:, [156, 155, 87, 88, 131, 132, 157, 158, 167, 168, 91, 90]].reshape(len(flat), 6, 2)
    vx, vy = vec[:, None, :, 0], vec[:, None, :, 1]
    along = x[..., None] * vx + y[..., None] * vy
    cross = x[..., None] * vy - y[..., None] * vx
    rays = flat[:, 204:460].reshape(len(flat), 32, 8)
    hit = rays[np.arange(len(flat))[:, None], RAY[aim]] * (aim != 0)[..., None]
    pressed = bits[:, :, 1:]
    selected = (pressed[..., None] * own[:, None, :, :8]).reshape(len(flat), 4, 24)
    requested = pressed @ own[:, :, 8:]
    ready = (pressed * own[:, None, :, 4]) @ own[:, :, 8:]
    return np.concatenate((bits, bits - flat[:, None, 169:173], HOLD[hold],
                           -np.log1p(np.maximum(-logp, 0)), (aim == 0)[..., None], dirs,
                           np.stack((x*x-y*y, 2*x*y), axis=-1), along, cross, hit,
                           selected, requested, ready), axis=-1)


def pack(obs, lag, menu, logp):
    """Pack [B,4836], [B,3,271], [B,4,3], [B,4,3] into contiguous float32.

    context [B,1449], action [B,4,143], entities [B,48,86], slimes [B,32,42].
    Each set also has a NAME_mask [B,N] with 1 for present, 0 for padding.
    Empty batches supported. The critic region [4764,4812) is never selected.
    """
    obs, lag, menu, logp = map(np.asarray, (obs, lag, menu, logp))
    if obs.ndim != 2 or obs.shape[1] != 4836:
        raise ValueError('expected a batch of E00 single-seat observations')
    b = len(obs)
    if lag.shape != (b, 3, 271) or menu.shape != (b, 4, 3) or logp.shape != menu.shape:
        raise ValueError('unaligned E00 features')
    if not np.isin(lag[..., 0], (0, 1)).all():
        raise ValueError('invalid lag presence')
    if menu.dtype.kind not in 'iu' or not ((menu >= 0) & (menu < [256, 16, 5])).all():
        raise ValueError('invalid action tuple')
    if not np.isfinite(logp).all():
        raise ValueError('nonfinite log probabilities')
    context, flat, own = _context(obs, lag)
    result = {'context': context, 'action': _action(flat, own, menu, logp)}
    for name, rows in [('entities', obs[:, 1116:3420].reshape(b, 48, 48)),
                       ('slimes', obs[:, 3420:4764].reshape(b, 32, 42))]:
        mask = rows[..., 0]
        if not np.isin(mask, (0, 1)).all():
            raise ValueError(f'invalid {name} mask')
        values = np.where(mask[..., None] == 1, rows, np.float32(0))
        if name == 'entities':
            values = np.concatenate((values[..., :-1], ID[_ids(values[..., -1], 0)]), axis=-1)
        result[name], result[name + '_mask'] = values, mask
    result = {k: np.ascontiguousarray(v, np.float32) for k, v in result.items()}
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError('nonfinite packed features')
    return result
