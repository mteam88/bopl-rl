"""Read the closed KB17 tapes. Pair by map, block, seat, and policy."""
import json
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np

import check_kb17 as audit

P = 'd693ec609dab947666985bf58ccb483426f0b3f86dac01660f6445ef1bb3fc90'
C = '9196bcb4f6db1cdf21e4cbe146aeb43de267e600b1daa529f489914fafc2791f'
S = '3aa20086daf40a762511fd8790594fa259de7b55862a6f569bef802cab7c4c16'
PARTITION = ('ambiguous', 'neither', 'supported_only', 'missing_only', 'same', 'different')
ORDERS = ('supported', 'missing')


class Entry(NamedTuple):
    decision: int
    slot: int
    ability: int
    pressed: frozenset
    candidates: frozenset
    lowest: bool


def first(tape, kit):
    """Trimmed, live pilot tape. None means no entry, slot -1 means ambiguous."""
    x = tape[:150]
    events = np.flatnonzero((x[:, 12:15] > 0).any(axis=1))
    if not len(events):
        return None
    j = int(events[0])
    row = x[j]
    active = np.flatnonzero(row[12:15] > 0)
    if len(active) != 1 or tuple(row[6:9]) != tuple(kit):
        return Entry(j, -1, -1, frozenset(), frozenset(), False)
    s = int(active[0])
    pressed = [i for i in range(3) if row[1] & (2 << i)]
    ready = [i for i in pressed if row[9+i] == 1]
    return Entry(j, s, kit[s], frozenset(kit[i] for i in pressed),
                 frozenset(kit[i] for i in ready), len(ready) >= 2 and ready[0] == s)


def compare(a, b):
    if any(e is not None and e.slot < 0 for e in (a, b)):
        category = 'ambiguous'
    elif a is None:
        category = 'neither' if b is None else 'missing_only'
    elif b is None:
        category = 'supported_only'
    else:
        category = 'same' if a.ability == b.ability else 'different'
    values = {k: category == k for k in PARTITION}
    for order, e in zip(ORDERS, (a, b), strict=True):
        values[order+'_contest'] = e is not None and len(e.candidates) >= 2
        values[order+'_lowest'] = e is not None and e.lowest
    changed = values['different']
    aligned = changed and a.lowest and b.lowest and a.candidates == b.candidates
    same_buttons = changed and a.pressed == b.pressed
    values.update(same_slot=changed and a.slot == b.slot, same_buttons=same_buttons,
                  same_time=changed and a.decision == b.decision, aligned=aligned,
                  aligned_same_buttons=aligned and same_buttons,
                  aligned_different_buttons=aligned and not same_buttons,
                  aligned_same_time=aligned and a.decision == b.decision)
    return values


def estimate(x):
    assert x.shape[0] == 124
    maps = x.reshape(124, -1).mean(axis=1)
    return [float(maps.mean()), float(1.96*maps.std(ddof=1)/np.sqrt(124))]


def gaps(x):
    # Last axis is mixed7, ordinary7, mixed8, ordinary8.
    delta = x[..., ::2] - x[..., 1::2]
    return dict(ks07=estimate(delta[..., 0]), ks08=estimate(delta[..., 1]), mean=estimate(delta))


def opening_summary(x):
    assert x.shape[-1] == 4
    counts, rates = {}, {}
    for i, name in enumerate(audit.PILOTS):
        counts[name] = int(x[..., i].sum())
        rates[name] = estimate(100*x[..., i])
    return dict(counts=counts, rates=rates, mixed_minus_ordinary=gaps(100*x))


def timing(points, ticks):
    """Centered percentage points. Axis order is map, block, seat, order, pilot."""
    assert points.shape == ticks.shape and points.shape[1:] == (4, 2, 2, 4)
    late = ticks >= 6960
    shifts = {}
    for label, keep in [('total', True), ('before6960', ~late), ('from6960', late)]:
        scores = points * keep
        shifts[label] = scores[..., 1, :] - scores[..., 0, :]
    np.testing.assert_array_equal(shifts['total'], shifts['before6960']+shifts['from6960'])
    panels = {}
    for key, blocks in [('all', slice(None)), ('dc', slice(0, 4, 2)), ('r2', slice(1, 4, 2))]:
        x = shifts['total'][:, blocks]
        panels[key] = dict(shift_pp=dict(mixed=estimate(x[..., ::2]), ordinary=estimate(x[..., 1::2])),
                           interaction_pp={label: gaps(v[:, blocks]) for label, v in shifts.items()},
                           late={name: opening_summary(late[:, blocks, :, i]) for i, name in enumerate(ORDERS)})
    panels['dc_minus_r2'] = {name: gaps(x[:, ::2]-x[:, 1::2]) for name, x in shifts.items()}
    return panels


def report():
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU with assertions required')
    root, c = audit.ROOT, audit.c
    assert c.sha(root/'complete.json') == C and c.sha(root/'report.json') == S
    receipt, plan, score = [c.load(root/(k+'.json')) for k in ('complete', 'plan', 'report')]
    assert receipt['pin'] == P and receipt['report'] == S
    audit.validate_plan(plan, P)
    tasks = list(audit.fixtures())
    assert {t[0] for t in tasks} == set(receipt['batches']) == {p.stem for p in root.glob('*.npz')}
    ticks = np.zeros((124, 4, 2, 2, 4), int)
    points = np.zeros_like(ticks)
    entries = {}
    for name, pilot, rival, condition, kw, _ in tasks:
        data = audit.full.read(root/(name+'.npz'), receipt['batches'][name])
        seed = kw['seed_base']
        b = (seed-audit.BASE)//1000
        assert rival == ('dc', 'r2')[b % 2]
        for lane, m in enumerate(np.repeat(audit.old.maps(seed), 2)):
            idx = int(m), b, lane % 2, ORDERS.index(condition), audit.PILOTS.index(pilot)
            assert ticks[idx] == 0
            ticks[idx] = data['ticks'][lane]
            points[idx] = (-50, 50, 0)[data['result'][lane]]
            kit = kw['a_kits'][lane//2]
            tape = data['tape'][:(ticks[idx]+3)//4, lane]
            assert tape[0, 6:9].tolist() == kit
            entries[idx] = first(tape, kit)
    assert ticks.all()
    fields = {k: np.zeros((124, 4, 2, 4), int) for k in compare(None, None)}
    for m, b, s, i in np.ndindex(124, 4, 2, 4):
        row = compare(entries[m, b, s, 0, i], entries[m, b, s, 1, i])
        for k, v in row.items():
            fields[k][m, b, s, i] = v
    assert (sum(fields[k] for k in PARTITION) == 1).all()
    assert (fields['aligned_same_buttons']+fields['aligned_different_buttons'] == fields['aligned']).all()
    phase = timing(points, ticks)
    panels = {}
    for key, blocks in [('all', slice(None)), ('dc', slice(0, 4, 2)), ('r2', slice(1, 4, 2))]:
        ref = score['groups'][key]
        for label, original in [('total', 'interaction'), ('before6960', 'late_draw')]:
            for pair, row in phase[key]['interaction_pp'][label].items():
                np.testing.assert_allclose(row, ref['effects_pp'][pair][original], atol=1e-11, rtol=0)
        panels[key] = dict(starts=ref['starts'], **{k: opening_summary(v[:, blocks]) for k, v in fields.items()})
    assert c.sha(root/'complete.json') == C and c.sha(root/'report.json') == S
    assert plan == c.load(root/'plan.json')
    return dict(pin=P, seal=C, report=S, source=c.sha(Path(__file__)), openings=panels, timing=phase)


if __name__ == '__main__':
    print(json.dumps(report(), indent=2, allow_nan=False))
