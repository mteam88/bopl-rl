"""Post-request entries on the sealed KB16 tapes. No simulation or new games."""
import json
import os
from pathlib import Path

import numpy as np

import check_kb16 as audit
from kb16_timing import C, PIN, S

NAMES = {16: 'roll', 28: 'beam', 14: 'platform'}
FIRST = (*NAMES.values(), 'multi', 'unknown', 'terminal', 'live')
COMPANION = ('beam', 'platform', 'both', 'none')
AVAILABILITY = ('active', 'press_no_act', 'ready_no_press', 'never_ready')
EXPOSURE = ('shared', 'straddle', 'later')


def classify(game, kit, t, jump):
    """One edited arm. All indices are zero-based, including the last decision 149."""
    tape, ticks = game['tape'], game['ticks']
    assert len(tape) == (ticks+3)//4 and t < len(tape)
    assert set(kit) == set(NAMES)
    first = {}
    ready, pressed, full, unready = set(), set(), set(), set()
    for j in range(t+1, min(len(tape), 150)):
        row = tape[j]
        slots = [s for s in range(3) if row[12+s] > 0]
        if slots:
            first.setdefault('pilot', j)
        if tuple(row[6:9]) != tuple(kit):
            if slots:
                first.setdefault('unknown', j)
            continue
        if len(slots) > 1:
            first.setdefault('multi', j)
        for s, ability in enumerate(kit):
            name = NAMES[ability]
            if row[9+s]:
                ready.add(name)
                if row[1] & (2 << s):
                    pressed.add(name)
                    if row[22] == 65535:
                        full.add(name)
            if s in slots and name not in first:
                first[name] = j
                if not row[9+s]:
                    unready.add(name)
                if name != 'roll':
                    first.setdefault('comp', j)

    values = dict(edits=True, unknown_any='unknown' in first)
    for label, last in [('3', t+3), ('15', t+15), ('30', t+30), ('600', 149)]:
        for key in ('pilot', 'roll', 'comp'):
            values[key+label] = key in first and first[key] <= last
        values['terminal'+label] = ticks <= 4*(last+1)

    event = 'terminal' if ticks <= 600 else 'live'
    if 'pilot' in first:
        event = next(k for k in ('unknown', 'multi', *NAMES.values()) if first.get(k) == first['pilot'])
    companion = 'none'
    if 'comp' in first:
        companion = 'both' if first.get('beam') == first.get('platform') else next(
            k for k in ('beam', 'platform') if first.get(k) == first['comp'])
    values.update({'first_'+k: k == event for k in FIRST})
    values.update({'first_comp_'+k: k == companion for k in COMPANION})
    for name in ('beam', 'platform'):
        category = ('active' if name in first else 'press_no_act' if name in pressed
                    else 'ready_no_press' if name in ready else 'never_ready')
        values.update({name+'_'+k: k == category for k in AVAILABILITY})
        for key, seen in [('ready', ready), ('press', pressed), ('full', full), ('unready_act', unready)]:
            values[name+'_'+key] = name in seen
    values['jump_on'] = jump and values['comp600']
    values['jump_off'] = not jump and values['comp600']
    return values, first.get('comp')


def paired(row):
    t = row['root']
    assert 31 <= t <= 59
    jump = bool(row['base']['tape'][t, 1] & 1)
    arms = [classify(row[key], row['kit'], t, jump) for key in audit.ARMS]
    # Post hoc accounting only. Do not restrict the denominator to survivors.
    end = min(row[key]['ticks'] for key in audit.ARMS)
    for i, (values, j) in enumerate(arms):
        period = None
        if j is not None:
            period = 'shared' if 4*(j+1) <= end else 'later' if 4*j >= end else 'straddle'
        for label in EXPOSURE:
            values['exposure_'+label] = period == label
            values['only_'+label] = period == label and arms[1-i][1] is None
    a, b = (arm[0] for arm in arms)
    assert a.keys() == b.keys()
    return {key: (a[key], b[key]) for key in a}


def summary(data):
    """Input dimensions per field are map, assigned starts within map, arm."""
    results = {}
    for key, panel in data.items():
        x = panel.reshape(124, -1, 2)
        counts = x.sum(axis=(0, 1))
        changes = 100 * (x[:, :, 1] - x[:, :, 0]).mean(axis=1)
        results[key] = [int(counts[0]), int(counts[1]), float(changes.mean()),
                        float(1.96*changes.std(ddof=1)/np.sqrt(124))]
    base, early = np.moveaxis(data['comp600'], -1, 0)
    gains, losses = int((early > base).sum()), int((early < base).sum())
    assert np.array_equal(sum(data['exposure_'+k] for k in EXPOSURE), data['comp600'])
    assert sum(results['only_'+k][0] for k in EXPOSURE) == losses
    assert sum(results['only_'+k][1] for k in EXPOSURE) == gains
    return dict(assigned=base.size, gains=gains, losses=losses, counts=results)


def report():
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU with assertions required')
    root, c = audit.ROOT, audit.c
    assert c.sha(root/'complete.json') == C and c.sha(root/'report.json') == S
    receipt, plan, score = [c.load(root/(key+'.json')) for key in ('complete', 'plan', 'report')]
    assert receipt['pin'] == PIN and receipt['report'] == S
    audit.validate_plan(plan, PIN)
    seen = np.zeros((124, 2, 6, 2), bool)
    data = {}
    for row in audit.records(receipt['batches']):
        idx = row['map'], ('dc', 'r2').index(row['rival']), row['order'], row['side']
        assert not seen[idx]
        seen[idx] = True
        if row['root'] == -1:
            continue
        obs = paired(row)
        if not data:
            data = {k: np.zeros((*seen.shape, 2), np.int8) for k in obs}
        assert data.keys() == obs.keys()
        for k in obs:
            data[k][idx] = obs[k]
    assert seen.all()
    groups = {}
    for label in ('all', 'dc', 'r2', *(f'order{i}' for i in range(6))):
        rival = ('dc', 'r2').index(label) if label in ('dc', 'r2') else slice(None)
        order = int(label[-1]) if label.startswith('order') else slice(None)
        group = groups[label] = summary({k: x[:, rival, order] for k, x in data.items()})
        ref = score['groups'][label]
        assert group['assigned'] == ref['starts']
        assert group['counts']['edits'][:2] == [ref['edits']]*2
        assert group['counts']['roll3'][1] == ref['roll4_early']
    assert c.sha(root/'complete.json') == C and c.sha(root/'report.json') == S
    assert c.canonical(c.load(root/'plan.json')) == c.canonical(plan)
    return dict(pin=PIN, seal=C, score=S, source=c.sha(Path(__file__)),
                columns=['base', 'omitted', 'delta_per_100', 'half_width'], groups=groups)


if __name__ == '__main__':
    print(json.dumps(report(), indent=2, allow_nan=False))
