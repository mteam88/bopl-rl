"""Exploratory KB13 first activation timing, after both registered checks."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np

import check_kb13 as audit

ABILITIES = ('roll', 'beam', 'platform')
CASES = ('unpressed', 'previous_unknown', 'new', 'repeated')
STATES = ('not_ready', 'only_ready', 'others_unpressed', 'contest_first', 'contest_later')
FIELDS = ('none', 'unknown', 'multiple', 'none_ongoing', 'no_request_ongoing',
          'silent_with_free_roll', 'silent_with_free_roll_by240', 'silent_rival_activated',
          'silent_rival_requested_no_activation',
          'request_through120', 'activated_through120', 'request_through240',
          *(f'{ability}_{field}' for ability in ABILITIES
            for field in (*CASES, *STATES, 'locked', 'before241', 'from241')))


def classify(tape, kit):
    events = Counter()
    if (tape[:30, 1] & 14).any():
        events['request_through120'] = 1
    if (tape[:60, 1] & 14).any():
        events['request_through240'] = 1
    windows = np.flatnonzero(tape[:, 12:15].any(1))
    if not windows.size:
        events['none'] = 1
        return events
    t = int(windows[0])
    events['activated_through120'] = int(t < 30)
    row = tape[t]
    if tuple(row[6:9]) != tuple(kit):
        events['unknown'] = 1
        return events
    if row[12:15].sum() != 1:
        events['multiple'] = 1
        return events
    slot = int(row[12:15].argmax())
    prefix = audit.ABILITIES[kit[slot]]+'_'
    events[prefix+('before241' if t < 60 else 'from241')] = 1
    events[prefix+'locked'] = int(int(row[22]).bit_count() == 1)
    bit = 2 << slot
    if not (row[1] & bit):
        transition = 'unpressed'
    elif t and tuple(tape[t-1, 6:9]) != tuple(kit):
        transition = 'previous_unknown'
    else:
        transition = 'repeated' if t and tape[t-1, 1] & bit else 'new'
    events[prefix+transition] = 1

    ready = list(np.flatnonzero(row[9:12]))
    other = [i for i in ready if i != slot and row[1] & (2 << i)]
    if transition == 'unpressed':
        return events
    if slot not in ready:
        state = 'not_ready'
    elif len(ready) == 1:
        state = 'only_ready'
    elif not other:
        state = 'others_unpressed'
    else:
        state = 'contest_first' if slot < min(other) else 'contest_later'
    events[prefix+state] = 1
    return events


def free_roll(tape, kit):
    # Timer and input mask only. There may be other restrictions on casting.
    slot = tuple(kit).index(16)
    return ((tape[:, 6:9] == kit).all(1) & (tape[:, 9+slot] == 1)
            & (tape[:, 22] == 65535))


def initial_angles(pairs):
    # Code zero is neutral. The other 255 codes wrap at one revolution.
    a, b = np.array(pairs).transpose(1, 2, 0)
    same = (a[1:] == b[1:]).all(0)
    active = same & (a[0] != 0) & (b[0] != 0)
    dist = np.abs(a[0, active]-b[0, active])
    degrees = np.minimum(dist, 255-dist) * (360/255)
    return dict(pairs=len(pairs), same_buttons_hold=int(same.sum()),
                changed_angle_same_buttons_hold=int((same & (a[0] != b[0])).sum()),
                both_directional_same_buttons_hold=int(active.sum()),
                directional_quartiles_deg=np.percentile(degrees, [25, 50, 75]).tolist()
                if degrees.size else None)


def silent_by_rival(data):
    # Every rival has one world per map with the same 12 seats/orders per condition.
    keys = ('no_request_ongoing', 'silent_with_free_roll_by240', 'silent_rival_activated',
            'silent_rival_requested_no_activation')
    result = {}
    for rival, block in zip(audit.RIVALS, data, strict=True):
        table = result[rival] = {}
        for i, pilot in enumerate(audit.PILOTS):
            pilot_rows = table[pilot] = {}
            for key in keys:
                a, b = block[:, i, :, FIELDS.index(key)]
                pilot_rows[key] = dict(random=int(a.sum()), counter=int(b.sum()),
                                       counter_minus_random_pp=audit.estimate(b-a, 1488, 100))
    return result


def analyze(pin, seal):
    verified = audit.verify(pin, seal)
    receipt = audit.c.load(audit.ROOT/'complete.json')
    primary = audit.c.load(audit.ROOT/'report.json')
    data = np.zeros((2, 2, 3, 124, len(FIELDS)), np.int64)
    starts = np.zeros(data.shape[:-1], np.int64)
    first = {p: {} for p in audit.PILOTS}
    silent = {(i, p): [] for i in range(2) for p in audit.PILOTS}
    for row in audit.records(receipt['batches']):
        key = int(tuple(row['enemy']) == audit.COUNTER), audit.PILOTS.index(row['pilot']), row['map']
        tape, pilot = row['tape'], row['pilot']
        pair = first[pilot].setdefault((row['seed'], row['order'], row['side']), {})
        assert key[0] not in pair
        pair[key[0]] = tape[0, :3].copy()
        events = classify(tape, row['kit'])
        if row['outcome'] == 'ongoing':
            events['none_ongoing'] = events['none']
            if not (tape[:, 1] & 14).any():
                assert len(tape) == 150 and events['none']
                events['no_request_ongoing'] = 1
                available = free_roll(tape, row['kit'])
                events['silent_with_free_roll'] = int(available.any())
                events['silent_with_free_roll_by240'] = int(available[:60].any())
                if tape[:, 17:20].any():
                    events['silent_rival_activated'] = 1
                elif (tape[:, 4] & 14).any():
                    events['silent_rival_requested_no_activation'] = 1
                silent[key[0], pilot].append(int(available.sum()))
        assert events.keys() <= set(FIELDS)
        cell = (audit.RIVALS.index(row['rival']), *key)
        data[cell] += [events[f] for f in FIELDS]
        starts[cell] += 1
    assert (starts == 12).all()
    counts = data.sum(0)
    angles = {}
    for pilot, pairs in first.items():
        assert len(pairs) == 2976
        angles[pilot] = initial_angles([(pair[0], pair[1]) for pair in pairs.values()])
    tables, differences, windows = {}, {}, {}
    for j, label in enumerate(('random', 'counter')):
        ref = primary['groups'][label+'/all']
        tab = tables[label] = {}
        windows[label] = {p: np.percentile(silent[j, p], [0, 50, 100]).tolist()
                          if silent[j, p] else None for p in audit.PILOTS}
        for name, values in zip(audit.PILOTS, counts[j].sum(1), strict=True):
            record = tab[name] = dict(zip(FIELDS, values.tolist(), strict=True))
            original = ref['pilots'][name]
            for field in ('unknown', 'none', 'multiple'):
                assert record[field] == original[field]
            for ability in ABILITIES:
                for part in (CASES, (*STATES, 'unpressed'), ('before241','from241')):
                    assert sum(record[ability+'_'+key] for key in part) == original[ability]
        differences[label] = counts[j, audit.PILOTS.index('mixed')] - counts[j, audit.PILOTS.index('blend')]
    d = differences['counter'] - differences['random']
    estimates = {key: audit.estimate(x, 2976, 100) for key,x in zip(FIELDS, d.T, strict=True)}
    for ability in ABILITIES:
        combined = d[:, [FIELDS.index(ability+'_'+k) for k in CASES]].sum(1)
        np.testing.assert_allclose(audit.estimate(combined, 2976, 100),
                                   verified['interactions_pp']['mixed-blend'][ability], atol=1e-12, rtol=0)
    assert audit.c.sha(audit.ROOT/'complete.json') == seal
    assert audit.c.sha(audit.ROOT/'report.json') == verified['report']
    within = {pilot: {field: audit.estimate(x, 2976, 100)
                      for field, x in zip(FIELDS, (counts[1, i]-counts[0, i]).T, strict=True)}
              for i, pilot in enumerate(audit.PILOTS)}
    return dict(pin=pin, seal=seal, source=audit.c.sha(Path(__file__)),
                starts_per_cell=2976, counts=tables, initial_angles=angles,
                starts_per_rival_cell=1488, silent_by_rival=silent_by_rival(data),
                silent_free_roll_windows_min_median_max=windows, counter_minus_random_pp=within,
                counter_minus_random_mixed_minus_blend_pp=estimates)


if __name__ == '__main__':
    print(json.dumps(analyze(*sys.argv[1:]), indent=2, allow_nan=False))
