"""Exploratory routing by pre-step slot order on both verified KB09 alternatives."""
from collections import Counter, defaultdict
import json
import sys

import numpy as np

import check_kb09 as audit


def route(record):
    t = record['root']
    if t < 0:
        return 'base', 'base'
    kit = record['kit']
    if kit.index(2) < kit.index(record['ability']):
        return 'dash', 'other'
    return 'other', 'dash'


def summarize(rows):
    n = len(rows)
    levels = [r['map'] for r in rows]
    assert np.array_equal(np.bincount(levels), np.full(124, n/124))
    scores = []
    trace = Counter()
    arcs = []
    repeated = np.zeros(124, dtype=np.int64)
    for r in rows:
        early, late = route(r)
        scores.append([audit.SIGN[r[k]['outcome']] for k in (early, late, 'base')])
        t = r['root']
        if t < 0:
            continue
        trace['triggered'] += 1
        trace['dash_earlier'] += int(early == 'dash')
        base, edit = r['base']['tape'], r[early]['tape']
        trace['same_activation'] += int(np.array_equal(base[t, 12:15], edit[t, 12:15]))
        trace['same_telemetry'] += int(np.array_equal(base[t, 12:], edit[t, 12:]))
        trace['same_outcome'] += int(r['base']['outcome'] == r[early]['outcome'])
        if min(len(base), len(edit)) > t+1:
            trace['both_continue'] += 1
            for label, start in [('pilot', 0), ('rival', 3)]:
                a, b = (x[t+1, start:start+3] for x in (base, edit))
                trace[label+'_next_changed'] += int(not np.array_equal(a, b))
            a, b = base[t+1, :3], edit[t+1, :3]
            assert 1 <= a[0] <= 255 and 1 <= b[0] <= 255
            distance = abs(int(a[0])-int(b[0]))
            arcs.append(min(distance, 255-distance)*360/255)
            trace['same_next_buttons'] += int(a[1] == b[1])
            trace['aim_changed_same_buttons'] += int(a[1] == b[1] and a[0] != b[0])
            dropped = base[t, 1] & ~edit[t, 1]
            assert int(dropped).bit_count() in (1, 2)
            trace['two_dropped'] += int(int(dropped).bit_count() == 2)
            before, after = int(bool(a[1] & dropped)), int(bool(b[1] & dropped))
            trace['repeat_original_only'] += before*(1-after)
            trace['repeat_edited_only'] += after*(1-before)
            trace['repeat_both'] += before*after
            repeated[r['map']] += after-before
            end = min(len(base), len(edit))
            trace['later_packet_changed'] += int(not np.array_equal(base[t+1:end, :6], edit[t+1:end, :6]))
    arc = np.array(arcs)
    trace = dict(trace, aim_median_degrees=float(np.median(arc)), aim_changed=int((arc > 0).sum()),
                      aim_change_median_degrees=float(np.median(arc[arc > 0])),
                      over_45=int((arc > 45).sum()), over_90=int((arc > 90).sum()),
                      repeat_pp_all_starts=audit.prior.estimate(repeated, n, 100))
    e, l, b = np.asarray(scores, dtype=np.int64).T
    def compare(delta):
        by_map = np.bincount(levels, weights=delta).astype(np.int64)
        better, worse = int((delta > 0).sum()), int((delta < 0).sum())
        return dict(early_pp=audit.prior.estimate(by_map, n, 50), better=better, worse=worse,
                    tied=trace['triggered']-better-worse)
    return dict(starts=n, **trace, earlier_base=compare(e-b), later_base=compare(l-b), earlier_later=compare(e-l))


def report(pin, seal):
    closure = audit.verify(pin, seal)
    groups = defaultdict(list)
    parent, child = [root/'complete.json' for root in (audit.prior.ROOT, audit.ROOT)]
    for row in audit.records(audit.c.load(parent)['batches'], audit.c.load(child)['batches']):
        for key in ('all', row['rival']):
            groups[key].append(row)
    results = {key:summarize(rows) for key, rows in groups.items()}
    assert results['all']['triggered'] == closure['triggered']
    assert audit.c.sha(parent) == audit.SEAL and audit.c.sha(child) == seal
    return dict(pin=pin, seal=seal, report=closure['report'], groups=results)


if __name__ == '__main__':
    print(json.dumps(report(*sys.argv[1:]), indent=2, allow_nan=False))
