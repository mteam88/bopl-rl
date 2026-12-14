"""Exploratory decomposition of first activations on the closed KB04 tapes."""
from collections import Counter
import json
import os

import numpy as np

import check_kb04 as audit
from kb04_follow import PIN, SEAL

CASES = ('unpressed', 'other_timer_low', 'other_absent', 'own_timer_low', 'earlier', 'later')
NAMES = ('bow','drill')


def classify(tape, kit):
    """One label per start, plus overlapping flags at the first four-tick window."""
    rows = tape[:75]
    known = (rows[:,6:9]==kit).all(axis=1)
    ready = {}
    for k in (4,26):
        indices = np.flatnonzero(known & (rows[:,9+kit.index(k)]==1))
        ready[audit.ABILITIES[k]] = str(4*int(indices[0])) if indices.size else 'unseen'
    out = Counter()
    windows = np.flatnonzero(rows[:,12:15].any(axis=1))
    if not len(windows):
        out['none'] = 1
        return out,ready
    t = int(windows[0])
    row = rows[t]
    active = np.flatnonzero(row[12:15])
    if len(active)>1 or not known[t]:
        out['simultaneous' if len(active)>1 else 'unknown'] = 1
        return out,ready
    i = int(active[0])
    name = audit.ABILITIES[kit[i]]
    out[name] = 1
    if name not in NAMES:
        return out,ready
    j = kit.index(26 if kit[i]==4 else 4)
    buttons = int(row[1])
    if not buttons & (2<<i):
        case = 'unpressed'
    elif not row[9+j]:
        case = 'other_timer_low'
    elif not buttons & (2<<j):
        case = 'other_absent'
    elif not row[9+i]:
        case = 'own_timer_low'
    else:
        case = 'earlier' if i<j else 'later'
    out[name+'_'+case] = 1
    # These overlap the partition above. A preceding press need not be a locked hold.
    if not row[9+i]:
        out[name+'_not_ready'] = 1
    if t and rows[t-1,1] & (2<<i):
        out[name+'_also_pressed_previously'] = 1
    if int(row[22]).bit_count()==1:
        out[name+'_locked'] = 1
    if case=='other_timer_low' and buttons & (2<<j):
        out[name+'_other_pressed_timer_low'] = 1
    if case=='other_absent' and not any(int(row[22]) & (1<<code)
                                        for code in range(16) if code & (2<<j)):
        out[name+'_other_restricted'] = 1
    if case in ('earlier','later') and t and rows[t-1,1] & ((2<<i)|(2<<j)):
        out[name+'_pair_previously_pressed'] = 1
    return out,ready


def analyze():
    close = audit.ROOT/'complete.json'
    assert audit.c.sha(close)==SEAL
    receipt = audit.c.load(close)
    assert receipt['pin']==PIN and receipt['report']==audit.c.sha(audit.ROOT/'report.json')
    baseline = audit.c.load(audit.ROOT/'report.json')['groups']['all']['pilots']
    labels = ['none','mjolnir','unknown','simultaneous']
    for key in NAMES:
        labels.append(key)
        labels.extend(key+'_'+s for s in (*CASES,'not_ready','also_pressed_previously',
                                          'locked','other_pressed_timer_low','other_restricted',
                                          'pair_previously_pressed'))
    hist = {p:{k:Counter() for k in NAMES} for p in audit.PILOTS}
    seen = np.zeros((3,124,2,6,2),bool)
    data = np.zeros((3,124,len(labels)),int)
    for game in audit.records(receipt['batches']):
        p,m = game['pilot'],game['map']
        idx = audit.PILOTS.index(p),m,audit.RIVALS.index(game['rival']),game['order'],game['side']
        assert not seen[idx]
        seen[idx] = True
        row,times = classify(game['tape'],game['kit'])
        assert row.keys()<=set(labels)
        data[idx[:2]] += [row[k] for k in labels]
        for k,t in times.items():
            hist[p][k][t] += 1
    assert seen.all() and audit.c.sha(close)==SEAL
    report = {}
    for p,table in zip(audit.PILOTS,data,strict=True):
        counts = report[p] = dict(zip(labels,table.sum(0).tolist(),strict=True))
        for k in ('none','unknown','simultaneous','mjolnir',*NAMES):
            assert counts[k]==baseline[p]['first_300_'+k]
        for k in NAMES:
            assert sum(counts[k+'_'+s] for s in CASES)==counts[k]
            assert hist[p][k].total()==2976
    delta = (data[2]-data[1])*(100/24)
    paired = np.stack([delta.mean(0),1.96*delta.std(0,ddof=1)/124**.5],axis=1)
    return dict(seal=SEAL,starts_per_pilot=2976,counts=report,student_minus_joint_pp=dict(
        zip(labels,paired.tolist(),strict=True)),first_ready_pre_step_tick=hist)


if __name__=='__main__':
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU with assertions required')
    print(json.dumps(analyze(),indent=2,allow_nan=False))
