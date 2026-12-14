"""Post-verification secondary analysis on closed KB09 and KB10 archives only."""
from collections import Counter
from itertools import permutations
import json
import os
import sys

import numpy as np

import check_kb09 as discovery
import check_kb10 as validation
from check_kb09 import c
from kb09_priority import route

ORDERS = tuple(permutations((9, 20, 2)))
FOCUS = ORDERS.index((20, 2, 9))
RIVALS = ('dc', 'r2')
P10 = '619ff86cc7065e12834e388fe1403d6aab88e5a865004f32704cf96d56139584'


def events(row, full):
    t, kit = row['root'], tuple(row['kit'])
    a = row['base']
    b = row['early' if full else route(row)[0]]
    va, vb = (discovery.SIGN[g['outcome']] for g in (a, b))
    result = Counter(early_score=vb*int(b['ticks'] <= 600)-va*int(a['ticks'] <= 600))
    if full:
        assert a['outcome'] != 'ongoing' and b['outcome'] != 'ongoing'
        result['terminal_score'] = vb-va
    if t == -1:
        assert a['outcome'] == b['outcome'] and a['ticks'] == b['ticks']
        return result
    assert 0 <= t < 75
    x, y = a['tape'], b['tape']
    m, d = kit.index(20), kit.index(2)
    result['edits'] = 1
    result['code7'] = int(x[t, 1] == 7)
    for name, tape in [('base', x), ('edit', y)]:
        if len(tape) <= t+1:
            result[name+'_ended'] = 1
        elif tuple(tape[t+1, 6:9]) != kit:
            result[name+'_unknown'] = 1
        else:
            result[name+'_unfiltered'] = int(tape[t+1, 12+d] > 0)
    if min(len(x), len(y)) <= t+1:
        return result
    result['continued'] = 1
    if not all(z[t, 12:15].sum() == z[t, 12+m] == 1 for z in (x, y)):
        return result
    result['meteor'] = 1
    left, right = x[t+1], y[t+1]
    if any(tuple(z[6:9]) != kit for z in (left, right)):
        result['unknown'] = 1
        return result
    result['eligible'] = 1
    for name, z in [('base', left), ('edit', right)]:
        code = int(z[1])
        req, act = int(bool(code & (2 << d))), int(z[12+d] > 0)
        held = int(bool(code & (2 << m)))
        result[name+'_held'] = held
        result[name+'_request'] = req
        result[name+'_activation'] = act
    if result['base_activation'] != result['edit_activation']:
        winner = 'edit' if result['edit_activation'] else 'base'
        loser = 'base' if winner == 'edit' else 'edit'
        result[winner+'_only'] = 1
        result[winner+'_both_pressed'] = result['base_request']*result['edit_request']
        result[winner+'_release_only'] = (1-result[winner+'_held'])*result[loser+'_held']
        result[winner+'_aim_change'] = int(left[0] != right[0])
        result[f'{winner}_codes_{left[1]}_{right[1]}'] = 1
    return result


def estimate(values):
    assert values.shape == (124,)
    return [float(values.mean()), float(1.96*values.std(ddof=1)/124**.5)]


def group(rows, full):
    n = len(rows)
    levels = np.array([idx[0] for idx, _ in rows])
    assert np.array_equal(np.bincount(levels), np.full(124, n/124))
    def column(key):
        return np.array([v[key] for _, v in rows], dtype=np.int64)
    def maps(x, scale=100):
        return np.bincount(levels, weights=x)*scale/(n//124)
    def diff(key):
        return column('edit_'+key)-column('base_'+key)
    def counts(mask):
        return int(mask.sum())
    eligible = column('eligible')
    report = dict(starts=n, **{key:counts(column(key)) for key in
                  ('edits','continued','meteor','unknown','eligible')})
    for arm in ('base', 'edit'):
        a = report[arm] = {}
        for held in (0, 1):
            use = eligible*(column(arm+'_held') == held)
            a['held' if held else 'released'] = dict(
                pairs=counts(use), requests=counts(use*column(arm+'_request')),
                activations=counts(use*column(arm+'_activation')))
        for key in ('request','activation','ended','unknown','unfiltered'):
            a[key] = counts(column(arm+'_'+key))
        a['only'] = {key:counts(column(arm+'_'+key)) for key in
                     ('only','both_pressed','release_only','aim_change')}
        transitions = Counter()
        prefix = arm+'_codes_'
        for _, v in rows:
            transitions.update({k[len(prefix):]:w for k,w in v.items() if k.startswith(prefix)})
        assert sum(transitions.values()) == a['only']['only']
        a['only']['base_to_edit'] = dict(sorted(transitions.items()))
    for key in ('request','activation','unfiltered'):
        delta = diff(key)
        report[key+'_pp'] = estimate(maps(delta))
        report[key+'_only'] = dict(base=counts(delta < 0), edit=counts(delta > 0))
    scores = ['early_score'] + (['terminal_score'] if full else [])
    for key in scores:
        delta = column(key)
        selected = delta*eligible
        report[key] = dict(all_pp=estimate(maps(delta, 50)), contribution_pp=estimate(maps(selected, 50)),
                           conditional_pp=50*counts(selected)/counts(eligible) if counts(eligible) else None)
    if all(idx[2] == FOCUS for idx, _ in rows):
        split = report['pre_step'] = {}
        for key, mask in [('code7', column('code7')), ('other', column('edits')-column('code7'))]:
            part = split[key] = dict(edits=counts(mask), eligible=counts(mask*eligible),
                                     activation_pp=estimate(maps(mask*diff('activation'))),
                                     unfiltered_pp=estimate(maps(mask*diff('unfiltered'))))
            for arm in ('base','edit'):
                part[arm] = {k:counts(mask*column(arm+'_'+k)) for k in
                             ('ended','unknown','unfiltered','request','activation','only')}
            for score in scores:
                part[score+'_pp'] = estimate(maps(mask*column(score), 50))
    return report, maps(diff('activation'))


def summarize(stream, full):
    rows = {}
    for r in stream:
        idx = r['map'], r['rival'], r['order'], r['side']
        m, rival, order, side = idx
        assert 0 <= m < 124 and rival in RIVALS and 0 <= order < 6 and side in (0, 1)
        assert idx not in rows and tuple(r['kit']) == ORDERS[order]
        rows[idx] = events(r, full)
    assert len(rows) == 2976
    groups = {'all':group(list(rows.items()), full)[0]}
    activation = []
    for order, kit in enumerate(ORDERS):
        selected = [(k,v) for k,v in rows.items() if k[2] == order]
        label = '/'.join(map(str, kit))
        groups[label], by_map = group(selected, full)
        activation.append(by_map)
        if order == FOCUS:
            for rival in RIVALS:
                groups[label+'/'+rival] = group([(k,v) for k,v in selected if k[1] == rival], full)[0]
    focus = activation.pop(FOCUS)
    return dict(groups=groups, activation_vs_other_orders_pp=estimate(focus-np.mean(activation, axis=0)))


def report(study, seal):
    if not __debug__ or os.getenv('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU and assertions required')
    assert study in ('kb09','kb10')
    full = study == 'kb10'
    audit, pin = (validation, P10) if full else (discovery, validation.PARENT)
    if not full:
        assert seal == validation.KB09
    receipt = audit.verify(pin, seal)
    close = audit.ROOT/'complete.json'
    hashes = c.load(close)['batches']
    stream = (validation.records(hashes) if full else
              discovery.records(c.load(discovery.prior.ROOT/'complete.json')['batches'], hashes))
    result = summarize(stream, full)
    assert c.sha(close) == seal and c.sha(audit.ROOT/'report.json') == receipt['report']
    if full:
        official = c.load(audit.ROOT/'report.json')['groups']
        for label, key in [('all','all'), *(('/'.join(map(str,kit)),f'order{i}') for i,kit in enumerate(ORDERS))]:
            row, original = result['groups'][label], official[key]
            assert row['edits'] == original['edits'] and row['continued'] == original['both_continue']
            for phase, field in [('early_score','early_pp'),('terminal_score','delta_pp')]:
                np.testing.assert_allclose(row[phase]['all_pp'], original[field], rtol=0, atol=1e-10)
    return dict(study=study, pin=pin, seal=seal, report=receipt['report'], **result)


if __name__ == '__main__':
    print(json.dumps(report(*sys.argv[1:]), indent=2, allow_nan=False))
