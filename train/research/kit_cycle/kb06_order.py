"""Prespecified, descriptive KB06 order contrasts on verified paired games."""
import json
import sys

import numpy as np

import check_kb06 as audit


def summarize(stream):
    # Start counts and contrasts by map, then rival, then Drill before Bow.
    totals = np.zeros((124,2,2,5),np.int64)
    seen = set()
    for game in stream:
        kit = game['kit']
        m,rival,side,order = (game[k] for k in ('map','rival','side','order'))
        key = m,rival,side,order
        assert key not in seen and tuple(kit)==audit.c.ORDERS['bow'][order]
        seen.add(key)
        base,add = game['base'],game['add']
        fired = base['tape'][:75,12:15]
        when = np.flatnonzero(fired.any(1))
        drill = 0
        if len(when):
            row = base['tape'][when[0]]
            drill = int(row[12+kit.index(26)]==1 and row[12:15].sum()==1 and tuple(row[6:9])==tuple(kit))
        t = game['root']
        edit = int(t>=0)
        assert edit<=drill
        cast = int(edit and add['tape'][t,12+kit.index(4)]>0)
        signed = {'a':1,'b':-1,'draw':0}
        change = signed[add['outcome']]-signed[base['outcome']]
        assert edit or not change
        totals[m,audit.old.RIVALS.index(rival),int(kit.index(26)<kit.index(4))] += [1,drill,edit,cast,change]
    assert len(seen)==2976 and (totals[:,:,:,0]==6).all()
    output = {}
    for name,x in [('all',totals.sum(1)),('dc',totals[:,0]),('r2',totals[:,1])]:
        def counts(a):
            return dict(zip(('starts','drill_first','edits','add_bow_at_edit','net_half_points'),
                            a.sum(0).tolist(),strict=True))
        cell = output[name] = dict(bow_earlier=counts(x[:,0]),drill_earlier=counts(x[:,1]))
        d = (x[:,1,1:]-x[:,0,1:])*[100,100,100,50]/x[0,0,0]
        cell['drill_earlier_minus_bow_earlier_pp'] = {
            k:[float(v.mean()),float(1.96*v.std(ddof=1)/124**.5)]
            for k,v in zip(('drill_first','edits','add_bow_at_edit','change'),d.T,strict=True)}
    return output


def report(pin,seal):
    official = audit.verify(pin,seal)
    closure = audit.ROOT/'complete.json'
    result = summarize(audit.records(audit.c.load(closure)['batches']))
    assert audit.c.sha(closure)==seal
    assert sum(result['all'][k]['edits'] for k in ('drill_earlier','bow_earlier'))==official['all']['edits']
    return dict(pin=pin,seal=seal,groups=result)


if __name__=='__main__':
    print(json.dumps(report(*sys.argv[1:]),indent=2,allow_nan=False))
