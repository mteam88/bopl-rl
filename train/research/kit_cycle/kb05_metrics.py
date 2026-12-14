"""Paired opening contrasts for validated KB05 intervention tapes.

All 124 maps receive equal weight in every group. Only the root event
counts and the paired change counts partition the triggered starts.
"""
import numpy as np

from kb04_metrics import ABILITIES, KINDS, MAPS, ORDERS, OUTCOMES, RIVALS, events, need

ARMS = ('base','bow','drill')
CONTRASTS = (('drill','bow'),('drill','base'),('bow','base'))
ROOT = tuple('root_'+k for k in KINDS)
FIRST = tuple(f'first_{t}_{k}' for t in (300,600) for k in KINDS)
INCIDENCES = (*OUTCOMES.values(),*ROOT,*FIRST,'any_drill_300','fired','hit')
FIELDS = (*INCIDENCES,'arrows_fired','arrow_hits')


def measure(game,root):
    counts = events(game)
    tape,kit = game['tape'],game['kit']
    prefix = tape[:75]
    known = (prefix[:,6:9]==kit).all(axis=1)
    counts['any_drill_300'] = int((prefix[known,12+kit.index(26)]>0).any())
    counts.update(dict.fromkeys(ROOT,0))
    if root>=0:
        need(root<len(tape) and not tape[:root,12:15].any(),'activation before root or unavailable root')
        row = tape[root]
        slots = np.flatnonzero(row[12:15])
        if len(slots)==1:
            kind = ABILITIES[kit[slots[0]]] if known[root] else 'unknown'
        else:
            kind = 'simultaneous' if len(slots) else 'none'
        counts['root_'+kind] = 1
    return [counts[k] for k in FIELDS]


def summarize(cube,trigger):
    # Map, rival, order, seat, arm, field. Keep all starts even in sparse groups.
    starts,triggered = trigger.size,int(trigger.sum())
    totals = cube.sum(axis=(1,2,3))
    arms = {}
    for key,row in zip(ARMS,totals.sum(axis=0),strict=True):
        cell = arms[key] = dict(zip(FIELDS,row.tolist(),strict=True))
        need(sum(cell[k] for k in OUTCOMES.values())==starts,'outcomes')
        need(sum(cell[k] for k in ROOT)==triggered,'root events')
        for t in (300,600):
            need(sum(cell[f'first_{t}_{k}'] for k in KINDS)==starts,'first events')
        cell['early_pp'] = 50*(cell['wins']-cell['losses'])/starts

    signed = cube[...,FIELDS.index('wins')]-cube[...,FIELDS.index('losses')]
    # Scale signed outcomes by 50 and incidences by 100 before reporting.
    units = np.concatenate([2*totals[:,:,:len(INCIDENCES)],signed.sum((1,2,3))[...,None]],axis=2)
    changes,deltas = {},{}
    for lhs,rhs in CONTRASTS:
        i,j = ARMS.index(lhs),ARMS.index(rhs)
        key = lhs+'-'+rhs
        delta = units[:,i]-units[:,j]
        mean = 50*delta.sum(axis=0)/starts
        width = 98*delta.std(axis=0,ddof=1)*MAPS**.5/starts
        deltas[key] = dict(zip((*INCIDENCES,'early_pp'),np.column_stack([mean,width]).tolist(),strict=True))
        diff = (signed[...,i]-signed[...,j])[trigger]
        changes[key] = dict(improves=int((diff>0).sum()),regresses=int((diff<0).sum()),
                            ties=int((diff==0).sum()))
    return dict(starts=starts,triggered=triggered,non_triggered=starts-triggered,
                arms=arms,deltas_pp=deltas,changes=changes)


def score(records):
    shape = (MAPS,len(RIVALS),len(ORDERS),2)
    seen = np.zeros(shape,bool)
    trigger = np.zeros(shape,bool)
    cube = np.empty((*shape,len(ARMS),len(FIELDS)),np.int64)
    for x in records:
        rival,m,o,s,t = (x[k] for k in ('rival','map','order','side','root'))
        need(rival in RIVALS and type(m) is int and 0<=m<MAPS and type(o) is int and 0<=o<6
             and type(s) is int and s in (0,1),'cell')
        need(type(t) is int and -1<=t<75,'root')
        need(tuple(x['kit'])==ORDERS[o],'kit')
        index = m,RIVALS.index(rival),o,s
        need(not seen[index],'duplicate')
        seen[index] = True
        trigger[index] = t>=0
        base = x['base']
        for i,key in enumerate(ARMS):
            game = x[key]
            need(tuple(game['kit'])==ORDERS[o],'arm kit')
            cube[index+(i,)] = measure(game,t)
            if t<0:
                need(game['ticks']==base['ticks'] and game['outcome']==base['outcome'] and
                     np.array_equal(game['tape'],base['tape']),'non-trigger drift')
            else:
                need(np.array_equal(game['tape'][:t],base['tape'][:t]),'prefix drift')
    need(seen.all(),'incomplete')
    groups = dict(all=summarize(cube,trigger))
    def select(label,axis,ids):
        groups[label] = summarize(cube.take(ids,axis=axis),trigger.take(ids,axis=axis))
    for i,rival in enumerate(RIVALS):
        select(rival,1,[i])
    for i in range(6):
        select(f'order{i}',2,[i])
    for i in range(2):
        select(f'seat{i}',3,[i])
    for a,b in ((4,26),(26,4)):
        select(ABILITIES[a]+'_earlier',2,[i for i,kit in enumerate(ORDERS) if kit.index(a)<kit.index(b)])
    return dict(starts=seen.size,triggered=int(trigger.sum()),non_triggered=int((~trigger).sum()),groups=groups)
