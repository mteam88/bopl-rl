"""KB04 opening diagnostic on validated four-tick histories, one row per game.

Every incidence and the early score contribution retain all starts. The
first window can contain several activations whose ordering is unknown.
The timer flags precede the sampled decision and can change during it.
"""
from itertools import permutations

import numpy as np

PILOTS = ('ordinary', 'joint', 'student')
RIVALS = ('dc', 'r2')
CONTRASTS = (('joint', 'ordinary'), ('student', 'ordinary'), ('student', 'joint'))
ABILITIES = {4:'bow', 37:'mjolnir', 26:'drill'}
ORDERS = tuple(permutations(ABILITIES))
MAPS = 124
OUTCOMES = dict(a='wins', b='losses', draw='draws', ongoing='ongoing')
TIMES = (120, 300, 600)
KINDS = (*ABILITIES.values(), 'none', 'simultaneous', 'unknown')
FIRST = tuple(f'first_{t}_{kind}' for t in TIMES for kind in KINDS)
FLAGS = ('first_slot0', 'first_slot1', 'first_slot2', 'first_multi', 'first_known',
         'first_ready', 'first_pressed', 'first_multi_known', 'first_multi_ready',
         'first_multi_lowest', 'first_contested', 'first_contested_lowest')
INCIDENCES = (*OUTCOMES.values(), *FIRST, *FLAGS, 'fired', 'hit')
FIELDS = (*INCIDENCES, 'arrows_fired', 'arrow_hits')


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def events(x):
    """Count events per game. Applied presses never stand in for activation."""
    ticks, result, tape = x['ticks'], x['outcome'], x['tape']
    need(type(ticks) is int and 1<=ticks<=600 and result in OUTCOMES and
         (result!='ongoing' or ticks==600), 'endpoint')
    need(isinstance(tape,np.ndarray) and tape.ndim==2 and tape.dtype.kind in 'iu'
         and tape.shape[0]==(ticks+3)//4 and tape.shape[1]>=17, 'tape')
    need(((tape[:,1]>=0) & (tape[:,1]<16)).all() and
         ((tape[:,9:12]==0) | (tape[:,9:12]==1)).all() and
         (tape[:,12:17]>=0).all(), 'telemetry')
    counts = dict.fromkeys(FIELDS,0)
    counts[OUTCOMES[result]] = 1
    counts['arrows_fired'],counts['arrow_hits'] = tape[:,15:17].sum(axis=0,dtype=np.int64).tolist()
    counts['fired'] = int(counts['arrows_fired']>0)
    counts['hit'] = int(counts['arrow_hits']>0)
    indices = np.flatnonzero(tape[:,12:15].any(axis=1))
    kind = 'none'
    if len(indices):
        index = int(indices[0])
        row = tape[index]
        slots = np.flatnonzero(row[12:15])
        known = tuple(row[6:9])==tuple(x['kit'])
        if len(slots)>1:
            kind = 'simultaneous'
        else:
            slot = int(slots[0])
            counts[f'first_slot{slot}'] = 1
            kind = ABILITIES[x['kit'][slot]] if known else 'unknown'
        pressed = {s for s in range(3) if int(row[1]) & (2<<s)}
        multi = len(pressed)>=2
        ready = {s for s in range(3) if known and row[9+s]}
        candidates = pressed & ready
        lowest = bool(candidates) and min(candidates) in slots
        counts.update(first_multi=int(multi), first_known=int(known),
                      first_ready=int(bool(ready.intersection(slots))),
                      first_pressed=int(bool(pressed.intersection(slots))),
                      first_multi_known=int(multi and known),
                      first_multi_ready=int(multi and bool(candidates)),
                      first_multi_lowest=int(multi and lowest),
                      first_contested=int(len(candidates)>=2),
                      first_contested_lowest=int(len(candidates)>=2 and lowest))
    for t in TIMES:
        label = kind if len(indices) and index<t//4 else 'none'
        counts[f'first_{t}_{label}'] = 1
    return counts


def summarize(cube):
    # Pilot, map, rival, order, side, field. Slices keep singleton dimensions.
    per_map = int(np.prod(cube.shape[2:5]))
    games = per_map*MAPS
    totals = cube.sum(axis=(2,3,4))
    pilots = {}
    for name,row in zip(PILOTS,totals.sum(axis=1),strict=True):
        cell = dict(zip(FIELDS,row.tolist(),strict=True))
        need(sum(cell[k] for k in OUTCOMES.values())==games, 'outcome partition')
        for t in TIMES:
            need(sum(cell[f'first_{t}_{k}'] for k in KINDS)==games, 'first partition')
        cell.update(games=games,early_pp=50*(cell['wins']-cell['losses'])/games)
        pilots[name] = cell

    # Twice the early contribution in half-point units. The same integer
    # scale preserves exact paired ties for all per-start event frequencies.
    units = np.concatenate([2*totals[:,:,:len(INCIDENCES)],totals[:,:,0:1]-totals[:,:,1:2]],axis=2)
    deltas = {}
    for left,right in CONTRASTS:
        d = units[PILOTS.index(left)]-units[PILOTS.index(right)]
        means = 50*d.sum(0)/games
        half = 98*d.std(axis=0,ddof=1)/(MAPS**.5*per_map)
        deltas[left+'-'+right] = dict(zip((*INCIDENCES,'early_pp'),
                                          np.column_stack([means,half]).tolist(),strict=True))
    return dict(games_per_pilot=games,pilots=pilots,deltas_pp=deltas)


def score(records):
    """Require complete world crossings even when the caller shuffles records."""
    shape = (len(PILOTS),MAPS,len(RIVALS),len(ORDERS),2)
    cube = np.empty((*shape,len(FIELDS)),np.int64)
    seen = np.zeros(shape,bool)
    worlds = {}
    for x in records:
        pilot,rival,m,o,s = (x[k] for k in ('pilot','rival','map','order','side'))
        need(pilot in PILOTS and rival in RIVALS and type(m) is int and 0<=m<MAPS
             and type(o) is int and 0<=o<6 and type(s) is int and s in (0,1), 'cell')
        need(tuple(x['kit'])==ORDERS[o] and len(x['enemy'])==3, 'kit')
        pair = x['seed'],tuple(x['enemy'])
        need(worlds.setdefault((rival,m),pair)==pair, 'unmatched world')
        key = PILOTS.index(pilot),m,RIVALS.index(rival),o,s
        need(not seen[key], 'duplicate game')
        seen[key] = True
        counts = events(x)
        cube[key] = [counts[k] for k in FIELDS]
    need(seen.all(), 'incomplete crossing')
    groups = dict(all=summarize(cube))
    for i,name in enumerate(RIVALS):
        by_rival = cube[:,:,i:i+1]
        groups[name] = summarize(by_rival)
        for j in range(6):
            groups[f'{name}/order{j}'] = summarize(by_rival[:,:,:,j:j+1])
    for j in range(6):
        groups[f'order{j}'] = summarize(cube[:,:,:,j:j+1])
    for s in range(2):
        groups[f'seat{s}'] = summarize(cube[:,:,:,:,s:s+1])
    return dict(games=seen.size,groups=groups)
