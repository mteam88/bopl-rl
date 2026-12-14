"""Independent CPU reconstruction for sealed KB04 opening tapes. No simulator imports."""
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np

import check_kq02 as c

ROOT = c.ROOT/'kb04'
PILOTS = ('ordinary','joint','student')
RIVALS = ('dc','r2')
BASE = 628000000
KS04 = 'e763bac2618933932c7c30cfbf70471d324e8a305040ab47381ca2afe6b93e50'
KC08 = 'f315515dd4ac22898039460f55f4a0c2eb33333c199df3b22b563b1ad9811407'
LIBRARY = '47fd82f9d85d957c3699c34a2c3880835df4e7f587395193e77c6af819d11d0b'
OUTCOMES = ('b','a','draw','ongoing')
ABILITIES = {4:'bow',37:'mjolnir',26:'drill'}


def maps(base):
    return np.random.default_rng(base^0x5a5a5a5a).permutation(124).tolist()


def fixtures():
    """Rebuild the actual 36-byte native tasks for all 8,928 openings."""
    partition = np.random.default_rng(BASE+100000).permutation(124).reshape(4,31)
    banned = c.exclusions()
    for k,rival in enumerate(RIVALS):
        seed = BASE+k*1000
        rng = np.random.default_rng(seed)
        levels = maps(seed)
        right = []
        for level in levels:
            if level in partition[k]:
                right.append([4,2,30])
                continue
            while True:
                row = rng.choice(c.POOL,3).tolist()
                if tuple(sorted(row)) not in banned:
                    right.append(row)
                    break
        for order,kit in enumerate(c.ORDERS['bow']):
            digest = sha256()
            writer = 48 if rival=='r2' else 112
            for j,(level,enemy) in enumerate(zip(levels,right,strict=True)):
                for seat,loadout,a,b in [(0,list(kit)+enemy,112,writer),(1,enemy+list(kit),writer,112)]:
                    digest.update(struct.pack('<III7B9xii',seed+j,level,10800,seat,*loadout,a,b))
            opts = dict(pairs=124,seed_base=seed,n_slots=248,n_threads=1,max_ticks=10800,
                        maps=list(range(124)),swap_kits=False,a_kits=[list(kit)]*124,b_kits=right,
                        use_bf16=False,delay_a=0,delay_b=0,temp_a=[1.]*3,temp_b=[1.]*3)
            for actor in PILOTS:
                yield [f'{rival}_{order}_{actor}',actor,rival,order,opts,digest.hexdigest()]


def validate_plan(plan,pin):
    assert __debug__ and plan['study']=='KB04' and sha256(c.canonical(plan)).hexdigest()==pin
    assert plan['ks04']==KS04 and plan['kc08']==KC08 and plan['numpy']==np.__version__
    assert c.canonical(plan['tasks'])==c.canonical(list(fixtures()))
    for label in ('inputs','files'):
        assert plan[label] and all(c.sha(c.HERE.parents[2]/p)==h for p,h in plan[label].items())
    library,digest = plan['library']
    assert Path(library)==c.ROOT/'kb04-build/opening.so' and c.sha(Path(library))==digest==LIBRARY
    paths,models = c.actor_ids(KS04)
    kc08 = c.ROOT/'kc08'
    assert c.sha(kc08/'complete.json')==KC08
    student = kc08/'round18.bin'
    paths['student'] = str(student)
    models['student'] = c.load(kc08/'complete.json')['rounds'][-1]['weights']
    assert models['student']==[c.sha(student),c.sha(student.with_suffix('.bin.json'))]
    assert c.load(student.with_suffix('.bin.json'))['weights_sha256']==models['student'][0]
    for name,source in [('paths',paths),('models',models)]:
        assert plan[name]=={key:source[key] for key in PILOTS+RIVALS}


def parity(plan,record):
    for i,(key,row) in enumerate(zip(PILOTS+RIVALS,record['parity'],strict=True)):
        n = row['steps_per_seat']
        assert type(n) is int and 2<=n<=64
        expected = dict(a=plan['models'][key],b=plan['models']['ordinary'],device='cpu',
                        seed=BASE+500000+i*1000,steps_per_seat=n,rows=496*n,
                        max_abs=0.,gate='strided-fp32-exact-v1')
        assert c.canonical(row)==c.canonical(expected)


# On an unlocked input a Bow restriction excludes every code containing
# the specified bit. Which slot is Bow can vary with the controller.
ALLOWED = {sum(1<<x for x in range(16) if not x&release):release for release in range(0,16,2)}


def validate_actions(tape,active,start):
    aim,buttons,hold = (tape[:,:,start+i] for i in range(3))
    mask = tape[:,:,22+start//3]
    for data,limit in [(aim,255),(buttons,15),(hold,4),(mask,65535)]:
        assert ((data[active]>=0)&(data[active]<=limit)).all()
    assert ((mask[active] >> buttons[active]) & 1).all()
    # Check the declared hold lengths against later masked choices.
    left = np.zeros(248,dtype=int)
    previous = np.zeros(248,dtype=int)
    for t,live in enumerate(active):
        locked = live & (left>0)
        assert (mask[t,locked]==(1<<previous[locked])).all() and (hold[t,locked]==0).all()
        free = live & ~locked
        if free.any():
            release = np.array([ALLOWED.get(x,-1) for x in mask[t,free]])
            assert not (release & ~previous[free]).any()
            if start==0:  # Only the pilot's live controller IDs were recorded.
                bows = (tape[t,free,6:9]==4) @ [2,4,8]
                assert (release==(bows & previous[free])).all()
        left[locked] -= 1
        left[free] = (1<<hold[t,free])-1
        previous = buttons[t]


def validate_tape(tape,ticks,result):
    assert all(x.dtype==np.int32 for x in (tape,ticks,result))
    assert tape.shape==(150,248,24) and ticks.shape==result.shape==(248,)
    assert ((ticks>=1)&(ticks<=600)).all() and ((result>=0)&(result<=3)).all()
    assert (ticks[result==3]==600).all()
    active = np.arange(150)[:,None]*4<ticks
    assert (tape[~active]==-1).all()
    for start in (0,3):
        validate_actions(tape,active,start)
    ids = tape[:,:,6:9][active]
    assert ((ids==-1)|((ids>=1)&(ids<39))).all()
    assert np.isin(tape[:,:,9:12][active],[0,1]).all()
    assert (tape[:,:,12:22][active]>=0).all()


def records(sealed):
    assert {p.stem for p in ROOT.glob('*.npz')}==set(sealed)=={fx[0] for fx in fixtures()}
    for name,pilot,rival,order,kw,_ in fixtures():
        path = ROOT/(name+'.npz')
        assert c.sha(path)==sealed[name]
        with np.load(path,allow_pickle=False) as raw:
            assert sorted(raw.files)==['result','tape','ticks']
            tape,ticks,result = raw['tape'],raw['ticks'],raw['result']
        validate_tape(tape,ticks,result)
        for j,m in enumerate(maps(kw['seed_base'])):
            for side in (0,1):
                i = 2*j+side
                yield dict(pilot=pilot,rival=rival,order=order,side=side,map=m,seed=kw['seed_base']+j,
                           kit=kw['a_kits'][j],enemy=kw['b_kits'][j],ticks=int(ticks[i]),
                           outcome=OUTCOMES[result[i]],tape=tape[:(ticks[i]+3)//4,i])


def events(game):
    """Represent activated, pressed and timer-ready sets as three-bit words."""
    row = game['tape']
    values = {dict(a='wins',b='losses',draw='draws',ongoing='ongoing')[game['outcome']]:1}
    fired,hit = row[:,15:17].sum(axis=0,dtype=np.int64).tolist()
    values.update(arrows_fired=fired,arrow_hits=hit,fired=int(fired>0),hit=int(hit>0))
    times,slots = np.nonzero(row[:,12:15])
    tick,name = 601,'none'
    if times.size:
        first = times.min()
        tick = min(game['ticks'],4*int(first+1))
        x = row[first]
        active = sum(1<<int(s) for s in slots[times==first])
        held = int(x[1])>>1
        multi = held.bit_count()>=2
        known = np.array_equal(x[6:9],game['kit'])
        ready = int(x[9:12]@[1,2,4]) if known else 0
        capable = ready & held
        contested = capable.bit_count()>=2
        lowest = bool(active & (capable & -capable))
        if active.bit_count()>1:
            name = 'simultaneous'
        else:
            slot = active.bit_length()-1
            name = ABILITIES[game['kit'][slot]] if known else 'unknown'
            values[f'first_slot{slot}'] = 1
        values.update(first_multi=int(multi),first_known=int(known),first_ready=int(bool(ready&active)),
                      first_pressed=int(bool(held&active)),first_multi_known=int(multi and known),
                      first_multi_ready=int(multi and bool(capable)),first_multi_lowest=int(multi and lowest),
                      first_contested=int(contested),first_contested_lowest=int(contested and lowest))
    for horizon in (120,300,600):
        field = name if tick<=horizon else 'none'
        values[f'first_{horizon}_{field}'] = 1
    return values


FIELDS = ('wins','losses','draws','ongoing','fired','hit','first_slot0','first_slot1','first_slot2',
          'first_multi','first_known','first_ready','first_pressed','first_multi_known','first_multi_ready',
          'first_multi_lowest','first_contested','first_contested_lowest',
          *(f'first_{t}_{name}' for t in (120,300,600)
            for name in ('none','unknown','simultaneous',*ABILITIES.values())))


def reconstruct(stream):
    # Aggregate occurrences independently by map first. Preserve exact integer
    # arithmetic through the variance numerator, including paired ties.
    labels = defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:np.zeros(124,dtype=np.int64))))
    seen = set()
    for game in stream:
        pilot,rival,order,side,m = (game[k] for k in ('pilot','rival','order','side','map'))
        key = pilot,rival,order,side,m
        assert key not in seen
        seen.add(key)
        cell = events(game)
        cell['games'] = 1
        for label in ('all',rival,f'order{order}',f'{rival}/order{order}',f'seat{side}'):
            counts = labels[label][pilot]
            for field,n in cell.items():
                counts[field][m] += n
    assert len(seen)==8928 and len(labels)==23
    groups = {}
    for label,counts in labels.items():
        n = int(counts['ordinary']['games'].sum())
        pilots = {}
        for pilot in PILOTS:
            rows = counts[pilot]
            assert (rows['games']*124==n).all()
            totals = {field:int(rows[field].sum()) for field in (*FIELDS,'games','arrows_fired','arrow_hits')}
            rows['early_pp'] = rows['wins']-rows['losses']
            totals['early_pp'] = 50*int(rows['early_pp'].sum())/n
            pilots[pilot] = totals
        deltas = {}
        for lhs,rhs in [('joint','ordinary'),('student','ordinary'),('student','joint')]:
            cell = deltas[lhs+'-'+rhs] = {}
            for field in (*FIELDS,'early_pp'):
                d = counts[lhs][field]-counts[rhs][field]
                total = int(d.sum())
                scale = (50 if field=='early_pp' else 100)/n
                cell[field] = [scale*total,1.96*scale*((124*int(d@d)-total**2)/123)**.5]
        groups[label] = dict(games_per_pilot=n,pilots=pilots,deltas_pp=deltas)
    return dict(games=len(seen),groups=groups)


def compare(got,want):
    if isinstance(want,dict):
        assert isinstance(got,dict) and got.keys()==want.keys()
        for name,value in want.items():
            compare(got[name],value)
    elif isinstance(want,list):
        assert type(got) is list
        for x,y in zip(got,want,strict=True):
            compare(x,y)
    elif isinstance(want,float):
        assert type(got) in (int,float) and abs(got-want)<1e-10
    else:
        assert type(got) is type(want) and got==want


def verify(pin,seal):
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    close = ROOT/'complete.json'
    assert c.sha(close)==seal
    rec,plan = c.load(close),c.load(ROOT/'plan.json')
    assert rec['pin']==pin and rec['report']==c.sha(ROOT/'report.json')
    validate_plan(plan,pin)
    parity(plan,rec)
    expected = reconstruct(records(rec['batches']))
    compare(c.load(ROOT/'report.json'),expected)
    assert c.sha(close)==seal and c.sha(ROOT/'report.json')==rec['report']
    assert c.canonical(c.load(ROOT/'plan.json'))==c.canonical(plan)
    early = {key:cell['early_pp'] for key,cell in expected['groups']['all']['deltas_pp'].items()}
    return dict(pin=pin,seal=seal,report=rec['report'],games=expected['games'],early_pp=early)


if __name__=='__main__':
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU only with assertions enabled')
    print(json.dumps(verify(*sys.argv[1:]),allow_nan=False,indent=2))
