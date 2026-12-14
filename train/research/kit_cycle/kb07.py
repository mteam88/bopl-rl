"""KB07. Aim at the observed opponent on one natural Bow release."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import kb06 as prev
from kb06 import A, ARMS, HERE, digest, h, k, kb06_metrics, need, old, torch
import check_kb06 as audit

OUT = A/'kb07'
BASE = 634000000
PIN = '4131cba7a2326514c049c87e5ecb2fe2cc85d25436ce6bca0ee827b5500f5760'
SEAL = 'c4afe984b4b55a2fc3ec46befd25997e0c149ce02e1829476ad9505afd49bcac'
SCHEDULE = '43a5405b737c7d6eb0633fcd7fe8fa639bd723cbc2d4db8328637310a2fcb43e'


def spec():
    plan = prev.spec()
    need(h.sha(prev.OUT/'complete.json')==SEAL and h.read(prev.OUT/'plan.json')==plan and
         digest(plan)==PIN,'KB06')
    receipt = h.read(prev.OUT/'complete.json')
    need(receipt['pin']==PIN and receipt['report']==h.sha(prev.OUT/'report.json'),'KB06 report')
    with patch.multiple(prev,BASE=BASE,SCHEDULE=SCHEDULE):
        tasks = prev.design()
    for name in ('KB07.md','kb07.py','check_kb07.py','test_kb07.py','test_check_kb07.py'):
        plan['files'][str((HERE/name).relative_to(h.ROOT))] = h.sha(HERE/name)
    return dict(plan,study='KB07',tasks=tasks,kb06=SEAL,kb06_pin=PIN,
                env=dict(k.r.environment(OUT),BOPL_GPU_EVAL_LIB=str(k.LIB)))


def bearing(obs):
    # Writer 112. Opponent relation columns 1 and 2 are sin and cos.
    layout = k.gpu.layout
    offset = layout.V4_OPPONENT_OFFSET + layout.V4_SELF
    y,x = obs[:,offset+1:offset+3].double().numpy().T
    norm = np.hypot(x,y)
    need(np.all((norm==0)|(np.abs(norm-1)<1e-5)),'opponent relation')
    bins = np.floor(np.arctan2(y,x)*(255/(2*np.pi))+.5).astype(np.int32)
    return np.where(norm==0,0,1+bins%255).astype(np.int32)


def roots(base,kit):
    b = kit.index(4)
    bit = 2<<b
    a = base['tape']
    result = np.full(a.shape[1],-1,int)
    for j in range(len(result)):
        first = np.flatnonzero(a[:149,j,12+b]>0)
        if not len(first):
            continue
        t = int(first[0])
        cast,row = a[t:t+2,j]
        aim = base['target'][t+1,j]
        if (cast[12:15].sum()==1 and (base['active'][t:t+2,j]>=0).all()
                and tuple(cast[6:9])==tuple(row[6:9])==tuple(kit)
                and cast[1]&bit and cast[2]==0 and not row[1]&bit and aim>0 and aim!=row[0]):
            result[j] = t+1
    return result


class Seat:
    """Read target directions without editing the observation or consuming RNG."""
    def __init__(self,actor=None,packet=None,base=None,indices=None,pilot=True):
        need((actor is None)!=(packet is None) and (base is None)==(indices is None),'seat mode')
        self.actor,self.packet,self.base,self.indices = actor,packet,base,indices
        self.pilot = pilot
        self.target = np.full((150,248),-1,np.int32)
        self.t = 0

    def init_state(self,n):
        return self.actor.init_state(n) if self.actor is not None else None

    def act(self,obs,mask,state,**kw):
        t = self.t
        self.t += 1
        if self.packet is not None:
            y,carry = torch.from_numpy(self.packet[t]),None
        else:
            y,carry = self.actor.act(obs,mask,state,**kw)
        if self.pilot and t<150:
            self.target[t] = bearing(obs)
            if self.indices is not None:
                lanes = np.flatnonzero(self.indices==t)
                if len(lanes):
                    aim = self.target[t,lanes]
                    need(np.array_equal(y[lanes].numpy(),self.base['tape'][t,lanes,:3]) and
                         np.array_equal(aim,self.base['target'][t,lanes]) and (aim>0).all()
                         and (mask[lanes,aim]!=0).all(),'release')
                    y = y.clone()
                    y[lanes,0] = torch.from_numpy(aim).to(y.dtype)
        return y,carry


def collect(lib,kw,rival,actors=None,base=None,replay=None,steps=2700):
    if replay is None:
        idx = roots(base,kw['a_kits'][0]) if base is not None else None
        players = [Seat(actor=actors[0],base=base,indices=idx),actors[1]]
    else:
        need(actors is None and base is None,'replay')
        players = [Seat(packet=replay['tape'][:,:,i:i+3],pilot=i==0) for i in (0,3)]
    data = prev.play(lib,kw,rival,actors=players,steps=steps)
    target = players[0].target
    target[data['tape'][:150,:,22]<0] = -1
    data['target'] = target
    if replay is not None:
        need(all(np.array_equal(v,replay[key]) for key,v in data.items()),'native replay')
    return data


def compare(base,add,idx):
    for j,t in enumerate(idx):
        if t<0:
            need(all(np.array_equal(base[key][:,j],add[key][:,j]) for key in ('tape','target','active'))
                 and all(base[key][j]==add[key][j] for key in ('ticks','result')),'non-edit drift')
            continue
        a,y = base['tape'][:,j],add['tape'][:,j]
        need(np.array_equal(a[:t],y[:t]) and all(
            np.array_equal(base[key][:t+1,j],add[key][:t+1,j]) for key in ('active','target')),'prefix')
        need(y[t,0]==base['target'][t,j]!=a[t,0] and
             np.array_equal(a[t,1:12],y[t,1:12]) and np.array_equal(a[t,22:],y[t,22:]),'angle')


def records(plan,hashes,lib=None):
    expected = {x[0]+'_'+arm for x in plan['tasks'] for arm in ARMS}
    need(len(expected)==24 and set(hashes)==expected=={p.stem for p in OUT.glob('*.npz')},'files')
    for name,_,rival,order,kw,encoded in plan['tasks']:
        k.guard()
        meta,tasks = k.native(kw,rival)
        need(k.r.sha256(bytes(tasks)).hexdigest()==encoded,'tasks')
        kit = kw['a_kits'][0]
        arms = {}
        for key in ARMS:
            stem = name+'_'+key
            path = OUT/(stem+'.npz')
            need(h.sha(path)==hashes[stem],'batch')
            with np.load(path,allow_pickle=False) as raw:
                data = arms[key] = dict(raw)
            target = data.pop('target')
            audit.validate_tape(**data,kit=kit)
            live = data['tape'][:150,:,22]>=0
            need(target.shape==(150,248) and target.dtype==np.int32 and
                 (target[~live]==-1).all() and ((target[live]>=0)&(target[live]<=255)).all(),'targets')
            data['target'] = target
            if lib is not None:
                collect(lib,kw,rival,replay=data)
        idx = roots(arms['base'],kit)
        compare(arms['base'],arms['add'],idx)
        for j,m in enumerate(meta):
            games = {}
            for key,data in arms.items():
                n = int(data['ticks'][j])
                games[key] = dict(ticks=n,outcome=old.OUTCOMES[data['result'][j]],
                                  tape=data['tape'][:(n+3)//4,j])
            yield dict(map=m['map'],side=m['side'],rival=rival,kit=kit,order=order,
                       root=int(idx[j]),**games)


def excluded():
    paths,_ = k.inputs()
    actors = k.actors({key:paths[key] for key in ('student','dc')})
    players = [actors[key]['actor'] for key in ('student','dc')]
    kw = dict(h.settings('random',BASE+600000),pairs=124,n_slots=248,n_threads=1,
              swap_kits=False,a_kits=[k.r.FILM[1]]*124,b_kits=[k.r.COUNTER[1]]*124)
    with TemporaryDirectory() as tmp:
        lib = k.library(Path(tmp))
        base = collect(lib,kw,'dc',players,steps=160)
        add = collect(lib,kw,'dc',players,base=base,steps=160)
        idx = roots(base,kw['a_kits'][0])
        compare(base,add,idx)
        need((idx>=0).any(),'no edits')
        for data in (base,add):
            collect(lib,kw,'dc',replay=data,steps=160)
        print('excluded 160 decisions, both arms matched, edits',int((idx>=0).sum()))


def launch(plan,pin):
    models = k.actors(plan['paths'])
    k.guard()
    need(plan==spec() and digest(plan)==pin,'reservation')
    OUT.mkdir(mode=0o700)
    h.save(OUT/'plan.json',plan)
    lib = k.library(OUT)
    hashes = {}
    for name,_,rival,_,kw,_ in plan['tasks']:
        actors = [models[x]['actor'] for x in ('student',rival)]
        base = None
        for key in ARMS:
            k.guard()
            need({n:v for n,v in os.environ.items() if n.startswith('BOPL')}==plan['env'],'env')
            data = collect(lib,kw,rival,actors,base=base)
            if key=='base':
                base = data
            else:
                compare(base,data,roots(base,kw['a_kits'][0]))
            stem = name+'_'+key
            path = OUT/(stem+'.npz')
            with path.open('xb') as f:
                np.savez(f,**data)
            hashes[stem] = h.sha(path)
            print(stem,'complete',flush=True)
    report = kb06_metrics.score(records(plan,hashes))
    need(plan==spec()==h.read(OUT/'plan.json'),'drift')
    h.save(OUT/'report.json',report)
    h.save(OUT/'complete.json',dict(pin=pin,batches=hashes,report=h.sha(OUT/'report.json')))


def verify(plan,pin,seal):
    path = OUT/'complete.json'
    need(h.sha(path)==seal and h.read(OUT/'plan.json')==plan,'seal')
    done = h.read(path)
    need(done['pin']==pin and h.sha(OUT/'report.json')==done['report'],'receipt')
    with TemporaryDirectory() as tmp:
        report = kb06_metrics.score(records(plan,done['batches'],k.library(Path(tmp))))
    need(report==h.read(OUT/'report.json') and plan==spec() and h.sha(path)==seal,'reconstruction')
    print(done['report'])


if __name__=='__main__':
    args = sys.argv[1:]
    need(__debug__ and sys.dont_write_bytecode and Path.cwd()==h.ROOT and Path(sys.prefix)==A/'venv','python')
    need(not any(n.startswith('BOPL') for n in os.environ) and os.getenv('NVIDIA_TF32_OVERRIDE')=='0','env')
    torch.set_float32_matmul_precision('highest')
    k.guard()
    if args==['excluded']:
        excluded()
    else:
        plan = spec()
        pin = digest(plan)
        if args==['check']:
            import check_kb07
            check_kb07.validate_plan(plan,pin)
            k.actors(plan['paths'])
            print(pin)
        elif args==['launch',pin]:
            launch(plan,pin)
        else:
            need(len(args)==3 and args[:2]==['verify',pin],'arguments')
            verify(plan,pin,args[2])
