"""KB05. A paired four-tick choice at the first eligible Bow + Drill request."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

import kb04 as k
import check_kb04 as check
from kb04 import need, h, torch, digest

HERE = Path(__file__).resolve().parent
OUT = k.A/'kb05'
PARENT = 'de127e22b071803d4bd5a901640b4231fe7e4ff1c4bd51ab9d59e63afc1fa44a'
SEAL = 'a5f78fc7b985a62c7a5a46978a13880d85e8016f18410db2aab02cf69805cbab'
ARMS = dict(bow=4,drill=26)
COUNTS = [130,79,97,133,109,108,120,75,101,106,92,103]


def plan():
    parent = k.spec()
    need(digest(parent)==PARENT and h.read(k.OUT/'plan.json')==parent,'KB04 plan')
    need(h.sha(k.OUT/'complete.json')==SEAL,'KB04 seal')
    rec = h.read(k.OUT/'complete.json')
    need(rec['pin']==PARENT and rec['report']==h.sha(k.OUT/'report.json'),'KB04 receipt')
    check.parity(parent,rec)
    files = ('kb05.py','kb05_metrics.py','test_kb05.py','test_kb05_metrics.py','KB05.md',
             'check_kb05.py','test_check_kb05.py')
    return dict(study='KB05',kb04=SEAL,parent=PARENT,counts=COUNTS,
                files={str((HERE/f).relative_to(h.ROOT)):h.sha(HERE/f) for f in files},
                env=dict(k.r.environment(OUT),BOPL_GPU_EVAL_LIB=str(k.LIB)))


def roots(tape,kit):
    """Eligibility depends on pre-step state and sampled packet only."""
    a = tape[:75]
    b,d = kit.index(4),kit.index(26)
    prior = np.zeros(a.shape[:2],bool)
    prior[1:] = np.maximum.accumulate((a[:-1,:,12:15]>0).any(2),axis=0)
    take = ~prior & (a[:,:,6:9]==kit).all(2) & (a[:,:,2]==0) & (a[:,:,22]>0)
    buttons = a[:,:,1]
    for slot in (b,d):
        bit = 2<<slot
        take &= (buttons & bit != 0) & (a[:,:,9+slot]==1)
        take &= ((a[:,:,22] >> ((buttons&1)|bit)) & 1)!=0
    return np.where(take.any(0),take.argmax(0),-1)


class Choose:
    """Sample both heads normally, then change only the selected ability bits."""
    def __init__(self,actor,base,indices,bit):
        self.actor,self.base,self.indices,self.bit = actor,base,indices,bit
        self.t = 0
        self.init_state = actor.init_state

    def act(self,obs,mask,state,**kwargs):
        packet,carry = self.actor.act(obs,mask,state,**kwargs)
        t = self.t
        self.t += 1
        rows = np.flatnonzero(self.indices==t)
        if len(rows):
            original = self.base[t,rows,:3]
            need(np.array_equal(packet[rows].numpy(),original),'root sample')
            codes = (original[:,1]&1)|self.bit
            need((mask[rows,256+codes]!=0).all().item() and
                 (mask[rows,272]!=0).all().item(),'root legality')
            packet = packet.clone()
            packet[rows,1] = torch.from_numpy(codes).to(packet.dtype)
        return packet,carry


def compare(base,branch,indices,bit):
    a,b = base['tape'],branch['tape']
    before = (np.arange(len(a))[:,None]<indices) | (indices<0)
    need(np.array_equal(a[before],b[before]),'prefix')
    for key in ('ticks','result'):
        need(np.array_equal(base[key][indices<0],branch[key][indices<0]),'unchanged')
    take = np.flatnonzero(indices>=0)
    at = (indices[take],take)
    x,y = a[at].copy(),b[at]
    x[:,1] = (x[:,1]&1)|bit
    # All twelve pre-action columns and both legal sets, excluding post-step telemetry.
    need(np.array_equal(x[:,:12],y[:,:12]) and np.array_equal(x[:,22:],y[:,22:]),'root edit')


def read(path,sha):
    need(h.sha(path)==sha,'batch digest')
    with np.load(path,allow_pickle=False) as data:
        need(sorted(data.files)==['result','tape','ticks'],'archive')
        out = dict(data)
    check.validate_tape(**out)
    return out


def sources():
    rec = h.read(k.OUT/'complete.json')
    tasks = [x for x in k.design() if x[1]=='student']
    for (name,_,rival,order,kw,encoded),n in zip(tasks,COUNTS,strict=True):
        k.guard()
        base = read(k.OUT/(name+'.npz'),rec['batches'][name])
        kit = kw['a_kits'][0]
        idx = roots(base['tape'],kit)
        need(int((idx>=0).sum())==n,'root count')
        meta,table = k.native(kw,rival)
        need(k.r.sha256(bytes(table)).hexdigest()==encoded,'schedule')
        yield name,rival,order,kw,kit,base,idx,meta


def game(data,j,kit):
    ticks = int(data['ticks'][j])
    return dict(kit=kit,ticks=ticks,outcome=check.OUTCOMES[data['result'][j]],
                tape=data['tape'][:(ticks+3)//4,j])


def records(hashes,lib=None):
    stems = set()
    for name,rival,order,kw,kit,base,idx,meta in sources():
        arms = dict(base=base)
        for arm,ability in ARMS.items():
            stem = name+'_'+arm
            stems.add(stem)
            data = arms[arm] = read(OUT/(stem+'.npz'),hashes[stem])
            compare(base,data,idx,2<<kit.index(ability))
            if lib is not None:
                replay = k.play(lib,kw,rival,replay=data['tape'])
                need(all(np.array_equal(data[key],replay[key]) for key in data),'branch replay')
        for j,row in enumerate(meta):
            yield dict(map=row['map'],side=row['side'],order=order,kit=kit,rival=rival,root=int(idx[j]),
                       **{key:game(v,j,kit) for key,v in arms.items()})
    need(stems==set(hashes)=={p.stem for p in OUT.glob('*.npz')} and len(stems)==24,'batch set')


def players():
    paths,_ = k.inputs()
    return k.actors({name:paths[name] for name in ('student',*k.RIVALS)})


def launch(spec,pin):
    import kb05_metrics
    actors = players()
    k.guard()
    need(plan()==spec and digest(spec)==pin,'pin')
    OUT.mkdir(mode=0o700)
    h.save(OUT/'plan.json',spec)
    lib = k.library(OUT)
    hashes = {}
    for name,rival,order,kw,kit,base,idx,_ in sources():
        left,right = actors['student']['actor'],actors[rival]['actor']
        actual = k.play(lib,kw,rival,actors=[left,right])
        need(all(np.array_equal(actual[key],base[key]) for key in base),'base replay')
        for arm,ability in ARMS.items():
            k.guard()
            need({n:v for n,v in os.environ.items() if n.startswith('BOPL')}==spec['env'],'env')
            bit = 2<<kit.index(ability)
            actor = Choose(left,base['tape'],idx,bit)
            data = k.play(lib,kw,rival,actors=[actor,right])
            compare(base,data,idx,bit)
            stem = name+'_'+arm
            path = OUT/(stem+'.npz')
            with path.open('xb') as f:
                np.savez(f,**data)
            hashes[stem] = h.sha(path)
            print(stem,'complete',flush=True)
    result = kb05_metrics.score(records(hashes))
    need(spec==plan()==h.read(OUT/'plan.json'),'drift')
    h.save(OUT/'report.json',result)
    h.save(OUT/'complete.json',dict(pin=pin,batches=hashes,report=h.sha(OUT/'report.json')))


def verify(spec,pin,seal):
    import kb05_metrics
    close = OUT/'complete.json'
    need(h.sha(close)==seal and h.read(OUT/'plan.json')==spec,'seal')
    done = h.read(close)
    need(done['pin']==pin and h.sha(OUT/'report.json')==done['report'],'receipt')
    with TemporaryDirectory() as tmp:
        result = kb05_metrics.score(records(done['batches'],k.library(Path(tmp))))
    need(result==h.read(OUT/'report.json') and plan()==spec and h.sha(close)==seal,'reconstruction')
    print(done['report'])


def main(args):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd()==h.ROOT and Path(sys.prefix)==k.A/'venv','python')
    need(not any(x.startswith('BOPL') for x in os.environ) and os.environ.get('NVIDIA_TF32_OVERRIDE')=='0','env')
    torch.set_float32_matmul_precision('highest')
    k.guard()
    spec = plan()
    pin = digest(spec)
    if args==['check']:
        players()
        need(sum(int((x[6]>=0).sum()) for x in sources())==1253,'support')
        print(pin)
    elif args==['launch',pin]:
        launch(spec,pin)
    else:
        need(len(args)==3 and args[:2]==['verify',pin],'mode')
        verify(spec,pin,args[2])


if __name__=='__main__':
    main(sys.argv[1:])
