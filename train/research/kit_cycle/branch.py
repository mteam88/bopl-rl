"""KB01. First dual-ready Beam request, unedited or Platform-only, then free play."""
from pathlib import Path
from statistics import mean, stdev
import sys
import time
import json
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'consolidate'))
import run as r
from run import A,h,gpu,p,gate,need,digest
from unittest.mock import patch

OUT = A/'kb01'
MODELS = [A/'kc01/round10.bin',p.BASE]
N = 4
BASE = 615000000


def kw(i):
    base = BASE+1000*i
    other = h.np.random.default_rng(base).choice(p.teacher.POOL,(124,3)).tolist()
    other[:62] = [r.COUNTER[0]]*62
    return dict(h.settings('random',base),pairs=124,n_slots=248,swap_kits=False,
                a_kits=[r.FILM[0]],b_kits=other)


def spec():
    return dict(models=[h.identify(v) for v in MODELS], source=h.sha(Path(__file__)),
                upstream=r.inputs(), tasks=[kw(i) for i in range(N)], env=r.environment(OUT))


def wait_guard(fn, out):
    deadline = time.monotonic()+120
    while True:
        try:
            return fn(out)
        except ValueError as exc:
            if not str(exc).startswith(('other GPU compute job','low GPU memory')) or time.monotonic()>deadline:
                raise
            time.sleep(3)


class Trace:
    def __init__(self,actor,intervene=None):
        self.actor,self.meta,self.init_state = actor,actor.meta,actor.init_state
        self.edit = intervene
        self.trace = []
        self.used = torch.zeros(248,dtype=torch.bool,device='cuda')

    def act(self,obs,mask,state,**kwargs):
        act, carry = self.actor.act(obs,mask,state,**kwargs)
        root = torch.zeros_like(self.used)
        if self.edit is not None:
            j = gpu.layout.V4_SLOT_OFFSET
            s = obs[:,j:j+54].reshape(-1,3,18)
            b = act[:,1].long()
            # Change only the ability request. Avoid competing ready Roll.
            alt = (b & 1)|8
            root = (~self.used & (s[:,1,17]==28) & (s[:,2,17]==14) &
                    (s[:,1,1]==1) & (s[:,2,1]==1) & (s[:,1,7]==1) & (s[:,2,7]==1) &
                    ((b&4)!=0) & (((b&2)==0)|(s[:,0,7]==0)) & (act[:,2]==0) &
                    (mask[:,256:].gather(1,alt[:,None]).flatten()!=0))
            self.used |= root
        self.trace.append(torch.cat([act,root[:,None]],1).short())
        if self.edit:
            act[:,1] = torch.where(root,alt,b)
        return act,carry


def validate(x,y,nx,ny):
    # x and y contain sampled packets of BOTH seats before intervention.
    np = h.np
    for i,(na,nb) in enumerate(zip(nx,ny,strict=True)):
        a,b = x[:na,i],y[:nb,i]
        ia,ib = [np.flatnonzero(z[:,3]).tolist() for z in (a,b)]
        need(ia==ib and len(ia)<=1,'trigger drift')
        root = ia[0] if ia else -1
        end = root+1 if ia else max(na,nb)
        need(np.array_equal(a[:end],b[:end]), 'different joint prefix')
        yield root


def verify(plan):
    need(plan==h.read(OUT/'plan.json')==spec(),'drift')
    ids = plan['models']
    gate.validate(h.read(OUT/'parity.json'),*ids,BASE+500000)
    hashes = {}
    groups = {}
    for i,opts in enumerate(plan['tasks']):
        legs = []
        for edit in (0,1):
            path = OUT/f'{i}-{edit}.jsonl'
            trace = path.with_suffix('.npy')
            for f in (path,trace):
                hashes[f.name] = h.sha(f)
            counts = r.read_batch(path,opts,*MODELS)
            rows = p.validated(path.read_bytes(),*MODELS,opts)
            log = h.np.load(trace,allow_pickle=False)
            need(log.shape==(max(counts),248,8),'trace size')
            legs.append((rows,log,counts))
        (a,x,nx),(b,y,ny) = legs
        for m,n,root in zip(a,b,validate(x,y,nx,ny),strict=True):
            need(root>=0 or m==n,'untriggered change')
            item = (p.teacher.POINTS[m['outcome']],p.teacher.POINTS[n['outcome']],root)
            for key in ('all','counter' if m['pair']<62 else 'random'):
                groups.setdefault(key,{}).setdefault(m['map'],[]).append(item)
    result = {}
    for k,by_map in groups.items():
        cells = [item for block in by_map.values() for item in block]
        active = [b-a for a,b,t in cells if t>=0]
        avg = mean(b-a for a,b,t in cells)
        centered = [sum(b-a-avg for a,b,t in block) for block in by_map.values()]
        result[k] = dict(starts=len(cells),changed=len(active),raw=mean(a for a,b,t in cells),
                         platform=mean(b for a,b,t in cells),pp=100*avg,triggered_pp=100*mean(active) if active else None,
                         half95=196*stdev(centered)*len(centered)**.5/len(cells),
                         improved=sum(v>0 for v in active),worse=sum(v<0 for v in active))
    return dict(pin=digest(plan),files=hashes,summary=result)


def launch(plan):
    guard = r.guard
    with patch.object(r,'guard',lambda out:wait_guard(guard,out)),r.device(OUT):
        need(plan==spec(),'input drift')
        h.save(OUT/'plan.json',plan)
        a,b = [r.load(v) for v in MODELS]
        h.save(OUT/'parity.json',gate.preflight(h,a,b,BASE+500000))
        for i,opts in enumerate(plan['tasks']):
            for edit in (0,1):
                r.guard(OUT)
                actors = Trace(a['actor'],edit),Trace(b['actor'])
                path = OUT/f'{i}-{edit}.jsonl'
                report = gpu.evaluate_matchup(*map(str,MODELS),pa_loaded=dict(a,actor=actors[0]),
                    pb_loaded=dict(b,actor=actors[1]),games_out=path,**opts)
                need(report['delay_a']==report['delay_b']==0 and report['games']==248,'clock')
                tape = torch.cat([torch.stack(v.trace) for v in actors],-1).cpu().numpy()
                h.np.save(path.with_suffix('.npy'),tape,allow_pickle=False)
                print(i,edit,'complete')
        h.save(OUT/'complete.json',verify(plan))


if __name__=='__main__':
    plan = spec()
    if sys.argv[1:]==['check']:
        print(digest(plan))
    elif sys.argv[1:]==['launch',digest(plan)]:
        launch(plan)
    else:
        need(sys.argv[1:]==['verify',digest(plan),h.sha(OUT/'complete.json')],'pin')
        report = verify(plan)
        need(report==h.read(OUT/'complete.json'),'receipt')
        print(json.dumps(report['summary']))
