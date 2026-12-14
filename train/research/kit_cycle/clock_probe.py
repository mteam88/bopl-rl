"""Offline sensitivity of two frozen policies to the collection horizon.

Regenerate the student tapes. Query policy copies on each real history with
the two clock fractions replaced since the first decision. Never feed any
shadow outputs back to either player.
"""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import kb04 as k
from kb04 import need, torch

P = 'de127e22b071803d4bd5a901640b4231fe7e4ff1c4bd51ab9d59e63afc1fa44a'
CAPS = (10800,640,2560)
NAMES = ('student','joint')
MULTI = np.array([(i>>1).bit_count()>=2 for i in range(16)])


def substitute(obs,t,cap):
    x = obs.clone()
    x[:,2] = 4*t/cap
    x[:,13] = (cap-4*t)/cap
    return x


def tv(a,b):
    return np.abs(a-b).sum(-1)*.5


def measures(p):
    """p has shape (2 policies, 3 clocks, lanes, 16 buttons)."""
    need(p.shape[:2]==(2,3) and p.shape[-1]==16 and np.isfinite(p).all() and
         (p>=0).all() and np.allclose(p.sum(-1),1),'probabilities')
    result = {}
    for i,cap in enumerate(CAPS):
        a,b = p[:,i]
        result[f'gap_{cap}'] = tv(a,b)
        result[f'start_gap_{cap}'] = a[:,2:].sum(-1)-b[:,2:].sum(-1)
        result[f'multi_gap_{cap}'] = a[:,MULTI].sum(-1)-b[:,MULTI].sum(-1)
        if i:
            for j,key in enumerate(NAMES):
                result[f'{key}_tv_{cap}'] = tv(p[j,0],p[j,i])
            for key in ('gap','start_gap','multi_gap'):
                result[f'{key}_change_{cap}'] = result[f'{key}_{cap}']-result[f'{key}_10800']
    return result


def eligible(t,live,mask,previous):
    free = live & (mask.sum(-1)>1)
    voluntary = free & mask[np.arange(len(mask)),previous] & (t>0)
    idle = voluntary & (previous<2)
    return dict(live=live,first=live & (t==0),locked=live & ~free,
                forced=free & ~voluntary & (t>0),voluntary=voluntary,idle=idle)


class Observe:
    def __init__(self,players,tape,levels):
        self.acting = players['student']['actor']
        self.models = [players[name]['actor'].policy for name in NAMES]
        self.states = [[m.initial(248) for _ in CAPS] for m in self.models]
        self.tape,self.levels,self.t = tape,levels,0
        self.data = {}

    def init_state(self,n):
        return self.acting.init_state(n)

    def act(self,obs,mask,state,**kwargs):
        t = self.t
        self.t += 1
        live = self.tape[t,:,22]>=0
        previous = self.tape[t-1,:,1] if t else np.zeros(248,int)
        history = obs[:,169:173].numpy() @ [1,2,4,8]
        need(np.array_equal(history[live],previous[live]),'history')
        allowed = mask[:,256:272].bool()
        take = eligible(t,live,allowed.numpy(),previous)
        need(np.array_equal(take['locked'],live & (obs[:,173].numpy()>0)),'latch')
        tap = k.gate._Tap(self.acting.w_actor_t)
        with patch.object(self.acting,'w_actor_t',tap):
            actions,carry = self.acting.act(obs,mask,state,**kwargs)
        p = np.zeros((2,3,248,16))
        for i,m in enumerate(self.models):
            offset = k.gpu.layout.decoder_buttons_offset(m.aim_fourier,m.aim_ar)
            for j,cap in enumerate(CAPS):
                x = obs if not j else substitute(obs,t,cap)
                raw,self.states[i][j] = m.step_raw(x,self.states[i][j])
                if i==j==0:
                    need(torch.equal(carry,self.states[0][0]) and
                         torch.equal(raw[:,:m.width],tap.raw[:,:m.width]),'reference drift')
                logits = raw[:,offset:offset+16].double()
                p[i,j,live] = torch.softmax(logits[live].masked_fill(~allowed[live],-torch.inf),-1).numpy()
        metrics = measures(p[:,:,live])
        if not t:
            need(all((v==0).all() for key,v in metrics.items() if '_change_' in key or '_tv_' in key),'origin')
        for name,selected in take.items():
            group = self.data.setdefault(name,{})
            levels = self.levels[selected]
            for key,value in dict(metrics,rows=np.ones(live.sum())).items():
                group.setdefault(key,np.zeros(124))[:] += np.bincount(levels,value[selected[live]],minlength=124)
        return actions,carry


def summarize(batches):
    summary = {}
    for name in batches[0]:
        total = {k:sum(x[name][k] for x in batches) for k in batches[0][name]}
        n = total.pop('rows')
        result = summary[name] = dict(rows=int(n.sum()),maps=int((n>0).sum()))
        if n.sum()==0:
            continue
        for key,v in total.items():
            if name!='idle' and ('start_' in key or 'multi_' in key):
                continue
            mean = v.sum()/n.sum()
            half = 1.96*np.sqrt(124/123)*np.linalg.norm(v-mean*n)/n.sum()
            result[key] = [100*mean,100*half]
    need(summary['live']['rows']==sum(summary[x]['rows'] for x in ('first','locked','forced','voluntary')),
         'partition')
    return summary


@torch.inference_mode()
def run(seal):
    k.guard()
    plan = k.spec()
    close = k.OUT/'complete.json'
    need(k.digest(plan)==P and k.h.sha(close)==seal and k.h.read(k.OUT/'plan.json')==plan,'inputs')
    receipt = k.h.read(close)
    need(receipt['pin']==P and k.h.sha(k.OUT/'report.json')==receipt['report'],'receipt')
    players = k.actors(plan['paths'])
    records = {key:[] for key in k.RIVALS}
    with TemporaryDirectory() as tmp:
        lib = k.library(Path(tmp))
        for name,pilot,rival,order,kw,_ in plan['tasks']:
            if pilot!='student':
                continue
            k.guard()
            path = k.OUT/(name+'.npz')
            need(k.h.sha(path)==receipt['batches'][name],'tape')
            with np.load(path,allow_pickle=False) as archived:
                expected = dict(archived)
            levels = np.array([x['map'] for x in k.native(kw,rival)[0]])
            probe = Observe(players,expected['tape'],levels)
            actual = k.play(lib,kw,rival,actors=[probe,players[rival]['actor']])
            need(all(np.array_equal(actual[key],v) for key,v in expected.items()),'actor replay')
            need(probe.data['live']['rows'].sum()==((expected['ticks']+3)//4).sum(),'row count')
            records[rival].append(probe.data)
            print(name,'matched',file=sys.stderr,flush=True)
    need(all(len(v)==6 for v in records.values()) and k.h.sha(close)==seal and k.spec()==plan,'drift')
    records['all'] = sum(records.values(),[])
    return dict(pin=P,seal=seal,source=k.h.sha(Path(__file__)),
                groups={key:summarize(v) for key,v in records.items()})


if __name__=='__main__':
    need(__debug__ and sys.dont_write_bytecode and len(sys.argv)==2 and Path.cwd()==k.h.ROOT and
         Path(sys.prefix)==k.A/'venv' and not any(x.startswith('BOPL') for x in os.environ)
         and os.environ.get('NVIDIA_TF32_OVERRIDE')=='0','environment')
    torch.set_float32_matmul_precision('highest')
    print(json.dumps(run(sys.argv[1]),indent=2,allow_nan=False))
