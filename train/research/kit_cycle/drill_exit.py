"""Exploratory KB04 native replay. Count Bow restrictions when Drill stops showing active."""
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import kb04 as k
from kb04 import need, torch
from kb04_follow import PIN, SEAL


class Playback:
    """Feed the original packets. Read the active flag only on unambiguous own slots."""
    def __init__(self,tape,kit,side):
        self.tape,self.kit,self.side = tape,kit,side
        self.active = np.full(tape.shape[:2],-1,np.int8)

    def init_state(self,n):
        need(n==248,'lanes')
        return 0

    def act(self,obs,mask,state,**kwargs):
        row = self.tape[state]
        if self.side==0:
            layout = k.gpu.layout
            slots = obs[:,layout.V4_SLOT_OFFSET:layout.V4_ENTITY_OFFSET].numpy().reshape(248,24,18)
            owned = (slots[:,:,0]==1)&(slots[:,:,1]==1)
            use = (row[:,22]>=0)&(row[:,6:9]==self.kit).all(1)&(owned.sum(1)==3)
            chosen = slots[use][owned[use]].reshape(-1,3,18)
            chosen = chosen[np.arange(len(chosen))[:,None],chosen[:,:,3].argsort(1)]
            need((chosen[:,:,3]==[0,.5,1]).all() and (chosen[:,:,17]==self.kit).all(),'IDs')
            need(np.array_equal(chosen[:,:,7],row[use,9:12]),'timer flags')
            flags = chosen[:,self.kit.index(26),8]
            need(np.isin(flags,[0,1]).all(),'active flag')
            self.active[state,use] = flags
        start = 3*self.side
        return torch.from_numpy(row[:,start:start+3].copy()),state+1


def observe(tape,active,kit):
    counts = Counter(starts=1)
    b,d = kit.index(4),kit.index(26)
    bit = 2<<b
    windows = np.flatnonzero(tape[:75,12:15].any(1))
    if not windows.size:
        return counts
    t = int(windows[0])
    if not tape[t,12+d] or tape[t,12:15].sum()!=1 or tuple(tape[t,6:9])!=tuple(kit):
        return counts
    counts['drill_first'] = 1
    # First legal chance to omit Bow during the next three decisions.
    for j in range(t+1,min(t+4,len(tape))):
        row = tape[j]
        code = int(row[1])
        if (tuple(row[6:9])==tuple(kit) and row[9+b] and code&bit and row[2]==0
                and int(row[22]) & (1<<(code^bit))):
            counts['early_request'] = 1
            counts['early_while_active'] = int(active[j]==1)
            counts['early_unknown'] = int(active[j]<0)
            counts['early_activated'] = int(row[12+b]>0)
            break
    # Do not jump across ambiguous rows. A cast can finish inside the window
    # before the first observed inactive flag. Count those cases separately.
    for j in range(t+1,len(tape)):
        if active[j]<0:
            counts['unknown'] = 1
            break
        if active[j]:
            if tape[j,12+b]:
                counts['bow_from_active_window'] = 1
            continue
        counts['inactive'] = 1
        row = tape[j]
        legal = any(int(row[22]) & (1<<code) for code in range(16) if code&bit)
        status = 'timer_low' if not row[9+b] else 'available' if legal else 'blocked'
        counts[status] = 1
        counts[status+'_requested'] = int(bool(row[1]&bit))
        counts[status+'_activated'] = int(row[12+b]>0)
        counts[status+'_previous_request'] = int(bool(tape[j-1,1]&bit))
        counts[status+'_prior_cast'] = counts['bow_from_active_window']
        break
    else:
        counts['no_more_samples'] = 1
    return counts


def run():
    need(__debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
         and not any(n.startswith('BOPL') for n in os.environ),'CPU')
    k.guard()
    spec = k.spec()
    close = k.OUT/'complete.json'
    need(k.digest(spec)==PIN and k.h.read(k.OUT/'plan.json')==spec and k.h.sha(close)==SEAL,'seal')
    receipts = k.h.read(close)
    groups = {key:Counter() for key in ('dc','r2','all')}
    with TemporaryDirectory() as tmp:
        lib = k.library(Path(tmp))
        for name,pilot,rival,order,kw,_ in spec['tasks']:
            if pilot!='student':
                continue
            k.guard()
            path = k.OUT/(name+'.npz')
            need(k.h.sha(path)==receipts['batches'][name],'batch')
            with np.load(path,allow_pickle=False) as raw:
                expected = dict(raw)
            kit = kw['a_kits'][0]
            actors = [Playback(expected['tape'],kit,i) for i in range(2)]
            actual = k.play(lib,kw,rival,actors=actors)
            need(all(np.array_equal(actual[x],v) for x,v in expected.items()),'replay')
            for i,ticks in enumerate(actual['ticks']):
                cell = observe(actual['tape'][:(ticks+3)//4,i],actors[0].active[:,i],kit)
                groups[rival].update(cell)
                groups['all'].update(cell)
    need(k.h.sha(close)==SEAL and k.spec()==spec,'drift')
    for g in groups.values():
        need(g['inactive']+g['unknown']+g['no_more_samples']==g['drill_first'],'coverage')
        need(g['available']+g['blocked']+g['timer_low']==g['inactive'],'partition')
    need(groups['all']['starts']==2976 and groups['all']['drill_first']==838,'anchor')
    return dict(seal=SEAL,source=k.h.sha(Path(__file__)),groups=groups)


if __name__=='__main__':
    print(json.dumps(run(),indent=2,allow_nan=False))
