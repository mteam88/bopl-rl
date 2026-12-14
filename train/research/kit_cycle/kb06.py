"""KB06. Follow an optional Bow request at Drill exit to the full native terminal."""
import ctypes as C
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import kb04 as k
from kb04 import A, HERE, h, need, digest, torch, gpu
from kb06_trigger import opportunity, PARENT, SEAL
import check_kb04 as old
import check_kc10
import kb06_metrics

OUT = A/'kb06'
BASE = 633000000
SCHEDULE = '423489ba1d0ea03a40d890e1e4147479e4ecca4c92d732a06f761e309f19d242'
ARMS = ('base','add')


def design():
    # Reuse the KB04 counter partition and native task writer with new seeds
    # and the larger exclusion set from KC10. Restore bindings before return.
    blocked = k.ref.exclusions()
    # Rebuild KS05 additions separately from the independent fixture checker.
    path = A/'ks05/plan.json'
    need(h.sha(A/'ks05/complete.json')==check_kc10.SEAL and
         h.sha(path)==h.read(A/'ks05/complete.json')['allocation'],'KS05')
    blocked.update(tuple(sorted(x[3:])) for x in h.read(path)['spec']['tables']['joint'])
    need(len(blocked)==290,'defenders')
    with patch.multiple(k,BASE=BASE,PILOTS=('student',),SCHEDULE=SCHEDULE), \
            patch.object(k.ref,'exclusions',lambda:blocked):
        return k.design()


def spec():
    parent = k.spec()
    need(digest(parent)==PARENT and h.read(k.OUT/'plan.json')==parent,'KB04 plan')
    need(h.sha(k.OUT/'complete.json')==SEAL,'KB04 seal')
    rec = h.read(k.OUT/'complete.json')
    need(rec['pin']==PARENT and rec['report']==h.sha(k.OUT/'report.json'),'KB04 receipt')
    old.parity(parent,rec)
    files = dict(parent['files'])
    for name in ('KB06.md','kb06.py','kb06_order.py','kb06_trigger.py','kb06_support.json','kb06_metrics.py',
                 'check_kb06.py','test_kb06.py','test_kb06_metrics.py','test_check_kb06.py',
                 'drill_exit.py','kb04_follow.py','check_kc09.py','check_kc10.py'):
        path = HERE/name
        files[str(path.relative_to(h.ROOT))] = h.sha(path)
    result = dict(study='KB06',kb04=SEAL,parent=PARENT,tasks=design(),files=files,
                  env=dict(k.r.environment(OUT),BOPL_GPU_EVAL_LIB=str(k.LIB)))
    for key in ('inputs','numpy','torch','library'):
        result[key] = parent[key]
    for key in ('paths','models'):
        result[key] = {x:parent[key][x] for x in ('student',*k.RIVALS)}
    return result


def drill_flags(obs,row,kit):
    """Record a flag only with three identifiable self-owned slots."""
    layout = gpu.layout
    slots = obs[:,layout.V4_SLOT_OFFSET:layout.V4_ENTITY_OFFSET].reshape(248,24,18)
    owned = (slots[:,:,0]==1)&(slots[:,:,1]==1)
    use = (row[:,22]>=0)&(row[:,6:9]==kit).all(1)&(owned.sum(1)==3)
    chosen = slots[use][owned[use]].reshape(-1,3,18)
    chosen = chosen[np.arange(len(chosen))[:,None],chosen[:,:,3].argsort(1)]
    need((chosen[:,:,3]==[0,.5,1]).all() and (chosen[:,:,17]==kit).all(),'slot IDs')
    need(np.array_equal(chosen[:,:,7],row[use,9:12]),'timer flags')
    flags = chosen[:,kit.index(26),8]
    need(np.isin(flags,[0,1]).all(),'active flag')
    out = np.full(248,-1,np.int8)
    out[use] = flags
    return out


def roots(base,kit):
    return np.array([opportunity(base['tape'][:min(150,(int(ticks)+3)//4),i],
                                 base['active'][:,i],kit)[1]
                     for i,ticks in enumerate(base['ticks'])],dtype=int)


def intervene(packet,mask,base,indices,t,bit):
    lanes = np.flatnonzero(indices==t)
    if not len(lanes):
        return packet
    sampled = base['tape'][t,lanes,:3]
    need(np.array_equal(packet[lanes].numpy(),sampled),'root sample')
    codes = sampled[:,1]|bit
    need((codes!=sampled[:,1]).all() and (sampled[:,2]==0).all() and
         (mask[lanes,256+codes]!=0).all() and (mask[lanes,272]!=0).all(),'illegal edit')
    packet = packet.clone()
    packet[lanes,1] = torch.from_numpy(codes).to(packet.dtype)
    return packet


def compare(base,add,indices,kit):
    for lane,t in enumerate(indices):
        if t<0:
            need(all(np.array_equal(base[key][:,lane],add[key][:,lane]) for key in ('tape','active'))
                 and all(base[key][lane]==add[key][lane] for key in ('ticks','result')),'non-edit drift')
            continue
        a,b = base['tape'][:,lane],add['tape'][:,lane]
        need(np.array_equal(a[:t],b[:t]) and
             np.array_equal(base['active'][:t+1,lane],add['active'][:t+1,lane]),'prefix')
        x = a[t].copy()
        x[1] |= 2<<kit.index(4)
        need(x[1]!=a[t,1] and (int(x[22])>>int(x[1]))&1 and
             np.array_equal(x[:12],b[t,:12]) and np.array_equal(x[22:],b[t,22:]),'root edit')


@torch.inference_mode()
def play(lib,kw,rival,actors=None,replay=None,base=None,steps=2700):
    """KB04's fixed-lane sampler extended through timeouts, with a single optional edit."""
    need((actors is None)!=(replay is None) and (base is None or actors is not None),'mode')
    kit = kw['a_kits'][0]
    if base is not None:
        indices = roots(base,kit)
    active = np.full((150,248),-1,np.int8)
    _,task = k.native(kw,rival)
    tape = np.full((steps,248,24),-1,np.int32)
    ticks = np.full(248,4*steps,np.int32)
    result = np.full(248,3,np.int32)
    with k.pool_for(lib,task) as pool:
        def view(fn,n):
            return np.ctypeslib.as_array(fn(pool),shape=(248,n))
        obs = [view(f,4836) for f in (lib.gpu_eval_obs_a,lib.gpu_eval_obs_b)]
        mask = [view(f,277) for f in (lib.gpu_eval_mask_a,lib.gpu_eval_mask_b)]
        act = [view(f,3) for f in (lib.gpu_eval_act_a,lib.gpu_eval_act_b)]
        alive = np.ctypeslib.as_array(lib.gpu_eval_active(pool),shape=(248,))
        if actors is not None:
            carry = [a.init_state(248) for a in actors]
            generators = [torch.Generator().manual_seed(kw['seed_base']*m+j) for m,j in ((13,1),(17,2))]
        done = (gpu.GpuEvalDone*248)()
        count = C.c_int()
        for t,row in enumerate(tape):
            if t%150==0:
                k.guard()
            keep = alive.astype(bool)
            need(np.array_equal(keep,result==3),'active')
            if not keep.any():
                break
            need(lib.opening_tap(pool,t,0,row)==1,'pre-step')
            need(np.array_equal(row[:,22]>=0,keep),'routing')
            if t<150:
                active[t] = drill_flags(obs[0],row,kit)
            for i in range(2):
                np.testing.assert_array_equal(obs[i][keep,2],np.float32(4*t/10800))
                np.testing.assert_array_equal(obs[i][keep,13],np.float32((10800-4*t)/10800))
                sl = slice(3*i,3*i+3)
                if actors is None:
                    act[i][keep] = replay[t,keep,sl]
                else:
                    y,carry[i] = actors[i].act(torch.from_numpy(obs[i]),torch.from_numpy(mask[i]),
                                              carry[i],temperature=(1.,1.,1.),gen=generators[i])
                    if i==0 and base is not None and t<150:
                        y = intervene(y,mask[i],base,indices,t,2<<kit.index(4))
                    act[i][:] = y.numpy()
                row[keep,sl] = act[i][keep]
            n = lib.gpu_eval_step(pool,done,C.byref(count))
            need(lib.opening_tap(pool,t,1,row)==1,'post-step')
            for x in done[:count.value]:
                j = x.task_idx
                need(keep[j] and result[j]==3 and x.decisions==t+1 and 4*t<x.ticks<=4*t+4
                     and (x.draw_kind==1)==(x.ticks==10800) and x.outcome in (0,1,2)
                     and (x.outcome==2)==(x.draw_kind in (1,2,3)),'terminal')
                ticks[j],result[j] = x.ticks,x.outcome
            need(n==np.count_nonzero(result==3) and np.array_equal(alive,result==3),'terminal count')
    if steps==2700:
        need((result!=3).all(),"unfinished")
    return dict(tape=tape,ticks=ticks,result=result,active=active)


def check_replay(lib,kw,rival,data,steps=2700):
    restored = play(lib,kw,rival,replay=data['tape'],steps=steps)
    need(all(np.array_equal(data[key],restored[key]) for key in data),'native replay')


def excluded():
    """Exercise the actual sampler and changed packets off the study seed range."""
    paths,_ = k.inputs()
    actors = k.actors({key:paths[key] for key in ('student','r2')})
    players = [actors[key]['actor'] for key in ('student','r2')]
    kw = dict(h.settings('random',BASE+600000),pairs=124,n_slots=248,n_threads=1,
              swap_kits=False,a_kits=[k.r.FILM[1]]*124,b_kits=[k.r.COUNTER[1]]*124)
    with TemporaryDirectory() as temp:
        lib = k.library(Path(temp))
        base = play(lib,kw,'r2',players,steps=160)
        add = play(lib,kw,'r2',players,base=base,steps=160)
        kit = kw['a_kits'][0]
        indices = roots(base,kit)
        compare(base,add,indices,kit)
        need((indices>=0).any(),'untested intervention')
        for data in (base,add):
            check_replay(lib,kw,'r2',data,steps=160)
        print('excluded 160 decisions per lane, edits',int((indices>=0).sum()),'both replays matched')


def records(plan,hashes,lib=None):
    expected = {f'{name}_{arm}' for name,*_ in plan['tasks'] for arm in ARMS}
    need(set(hashes)==expected=={p.stem for p in OUT.glob('*.npz')} and len(expected)==24,'batches')
    for name,_,rival,order,kw,encoded in plan['tasks']:
        k.guard()
        meta,tasks = k.native(kw,rival)
        need(k.r.sha256(bytes(tasks)).hexdigest()==encoded,'task bytes')
        kit = kw['a_kits'][0]
        arms = {}
        for arm in ARMS:
            stem = name+'_'+arm
            path = OUT/(stem+'.npz')
            need(h.sha(path)==hashes[stem],'digest')
            with np.load(path,allow_pickle=False) as archive:
                need(sorted(archive.files)==['active','result','tape','ticks'],'archive')
                data = arms[arm] = dict(archive)
            tape,ticks,result,active = (data[key] for key in ('tape','ticks','result','active'))
            need(tape.shape==(2700,248,24) and ticks.shape==result.shape==(248,) and
                 all(x.dtype==np.int32 for x in (tape,ticks,result)) and
                 active.shape==(150,248) and active.dtype==np.int8,'layout')
            need(((ticks>0)&(ticks<=10800)).all() and np.isin(result,[0,1,2]).all()
                 and (result[ticks==10800]==2).all(),'outcome')
            live = np.arange(2700)[:,None]*4<ticks
            need((tape[~live]==-1).all() and (tape[live,12:22]>=0).all() and
                 np.isin(active,[-1,0,1]).all() and (active[~live[:150]]==-1).all(),'tape')
            for seat in range(2):
                aim,code,hold = tape[live,3*seat:3*seat+3].T
                need(((aim>=0)&(aim<256)&(code>=0)&(code<16)&(hold>=0)&(hold<5)).all() and
                     ((tape[live,22+seat]>>code)&1).all(),'packet')
            if lib is not None:
                check_replay(lib,kw,rival,data)
        indices = roots(arms['base'],kit)
        compare(arms['base'],arms['add'],indices,kit)
        for j,m in enumerate(meta):
            games = {}
            for key,data in arms.items():
                n = int(data['ticks'][j])
                games[key] = dict(ticks=n,outcome=old.OUTCOMES[data['result'][j]],
                                  tape=data['tape'][:(n+3)//4,j])
            yield dict(map=m['map'],side=m['side'],rival=rival,kit=kit,order=order,
                       root=int(indices[j]),**games)


def launch(plan,pin):
    actors = k.actors(plan['paths'])
    k.guard()
    need(plan==spec() and pin==digest(plan),'drift')
    OUT.mkdir(mode=0o700)
    h.save(OUT/'plan.json',plan)
    lib = k.library(OUT)
    hashes = {}
    for name,_,rival,order,kw,_ in plan['tasks']:
        players = [actors[x]['actor'] for x in ('student',rival)]
        base = None
        for arm in ARMS:
            k.guard()
            need({n:v for n,v in os.environ.items() if n.startswith('BOPL')}==plan['env'],'env')
            data = play(lib,kw,rival,players,base=base)
            if arm=='base':
                base = data
            else:
                kit = kw['a_kits'][0]
                compare(base,data,roots(base,kit),kit)
            stem = name+'_'+arm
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
    close = OUT/'complete.json'
    need(h.sha(close)==seal and h.read(OUT/'plan.json')==plan,'seal')
    done = h.read(close)
    need(done['pin']==pin and h.sha(OUT/'report.json')==done['report'],'receipt')
    with TemporaryDirectory() as temp:
        report = kb06_metrics.score(records(plan,done['batches'],k.library(Path(temp))))
    need(report==h.read(OUT/'report.json') and plan==spec() and h.sha(close)==seal,'reconstruction')
    print(done['report'])


def main(args):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd()==h.ROOT and Path(sys.prefix)==A/'venv','python')
    need(not any(n.startswith('BOPL') for n in os.environ) and os.getenv('NVIDIA_TF32_OVERRIDE')=='0','env')
    torch.set_float32_matmul_precision('highest')
    k.guard()
    if args==['excluded']:
        return excluded()
    plan = spec()
    pin = digest(plan)
    if args==['check']:
        import check_kb06
        check_kb06.validate_plan(plan,pin)
        k.actors(plan['paths'])
        print(pin)
    elif args==['launch',pin]:
        launch(plan,pin)
    else:
        need(len(args)==3 and args[:2]==['verify',pin],'arguments')
        verify(plan,pin,args[2])


if __name__=='__main__':
    main(sys.argv[1:])
