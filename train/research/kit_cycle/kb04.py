"""KB04. Record reactive CPU openings at the unmodified 10,800-tick horizon."""
from contextlib import contextmanager
import ctypes as C
from itertools import permutations
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import branch
import check_kq02 as ref
from branch import A, r, h, need, gpu, gate, digest, torch
import kb04_metrics

HERE = Path(__file__).resolve().parent
OUT = A/'kb04'
LIB = A/'kb04-build/opening.so'
KS04 = 'e763bac2618933932c7c30cfbf70471d324e8a305040ab47381ca2afe6b93e50'
KC08 = 'f315515dd4ac22898039460f55f4a0c2eb33333c199df3b22b563b1ad9811407'
LIBRARY = '47fd82f9d85d957c3699c34a2c3880835df4e7f587395193e77c6af819d11d0b'
BASE = 628000000
PILOTS = ('ordinary','joint','student')
RIVALS = ('dc','r2')
SCHEDULE = '697cc2318669bd22d1e10e36e3d706cf07c616a9a10a21f551ec7a8a644a8873'


def guard():
    need(os.sched_getaffinity(0)=={5} and os.nice(0)==19,'CPU')
    need(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and torch.get_num_threads()==1,'threads')
    for folder in (h.ROOT,h.ROOT/'train',HERE.parent,HERE,A,OUT,*A.glob('*/'),*A.glob('*/panel')):
        need(not (folder/'PAUSE').exists(),'pause')
    need(shutil.disk_usage(A).free>28*2**30,'disk')


def native(kw,rival):
    def role(bits):
        return dict(kind='model',ablate=bits,actflags=0)
    return gpu.build_schedule(pa=role(112),pb=role(48 if rival=='r2' else 112),
        **{k:v for k,v in kw.items() if k not in ('n_slots','n_threads','temp_a','temp_b','use_bf16')})


def design():
    tasks = []
    strata = np.random.default_rng(BASE+100000).permutation(124).reshape(4,31)
    banned = ref.exclusions()
    for i,rival in enumerate(RIVALS):
        seed = BASE+1000*i
        kw = dict(h.settings('random',seed),pairs=124,n_slots=248,n_threads=1,swap_kits=False)
        rng = np.random.default_rng(seed)
        enemy = []
        for x in h.schedule(kw)[::2]:
            if x['map'] in strata[i]:
                enemy.append(r.COUNTER[1])
            else:
                while True:
                    row = rng.choice(r.p.teacher.POOL,3).tolist()
                    if tuple(sorted(row)) not in banned:
                        enemy.append(row)
                        break
        for j,kit in enumerate(permutations(r.FILM[1])):
            opts = dict(kw,a_kits=[list(kit)]*124,b_kits=enemy)
            encoded = r.sha256(bytes(native(opts,rival)[1])).hexdigest()
            for pilot in PILOTS:
                tasks.append([f'{rival}_{j}_{pilot}',pilot,rival,j,opts,encoded])
    need(digest(tasks)==SCHEDULE,'schedule')
    return tasks


def inputs():
    paths,ids = ref.actor_ids(KS04)
    student = A/'kc08/round18.bin'
    close = student.parent/'complete.json'
    need(h.sha(close)==KC08,'student closure')
    paths['student'] = str(student)
    ids['student'] = h.read(close)['rounds'][-1]['weights']
    paths = {k:paths[k] for k in PILOTS+RIVALS}
    models = {k:h.identify(Path(v)) for k,v in paths.items()}
    need(len({v[0] for v in models.values()})==5 and all(models[k]==ids[k] for k in paths),'identity')
    need(h.sha(LIB)==LIBRARY and h.sha(A/'libbopl_sim.so')==
         '26d86e6a698d32fd6a5f290c3e21257ba121bac2acff5c59c3be02ddf084614a','binaries')
    return paths,models


def spec():
    paths,models = inputs()
    files = [HERE/f for f in ('KB04.md','kb04.py','kb04.c','kb04_metrics.py','check_kb04.py',
             'test_kb04.py','test_kb04_metrics.py','test_check_kb04.py','branch.py','check_kq02.py',
             'check_qualify.py')]
    files += [h.ROOT/f for f in ('eval/gpu_eval.c','sim/abi/bopl_rl.c','sim/abi/bopl_rl.h',
              'eval/map_catalogue.py','eval/map_set.py','eval/evaluation_protocol.py')]
    files += sorted((h.ROOT/'train').glob('bopl*.h'))
    return dict(study='KB04',ks04=KS04,kc08=KC08,tasks=design(),paths=paths,models=models,
        files={str(p.relative_to(h.ROOT)):h.sha(p) for p in files},inputs=r.inputs(),
        library=[str(LIB),h.sha(LIB)],env=dict(r.environment(OUT),BOPL_GPU_EVAL_LIB=str(LIB)),
        numpy=np.__version__,torch=str(torch.__version__))


def actors(paths):
    result = {}
    for name,path in paths.items():
        actor = gate.load(gpu,Path(path),device='cpu')
        need(actor['actflags']==0 and actor['ablate']==(48 if name=='r2' else 112),'actor')
        result[name] = actor
    return result


def library(folder):
    need(gpu._LIB is None and h.sha(LIB)==LIBRARY,'private library')
    os.environ.update(r.environment(folder),BOPL_GPU_EVAL_LIB=str(LIB))
    lib = gpu._load_lib()
    lib.opening_tap.argtypes = [C.c_void_p,C.c_int,C.c_int,
                               np.ctypeslib.ndpointer(np.int32,shape=(248,24),flags='C_CONTIGUOUS')]
    lib.opening_tap.restype = C.c_int
    need((lib.gpu_eval_obs_stride(),lib.gpu_eval_mask_size(),lib.gpu_eval_num_atns())==(4836,277,3),'ABI')
    return lib


@contextmanager
def pool_for(lib,task):
    pool = lib.gpu_eval_open(248,1,0)
    need(pool,'pool')
    try:
        need(lib.gpu_eval_start(pool,task,248)==248,'start')
        yield pool
    finally:
        lib.gpu_eval_close(pool)


@torch.inference_mode()
def play(lib,kw,rival,actors=None,replay=None,steps=150):
    need((actors is None)!=(replay is None),'mode')
    _,task = native(kw,rival)
    tape = np.full((steps,248,24),-1,np.int32)
    ticks = np.full(248,4*steps,np.int32)
    result = np.full(248,3,np.int32)
    with pool_for(lib,task) as pool:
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
            keep = alive.astype(bool)
            need(np.array_equal(keep,result==3),'active')
            if not keep.any():
                break
            need(lib.opening_tap(pool,t,0,row)==1,'pre-step')
            need(np.array_equal(row[:,22]>=0,keep),'routing')
            for i in range(2):
                np.testing.assert_array_equal(obs[i][keep,2],np.float32(4*t/10800))
                np.testing.assert_array_equal(obs[i][keep,13],np.float32((10800-4*t)/10800))
                sl = slice(3*i,3*i+3)
                if actors is None:
                    act[i][keep] = replay[t,keep,sl]
                else:
                    y,carry[i] = actors[i].act(torch.from_numpy(obs[i]),torch.from_numpy(mask[i]),
                                              carry[i],temperature=(1.,1.,1.),gen=generators[i])
                    act[i][:] = y.numpy()
                row[keep,sl] = act[i][keep]
            n = lib.gpu_eval_step(pool,done,C.byref(count))
            need(lib.opening_tap(pool,t,1,row)==1,'post-step')
            for x in done[:count.value]:
                j = x.task_idx
                need(keep[j] and result[j]==3 and x.decisions==t+1 and 4*t<x.ticks<=4*t+4
                     and x.draw_kind!=1 and x.outcome in (0,1,2),'terminal')
                ticks[j],result[j] = x.ticks,x.outcome
            need(n==np.count_nonzero(result==3) and np.array_equal(alive,result==3),'terminal count')
    return dict(tape=tape,ticks=ticks,result=result)


def excluded():
    paths,_ = inputs()
    players = actors(paths)
    with TemporaryDirectory() as tmp:
        lib = library(Path(tmp))
        kw = dict(h.settings('random',BASE+600000),pairs=124,n_slots=248,n_threads=1,
                  swap_kits=False,a_kits=[r.FILM[1]]*124,b_kits=[r.COUNTER[1]]*124)
        data = play(lib,kw,'dc',[players[x]['actor'] for x in ('student','dc')],steps=8)
        check = play(lib,kw,'dc',replay=data['tape'],steps=8)
        need(all(np.array_equal(v,check[key]) for key,v in data.items()),'replay')
        print('excluded capture/replay matched')


def load_records(plan,batches,lib=None):
    need(set(batches)=={x[0] for x in plan['tasks']}=={p.stem for p in OUT.glob('*.npz')},'batch set')
    for name,pilot,rival,order,kw,expected in plan['tasks']:
        guard()
        path = OUT/(name+'.npz')
        need(h.sha(path)==batches[name],'tape hash')
        meta,task = native(kw,rival)
        need(r.sha256(bytes(task)).hexdigest()==expected,'task')
        with np.load(path,allow_pickle=False) as archive:
            need(sorted(archive.files)==['result','tape','ticks'],'archive')
            data = dict(archive)
        tape,ticks,result = (data[k] for k in ('tape','ticks','result'))
        need(tape.shape==(150,248,24) and ticks.shape==result.shape==(248,) and
             all(v.dtype==np.int32 for v in data.values()),'layout')
        active = np.arange(150)[:,None]*4<ticks
        need((tape[~active]==-1).all() and (tape[active,12:22]>=0).all() and
             ((result>=0)&(result<=3)).all(),'history')
        for j in (0,1):
            angles,codes,holds = tape[active,3*j:3*j+3].T
            need(((angles>=0)&(angles<=255)&(codes>=0)&(codes<=15)&(holds>=0)&(holds<=4)).all()
                 and ((tape[active,22+j]>>codes)&1).all(),'input')
        if lib is not None:
            replay = play(lib,kw,rival,replay=tape)
            need(all(np.array_equal(data[k],replay[k]) for k in data),'replay drift')
        for i,m in enumerate(meta):
            n = int(ticks[i])
            yield dict(pilot=pilot,rival=rival,order=order,map=m['map'],side=m['side'],seed=m['seed'],
                       kit=m['a_kit'],enemy=kw['b_kits'][m['pair']],ticks=n,
                       outcome=('b','a','draw','ongoing')[result[i]],tape=tape[:(n+3)//4,i])


def preflight(players):
    # Same CPU actor parity computation with a single simulator thread.
    settings = h.settings
    def single(track,seed):
        return dict(settings(track,seed),n_threads=1)
    records = []
    with patch.object(h,'settings',single):
        for i,key in enumerate(PILOTS+RIVALS):
            guard()
            records.append(gate.preflight(h,players[key],players['ordinary'],BASE+500000+1000*i,device='cpu'))
    return records


def launch(plan,pin):
    guard()
    players = actors(plan['paths'])
    need(plan==spec() and digest(plan)==pin,'drift')
    OUT.mkdir(mode=0o700)
    h.save(OUT/'plan.json',plan)
    lib = library(OUT)
    parity = preflight(players)
    hashes = {}
    for name,pilot,rival,order,kw,_ in plan['tasks']:
        guard()
        need({k:v for k,v in os.environ.items() if k.startswith('BOPL')}==plan['env'],'environment')
        data = play(lib,kw,rival,[players[x]['actor'] for x in (pilot,rival)])
        path = OUT/(name+'.npz')
        with path.open('xb') as f:
            np.savez(f,**data)
        hashes[name] = h.sha(path)
        print(name,'complete',flush=True)
    report = kb04_metrics.score(load_records(plan,hashes))
    need(spec()==plan==h.read(OUT/'plan.json'),'input drift')
    h.save(OUT/'report.json',report)
    h.save(OUT/'complete.json',dict(pin=pin,batches=hashes,parity=parity,report=h.sha(OUT/'report.json')))


def verify(plan,pin,seal):
    close = OUT/'complete.json'
    need(h.sha(close)==seal and h.read(OUT/'plan.json')==plan,'seal')
    done = h.read(close)
    need(done['pin']==pin and done['report']==h.sha(OUT/'report.json'),'receipt')
    for i,(name,item) in enumerate(zip(PILOTS+RIVALS,done['parity'],strict=True)):
        gate.validate(item,plan['models'][name],plan['models']['ordinary'],BASE+500000+1000*i,device='cpu')
    with TemporaryDirectory() as temp:
        result = kb04_metrics.score(load_records(plan,done['batches'],library(Path(temp))))
    need(result==h.read(OUT/'report.json') and h.sha(close)==seal and spec()==plan,'reconstruction')
    print(done['report'])


def main(args):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd()==h.ROOT and Path(sys.prefix)==A/'venv','python')
    need(not any(k.startswith('BOPL') for k in os.environ) and os.environ.get('NVIDIA_TF32_OVERRIDE')=='0','env')
    torch.set_float32_matmul_precision('highest')
    guard()
    if args==['design']:
        print(digest(design()))
        return
    if args==['excluded']:
        excluded()
        return
    plan = spec()
    pin = digest(plan)
    if args==['check']:
        import check_kb04
        check_kb04.validate_plan(plan,pin)
        actors(plan['paths'])
        print(pin)
    elif args==['launch',pin]:
        launch(plan,pin)
    else:
        need(len(args)==3 and args[:2]==['verify',pin],'arguments')
        verify(plan,pin,args[2])


if __name__=='__main__':
    main(sys.argv[1:])
