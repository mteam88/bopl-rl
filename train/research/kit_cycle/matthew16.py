"""KM01. Ordered human combo round robin on CPU against two frozen rivals."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np
from branch import h,r,gate,gpu,need,A,torch,digest
from check_qualify import paired

HERE = Path(__file__).resolve().parent
OUT = A/'km01'
LIST = h.ROOT/'native/data/lineups-matthew.txt'
BASE = 629000000
PILOTS = ('student','ordinary')
RIVALS = ('dc','k2')
CPUS = (5,7,8,9)


def guard():
    need(__debug__ and sys.dont_write_bytecode and Path.cwd()==h.ROOT and Path(sys.prefix)==A/'venv','python')
    need(os.getenv('CUDA_VISIBLE_DEVICES')=='' and os.getenv('NVIDIA_TF32_OVERRIDE')=='0' and
         torch.get_num_threads()==1 and os.nice(0)==19 and os.sched_getaffinity(0) in [{i} for i in CPUS],'CPU')
    for d in (h.ROOT,h.ROOT/'train',HERE.parent,HERE,A,OUT,*A.glob('*/'),*A.glob('*/panel')):
        need(not (d/'PAUSE').exists(),'pause')
    need(shutil.disk_usage(A).free>28*2**30,'disk')


def combos():
    need(h.sha(LIST)=='54f86c63513330321f81eff59f9acea5d0a60adb5b7ae10f394896b952e8440c','list drift')
    kits = [list(map(int,x.split(','))) for line in LIST.read_text().splitlines()
            if (x:=line.partition('#')[0].strip())]
    need(len(kits)==len(set(map(tuple,kits)))==16 and kits[1]==[2,2,20] and
         all(len(k)==3 and 15 not in k for k in kits),'combos')
    return kits


def design(kits):
    tasks = []
    for i,rival in enumerate(RIVALS):
        seed = BASE+1000*i
        order = np.random.default_rng(seed+100000).permutation(256)
        kw = dict(h.settings('random',seed),pairs=256,n_slots=64,n_threads=1,swap_kits=False,
                  a_kits=[kits[j//16] for j in order],b_kits=[kits[j%16] for j in order])
        def role(bits):
            return dict(kind='model',ablate=bits,actflags=0)
        _,native = gpu.build_schedule(pa=role(112),pb=role(16 if rival=='k2' else 112),
            **{k:v for k,v in kw.items() if k not in ('n_slots','n_threads','temp_a','temp_b','use_bf16')})
        for key in PILOTS:
            tasks.append([key+'_'+rival,key,rival,kw,r.sha256(bytes(native)).hexdigest()])
    return tasks


def spec():
    prior = A/'kc09/plan.json'
    need(h.sha(prior)=='9adce2c49a685f3e4fe7593564d9da317626ee07ccc895a718d53303843893ac','KC09 plan')
    old = h.read(prior)
    need(r.inputs()==old['inputs'],'evaluator drift')
    paths = {x:old['paths'][x] for x in PILOTS+RIVALS}
    models = {x:h.identify(Path(path)) for x,path in paths.items()}
    need(all(v==old['models'][x] for x,v in models.items()),'changed actor')
    kits = combos()
    files = [LIST,HERE/'KM01.md',HERE/'branch.py',HERE/'check_qualify.py',HERE/'test_matthew16.py',
             Path(__file__),h.ROOT/'eval/gpu_eval.c',h.ROOT/'eval/map_catalogue.py',h.ROOT/'eval/map_set.py']
    return dict(study='KM01',inputs=old['inputs'],models=models,paths=paths,kits=kits,tasks=design(kits),
                sources={str(p.relative_to(h.ROOT)):h.sha(p) for p in files},env=r.environment(OUT),
                torch=str(torch.__version__),numpy=np.__version__)


def batch(plan,index):
    name,a,b,kw,_ = plan['tasks'][index]
    path = OUT/(name+'.jsonl')
    rows = list(map(json.loads,path.read_bytes().splitlines()))
    need(len(rows)==512,'missing games')
    for x,y in zip(rows,h.schedule(kw),strict=True):
        expected = dict(y,seed_base=kw['seed_base'],a=plan['paths'][a],b=plan['paths'][b])
        need(digest({k:x[k] for k in expected})==digest(expected),'assignment')
        t,d,v = x['ticks'],x['draw_kind'],x['behavior']
        need(x['outcome'] in ('a','b','draw') and type(t) is int and 0<t<=10800 and
             (d in ('timeout','both-dead','neither-won') if x['outcome']=='draw' else d is None)
             and (d=='timeout')==(t==10800),'terminal')
        need(all((t+3)//4==v['decisions']==v['free_'+s]+v['latched_'+s] for s in 'ab'),'clock')
    n = Counter(x['outcome'] for x in rows)
    return rows,dict(sha256=h.sha(path),games=512,pairs=256,delay_a=0,delay_b=0,
                     wins=n['a'],draws=n['draw'],losses=n['b'])


def worker(plan,pin,i):
    name,a,b,kw,_ = plan['tasks'][i]
    need(os.sched_getaffinity(0)=={CPUS[i]} and h.read(OUT/'plan.json')==plan,'worker')
    (OUT/(name+'.attempt')).touch(exist_ok=False)
    os.environ.update(plan['env'])
    def load(key):
        p = gate.load(gpu,Path(plan['paths'][key]),device='cpu')
        need(p['actflags']==0 and p['ablate']==(16 if key=='k2' else 112),'actor')
        return p
    pa,pb = load(a),load(b)
    settings = h.settings
    with patch.object(h,'settings',lambda track,base:dict(settings(track,base),n_threads=1)):
        parity = gate.preflight(h,pa,pb,BASE+500000+i*1000,device='cpu')
    print(name,'parity passed',flush=True)
    guard()
    path = OUT/(name+'.jsonl')
    need(not path.exists() and {k:v for k,v in os.environ.items() if k.startswith('BOPL')}==plan['env'],'drift')
    act = pa['actor'].act
    steps = 0
    def checked(*args,**kwargs):
        nonlocal steps
        steps += 1
        if steps%128==0:
            guard()
        if steps%2048==0:
            print(name,steps,'steps',flush=True)
        return act(*args,**kwargs)
    with patch.object(pa['actor'],'act',checked):
        stats = gpu.evaluate_matchup(pa['path'],pb['path'],pa_loaded=pa,pb_loaded=pb,**kw,
                                     device='cpu',games_out=path)
    guard()
    _,rec = batch(plan,i)
    need(all(stats[key]==v for key,v in rec.items() if key!='sha256') and spec()==plan,'receipt')
    h.save(OUT/(name+'.json'),dict(pin=pin,record=rec,parity=parity))
    print(name,'closed',flush=True)


def summarize(stream,kits):
    code = {tuple(kit):i for i,kit in enumerate(kits)}
    data = defaultdict(dict)
    for a,b,rows in stream:
        for x in rows:
            side = x['side']
            i,j = code[tuple(x['a_kit'])],code[tuple(x['kits'][:3] if side else x['kits'][3:])]
            key = b,i,j,side
            need(key not in data[a],'duplicate')
            data[a][key] = (x['seed'],x['map'],x['outcome'],x['ticks'])
    keys = [(b,i,j,s) for b in RIVALS for i in range(16) for j in range(16) for s in range(2)]
    need(set(data)==set(PILOTS) and all(set(d)==set(keys) for d in data.values()),'coverage')
    for k in keys:
        need(data['student'][k][:2]==data['ordinary'][k][:2],'unpaired')
    def cell(group):
        maps = [data['student'][k][1] for k in group]
        out = dict(n=len(group),maps=len(set(maps)))
        values = {}
        for a in PILOTS:
            rows = [data[a][k] for k in group]
            pts = np.array([dict(a=100,b=0,draw=50)[x[2]] for x in rows],float)
            late = np.array([x[3]>=6960 for x in rows])
            values[a] = np.stack([pts,np.where(late,50,pts)])
            out[a] = dict(wld=[int((pts==n).sum()) for n in (100,0,50)],score=float(pts.mean()),
                          late=int(late.sum()),timeouts=sum(x[3]==10800 for x in rows),
                          late_as_draw=float(values[a][1].mean()))
        out['delta_pp'],out['late_delta_pp'] = [paired(maps,v) for v in values['student']-values['ordinary']]
        return out
    return dict(all=cell(keys),rivals={b:cell([k for k in keys if k[0]==b]) for b in RIVALS},
                combos=[dict(kit=kit,**cell([k for k in keys if k[1]==i])) for i,kit in enumerate(kits)],
                mirrors=cell([k for k in keys if k[1]==k[2]]),
                focus=cell([k for k in keys if k[1] in (1,8,9)]))


def reconstruct(plan,pin):
    need(plan==h.read(OUT/'plan.json')==spec(),'plan changed')
    hashes,stream = {},[]
    for i,(name,a,b,_,_) in enumerate(plan['tasks']):
        path = OUT/(name+'.json')
        item = h.read(path)
        rows,record = batch(plan,i)
        need(item['pin']==pin and item['record']==record,'batch drift')
        gate.validate(item['parity'],plan['models'][a],plan['models'][b],BASE+500000+i*1000,device='cpu')
        hashes[name] = h.sha(path)
        stream.append((a,b,rows))
    need({f.stem for f in OUT.glob('*.jsonl')}==set(hashes),'extra games')
    return hashes,summarize(stream,plan['kits'])


def main(args):
    guard()
    need(not any(k.startswith('BOPL') for k in os.environ),'environment')
    torch.set_float32_matmul_precision('highest')
    plan = spec()
    pin = digest(plan)
    if args==['check']:
        print(pin)
    elif args==['launch',pin]:
        OUT.mkdir(mode=0o700)
        h.save(OUT/'plan.json',plan)
        def run(i):
            subprocess.run(['taskset','-c',str(CPUS[i]),sys.executable,'-B','-u',__file__,'worker',pin,str(i)],check=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(run,range(4)))
        guard()
        receipts,score = reconstruct(plan,pin)
        h.save(OUT/'score.json',score)
        h.save(OUT/'complete.json',dict(pin=pin,receipts=receipts,score=h.sha(OUT/'score.json')))
    elif len(args)==3 and args[:2]==['worker',pin] and args[2] in ('0','1','2','3'):
        worker(plan,pin,int(args[2]))
    else:
        close = OUT/'complete.json'
        need(args==['verify',pin,h.sha(close)],'seal')
        receipts,score = reconstruct(plan,pin)
        need(score==h.read(OUT/'score.json') and h.read(close)==dict(pin=pin,receipts=receipts,
             score=h.sha(OUT/'score.json')) and h.sha(close)==args[2],'reconstruction')
        print(h.sha(OUT/'score.json'))


if __name__=='__main__':
    main(sys.argv[1:])
