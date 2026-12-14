"""KQ01. Prespecified teacher comparison. No training or live inputs during design."""
from collections import defaultdict
from itertools import permutations
from pathlib import Path
from statistics import mean,stdev
import sys
from unittest.mock import patch

import orders as o
import screen as s
from screen import r,h,p,gpu,gate,need,digest,A

HERE = Path(__file__).resolve().parent
OUT = A/'kq01'
BASE = 622000000
TRAIN = '0f5f4b03622b43392df60587a741d00db89d046f01f51cf321a3a327d3745187'
SHARED = ('founder','ordinary','joint')
TARGET = ('roll','bow')
RIVALS = ('founder','k2')


def scenarios():
    excluded = {tuple(sorted(x[3:])) for x in o.rows({'name':'joint'})}
    learned = {tuple(sorted(x)) for x,_ in o.k.FILM}
    for i,track in enumerate((*TARGET,'other')):
        for block in range(6):
            seed = BASE+1000*(i*6+block)
            rival = RIVALS[block//3]
            rng = h.np.random.default_rng(seed)
            def sample(skip):
                while True:
                    x = rng.choice(p.teacher.POOL,3).tolist()
                    if tuple(sorted(x)) not in skip:
                        return x
            kw = dict(h.settings('random',seed),pairs=124,n_slots=248,swap_kits=False)
            maps = [x['map'] for x in h.schedule(kw)[::2]]
            left,right = [],[]
            for j,m in enumerate(maps):
                if track=='other':
                    left.append(sample(learned))
                    right.append(sample(excluded))
                else:
                    kit,counter = o.k.FILM[i]
                    left.append(list(list(permutations(kit))[(m+block)%6]))
                    right.append(counter if j<31 else sample(excluded))
            kw.update(a_kits=left,b_kits=right)
            for model in SHARED+((track,) if track in TARGET else ()):
                yield f'{track}_{block}_{model}',track,model,rival,kw


def paths(seal):
    done = h.read(o.OUT/'complete.json')
    need(h.sha(o.OUT/'complete.json')==seal and done['allocation']==h.sha(o.OUT/'plan.json'),'closure')
    need(h.read(o.OUT/'plan.json')['pin']==TRAIN and set(done['records'])==set(o.ARMS),'allocation')
    found = dict(founder=o.PARENT,k2=h.OPP['k2'])
    need(h.identify(o.PARENT)==list(o.IDENTITY.values()),'founder')
    for name,updates in o.ARMS.items():
        path = o.OUT/name/'receipt.json'
        record = h.read(path)
        need(record['pin']==TRAIN and done['records'][name]==h.sha(path),'record')
        model = Path(record['path'])
        need(model==o.OUT/name/'train/checkpoints'/f'policy-{updates*49152:09d}.bin' and
             record['initial']['sha256']==o.IDENTITY['sha256'] and
             h.identify(model)==[record['endpoint'][k] for k in ('sha256','metadata_sha256')],'endpoint')
        found[name] = model
    return found


def design():
    tasks = []
    for name,t,m,v,kw in scenarios():
        def actor(key):
            return dict(kind='model',ablate=s.BITS.get(key,112),actflags=0)
        _,table = gpu.build_schedule(pa=actor(m),pb=actor(v),**{k:z for k,z in kw.items()
            if k not in ('n_slots','n_threads','temp_a','temp_b','use_bf16')})
        tasks.append([name,t,m,v,kw,r.sha256(bytes(table)).hexdigest()])
    need(len(tasks)==66,'coverage')
    return tasks


def freeze(seal,training):
    need(training==TRAIN,'training')
    models = paths(seal)
    return dict(ks=seal,kc=training,tasks=design(),models={k:h.identify(v) for k,v in models.items()},
                paths={k:str(v) for k,v in models.items()},env=r.environment(OUT),inputs=r.inputs(),
                pilots=[[k,'founder',BASE+500000+i*1000] for i,k in enumerate(models)],
                files={f.name:h.sha(f) for f in (Path(__file__),HERE/'QUALIFY.md',Path(s.__file__),
                       Path(o.__file__),Path(s.b.__file__),Path(o.t.__file__))})


def contrast(x,y):
    by_map = defaultdict(list)
    for a,b in zip(x,y,strict=True):
        need(all(a[k]==b[k] for k in ('map','kits','side','seed','b')),'pair')
        by_map[a['map']].append(100*(p.teacher.POINTS[a['outcome']]-p.teacher.POINTS[b['outcome']]))
    d = mean(z for v in by_map.values() for z in v)
    centered = [sum(z-d for z in v) for v in by_map.values()]
    return [d,1.96*stdev(centered)*len(centered)**.5/len(x)]


def score(data):
    groups = defaultdict(lambda:defaultdict(list))
    for (t,m,v,block),rows in data.items():
        for x in rows:
            key = 'specialist' if m in TARGET else m
            labels = [t,t+'/'+v]
            if t in TARGET:
                labels += ['combined',t+('/counter' if x['pair']<31 else '/random'),t+'/'+str(x['a_kit'])]
            for label in labels:
                groups[label][key].append(x)
    result = {}
    for label,cell in groups.items():
        result[label] = {k:dict(p.teacher.summarize(x),minus_pp={ref:contrast(x,cell[ref]) for ref in SHARED})
                         for k,x in cell.items()}
    for name in TARGET:
        need(result[name]['specialist']['games']==1488 and result[name+'/random']['specialist']['games']==1116,
             'target coverage')
    return result


def read(plan):
    need(plan==h.read(OUT/'plan.json')==freeze(plan['ks'],plan['kc']),'drift')
    rec = h.read(OUT/'receipt.json')
    need(rec['pin']==digest(plan),'pin')
    for (m,v,seed),item in zip(plan['pilots'],rec['parity'],strict=True):
        gate.validate(item,plan['models'][m],plan['models'][v],seed)
    models = paths(plan['ks'])
    data,hashes = {},{}
    for name,t,m,v,kw in scenarios():
        path = OUT/(name+'.jsonl')
        r.read_batch(path,kw,models[m],models[v])
        raw = path.read_bytes()
        rows = p.validated(raw,models[m],models[v],kw)
        data[t,m,v,kw['seed_base']] = rows
        hashes[name] = p.teacher.receipt(raw,rows)
    need(len(data)==len(hashes)==66 and hashes==rec['games'] and
         set(hashes)=={x.stem for x in OUT.glob('*.jsonl')},'coverage')
    return score(data)


if __name__=='__main__':
    if sys.argv[1:]==['design']:
        print(digest(design()))
        sys.exit()
    plan = freeze(sys.argv[2],TRAIN)
    pin = digest(plan)
    with patch.multiple(s,OUT=OUT,paths=paths,scenarios=scenarios,freeze=freeze,read=read):
        need(s.launch.__globals__['read'] is read and s.freeze is freeze,'bindings')
        if sys.argv[1]=='check':
            for k,path in paths(plan['ks']).items():
                s.load(k,path,'cpu')
            print(pin)
        elif sys.argv[1:]==['launch',plan['ks'],pin]:
            s.launch(plan)
        else:
            need(sys.argv[1:]==['verify',plan['ks'],pin,h.sha(OUT/'receipt.json')],'seal')
            need(read(plan)==h.read(OUT/'score.json'),'result')
            print(h.sha(OUT/'score.json'))
