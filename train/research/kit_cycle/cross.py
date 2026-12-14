"""KC06. Separate slot transposition from opponent changes."""
from collections import defaultdict
from pathlib import Path
from statistics import mean,stdev
from unittest.mock import patch
import sys

import anchor as a
import screen as s
from anchor import r,b,h,p,gpu,gate,need,digest,A

OUT = A/'kc06'
HERE = Path(__file__).resolve().parent
PILOTS = ('base','ordinary','prior','g','broad','blend','new')
RIVALS = ('dc','r2')
TRACKS = ('exact','swap','other')
BASE = 621000000
TRAIN = 'c4f34418bd8c95ede4e2bcc1f5c671f27abcc13524b00dda37e3038d345efa7f'
PREVIOUS = 'ea448870ae20483ede9d4117b81670a03a857e2d5a1f438f40de16534a73022d'


def paths(training):
    need(training==TRAIN,'KS02')
    return dict(base=p.BASE,ordinary=s.m.teachers(TRAIN)['ordinary'],prior=s.m.NEW,g=a.paths()[a.G[0]],
                broad=a.OUT/'broad.bin',blend=a.OUT/'blend.bin',new=a.STUDENT,
                dc=A/'dc01/broad_12881/train/checkpoints/policy-491520000.bin',r2=h.OPP['r2'])


def scenarios():
    for n,rival in enumerate(RIVALS):
        for track in TRACKS:
            seed = BASE+1000*(2*n+int(track=='other'))
            rng = h.np.random.default_rng(seed)
            right = rng.choice(p.teacher.POOL,(124,3)).tolist()
            left = []
            if track=='other':
                while len(left)<124:
                    kit = rng.choice(p.teacher.POOL,3).tolist()
                    if sorted(kit) not in [sorted(k) for k in r.FILM+r.BRAWL]:
                        left.append(kit)
            else:
                for j in range(124):
                    kits = r.FILM if j<62 else r.BRAWL
                    i = j if j<62 else j-62
                    row = kits[i%len(kits)].copy()
                    if track=='swap':
                        x = (i//len(kits)+n)%3
                        y = (x+1)%3
                        row[x],row[y] = row[y],row[x]
                    left.append(row)
            opts = dict(h.settings('random',seed),pairs=124,n_slots=248,swap_kits=False,
                        a_kits=left,b_kits=right)
            for model in PILOTS:
                yield f'{rival}_{track}_{model}',track,model,rival,opts


def freeze(training,seal):
    study = a.spec()
    a.verify(study,seal)
    s.m.verify(s.m.spec(training),PREVIOUS)
    models = paths(training)
    ids = {k:h.identify(v) for k,v in models.items()}
    need(ids['dc'][0]=='591ea901d70bfb0120737d22cdd45093d7754329a025a390cba006b01bc0b7f8','DC01')
    tasks = []
    for name,t,m,v,kw in scenarios():
        def actor(k):
            return dict(kind='model',ablate=s.BITS.get(k,112),actflags=0)
        _,table = gpu.build_schedule(pa=actor(m),pb=actor(v),**{k:z for k,z in kw.items()
            if k not in ('n_slots','n_threads','temp_a','temp_b','use_bf16')})
        tasks.append([name,t,m,v,kw,r.sha256(bytes(table)).hexdigest()])
    pilots = [[k,'dc',BASE+500000+1000*i] for i,k in enumerate(models)]
    return dict(ks=training,kc=seal,tasks=tasks,models=ids,paths={k:str(v) for k,v in models.items()},
                env=r.environment(OUT),pilots=pilots,files={z.name:h.sha(z) for z in
                (Path(__file__),HERE/'CROSS.md',Path(s.__file__),Path(a.__file__))})


def describe(x):
    need(len(x)==124,'maps')
    return [mean(x),1.96*stdev(x)/124**.5]


def score(data):
    groups = defaultdict(lambda:defaultdict(list))
    for (v,t,m),rows in data.items():
        for x in rows:
            labels = [v,t,'pooled',v+'_'+t]
            if t!='other':
                labels.append(t+('_film' if x['pair']<62 else '_brawl'))
            for label in labels:
                groups[label][m].append(x)
    results = {}
    effects = {}
    for label,models in groups.items():
        details = results[label] = {}
        for model in PILOTS:
            rows = models[model]
            report = details[model] = p.teacher.summarize(rows)
            if label in ('exact_film','swap_film','exact_brawl','swap_brawl'):
                continue
            by_map = defaultdict(list)
            for x,y in zip(rows,models['new'],strict=True):
                need(all(x[k]==y[k] for k in ('map','seed','side','kits','b')),'pair')
                by_map[x['map']].append(100*(p.teacher.POINTS[y['outcome']]-p.teacher.POINTS[x['outcome']]))
            need(len({len(v) for v in by_map.values()})==1,'balance')
            report['student_minus_this_pp'] = describe(list(map(mean,by_map.values())))
    for m in PILOTS:
        diff = defaultdict(list)
        for x,y in zip(groups['exact'][m],groups['swap'][m],strict=True):
            need(all(x[k]==y[k] for k in ('map','seed','side','b')) and sorted(x['a_kit'])==sorted(y['a_kit'])
                 and sum(a!=b for a,b in zip(x['a_kit'],y['a_kit']))==2,'swap')
            diff[x['map']].append(100*(p.teacher.POINTS[y['outcome']]-p.teacher.POINTS[x['outcome']]))
        effects[m] = [mean(diff[k]) for k in range(124)]
    return dict(groups=results,swap_minus_exact_pp={k:describe(v) for k,v in effects.items()},
                relative_swap_pp={k:describe([a-b for a,b in zip(effects['new'],v)]) for k,v in effects.items()})


def read(plan):
    need(plan==h.read(OUT/'plan.json')==freeze(plan['ks'],plan['kc']),'plan drift')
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
        rows = data[v,t,m] = p.validated(raw,models[m],models[v],kw)
        hashes[name] = p.teacher.receipt(raw,rows)
    need(len(data)==len(hashes)==42 and hashes==rec['games'] and
         set(hashes)=={z.stem for z in OUT.glob('*.jsonl')},'coverage')
    return score(data)


if __name__=='__main__':
    plan = freeze(TRAIN,sys.argv[2])
    pin = digest(plan)
    with patch.multiple(s,OUT=OUT,paths=paths,scenarios=scenarios,freeze=freeze,read=read):
        need(s.launch.__globals__['read'] is read and s.freeze is freeze,'bindings')
        if sys.argv[1]=='check':
            for k,path in paths(TRAIN).items():
                s.load(k,path,'cpu')
            print(pin)
        elif sys.argv[1:]==['launch',plan['kc'],pin]:
            s.launch(plan)
        else:
            need(sys.argv[1:]==['verify',plan['kc'],pin,h.sha(OUT/'receipt.json')],'seal')
            need(read(plan)==h.read(OUT/'score.json'),'result')
            print(h.sha(OUT/'score.json'))
