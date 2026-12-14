"""KC04. Four equally weighted screens of consolidation vs further training."""
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from unittest.mock import patch
import sys

import merge as m
from merge import r,b,h,p,gpu,gate,digest,need,A

HERE = Path(__file__).resolve().parent
OUT = A/'kc04'
PILOTS = ('base','prior','oldmean','ordinary','mean','new')
TRACKS = dict(film='base',brawl='base',rotate='r2',other='k2')
BASE = 617000000
BITS = dict(r2=48,k2=16)


def paths(training):
    return dict(base=p.BASE,prior=m.PRIOR,oldmean=A/'kc01/mean.bin',**m.teachers(training),
                mean=m.OUT/'mean.bin',new=m.NEW,k2=h.OPP['k2'],r2=h.OPP['r2'])


def scenarios():
    for i,(track,rival) in enumerate(TRACKS.items()):
        base = BASE+1000*i
        rng = h.np.random.default_rng(base)
        right = rng.choice(p.teacher.POOL,(124,3)).tolist()
        if track=='film':
            left = r.FILM*62
            right[:62] = r.COUNTER*31
        elif track=='brawl':
            left = r.BRAWL*31
        elif track=='rotate':
            kits = r.FILM*31+(r.BRAWL*16)[:62]
            left = [k[1:]+k[:1] if (j//(2 if j<62 else 4))%2 else k[2:]+k[:2]
                    for j,k in enumerate(kits)]
        else:
            left = []
            while len(left)<124:
                x = rng.choice(p.teacher.POOL,3).tolist()
                if sorted(x) not in [sorted(kit) for kit in r.FILM+r.BRAWL]:
                    left.append(x)
        opts = dict(h.settings('random',base),pairs=124,n_slots=248,swap_kits=False,
                    a_kits=left,b_kits=right)
        for a in PILOTS+((track,) if track in ('film','brawl') else ()):
            yield f'{track}_{a}',track,a,rival,opts


def freeze(training,seal):
    study = m.spec(training)
    m.verify(study,seal)
    models = paths(training)
    tasks = []
    for name,t,a,rival,kw in scenarios():
        def info(key):
            return dict(kind='model',ablate=BITS.get(key,112),actflags=0)
        _,tasks_c = gpu.build_schedule(pa=info(a),pb=info(rival),
            **{k:v for k,v in kw.items() if k not in ('n_slots','n_threads','temp_a','temp_b','use_bf16')})
        tasks.append([name,t,a,rival,kw,r.sha256(bytes(tasks_c)).hexdigest()])
    pilots = [[a,'base',BASE+500000+1000*i] for i,a in enumerate(models)]
    return dict(ks=training,kc=seal,tasks=tasks,models={k:h.identify(v) for k,v in models.items()},
                paths={k:str(v) for k,v in models.items()},env=r.environment(OUT),pilots=pilots,
                files={f.name:h.sha(f) for f in (Path(__file__),HERE/'SCREEN.md')})


def summarize(rows):
    scores = {}
    points = p.teacher.POINTS
    for t in [*TRACKS,'pooled']:
        cells = rows[t] if t!='pooled' else {a:sum((rows[k][a] for k in TRACKS),[]) for a in PILOTS}
        scores[t] = {}
        for name,group in cells.items():
            scores[t][name] = result = p.teacher.summarize(group)
            result['deltas'] = {}
            for ref in PILOTS:
                by_map = defaultdict(list)
                for x,y in zip(group,cells[ref],strict=True):
                    need(all(x[k]==y[k] for k in ('map','seed','side','kits','b')),'unpaired')
                    by_map[x['map']].append(100*(points[x['outcome']]-points[y['outcome']]))
                need(len(by_map)==124 and {len(v) for v in by_map.values()}=={8 if t=='pooled' else 2},'coverage')
                delta = list(map(mean,by_map.values()))
                result['deltas'][ref] = [mean(delta),1.96*stdev(delta)/124**.5]
            if t in ('film','brawl'):
                result['kits'] = {str(kit):p.teacher.summarize([x for x in group if x['a_kit']==kit])
                                  for kit in (r.FILM if t=='film' else r.BRAWL)}
    return scores


def read(plan):
    need(h.read(OUT/'plan.json')==plan==freeze(plan['ks'],plan['kc']),'plan drift')
    receipt = h.read(OUT/'receipt.json')
    need(receipt['pin']==digest(plan),'pin')
    for (a,c,seed),rec in zip(plan['pilots'],receipt['parity'],strict=True):
        gate.validate(rec,plan['models'][a],plan['models'][c],seed)
    actors = paths(plan['ks'])
    groups = defaultdict(dict)
    hashes = {}
    for name,t,a,c,kw in scenarios():
        path = OUT/(name+'.jsonl')
        r.read_batch(path,kw,actors[a],actors[c])
        raw = path.read_bytes()
        rows = p.validated(raw,actors[a],actors[c],kw)
        hashes[name] = p.teacher.receipt(raw,rows)
        groups[t][a] = rows
    need(hashes==receipt['games'] and len(hashes)==26,'coverage')
    return summarize(groups)


def load(k,path,device):
    actor = gate.load(gpu,path,device=device)
    need(actor['ablate']==BITS.get(k,112) and actor['actflags']==0,'writer or head')
    return actor


def launch(plan):
    guard = r.guard
    with patch.object(r,'guard',lambda out:b.wait_guard(guard,out)), r.device(OUT):
        need(plan==freeze(plan['ks'],plan['kc']),'input drift')
        h.save(OUT/'plan.json',plan)
        models = paths(plan['ks'])
        actors = {k:load(k,v,'cuda') for k,v in models.items()}
        parity = []
        for a,c,seed in plan['pilots']:
            r.guard(OUT)
            parity.append(gate.preflight(h,actors[a],actors[c],seed))
        games = {}
        for name,t,a,c,kw in scenarios():
            r.guard(OUT)
            path = OUT/(name+'.jsonl')
            result = gpu.evaluate_matchup(str(models[a]),str(models[c]),pa_loaded=actors[a],
                pb_loaded=actors[c],games_out=path,**kw)
            raw = path.read_bytes()
            rec = p.teacher.receipt(raw,p.validated(raw,models[a],models[c],kw))
            need(all(result[x]==v for x,v in rec.items() if x!='sha256'),'batch')
            games[name] = rec
            print(name,'complete')
        h.save(OUT/'receipt.json',dict(pin=digest(plan),parity=parity,games=games))
        h.save(OUT/'score.json',read(plan))


if __name__=='__main__':
    plan = freeze(sys.argv[2],sys.argv[3])
    if sys.argv[1]=='check':
        for k,path in paths(plan['ks']).items():
            load(k,path,'cpu')
        print(digest(plan))
    elif sys.argv[1]=='launch':
        need(sys.argv[4]==digest(plan),'pin')
        launch(plan)
    else:
        need(sys.argv[1:] == ['verify',plan['ks'],plan['kc'],digest(plan),h.sha(OUT/'receipt.json')],'pin')
        need(read(plan)==h.read(OUT/'score.json'),'scoring')
        print(h.sha(OUT/'score.json'))
