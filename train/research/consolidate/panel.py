"""KC01 full games. CPU check, one locked panel, then replay the score from raw rows."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev

import run as r
from run import A, OUT, h, p, gate, gpu, need, digest

DEST = OUT/'panel'
PATHS = dict(r.MODELS, student=OUT/f'round{r.ROUNDS}.bin', mean=OUT/'mean.bin', k2=h.OPP['k2'])
TRACKS = ('brawl','film','other')
PILOTS = ('parent','mean','student')
BASE = 612000000


def batches():
    for j in range(2):
        for i,k in enumerate(TRACKS):
            base = BASE+1000*(3*j+i)
            rng = h.np.random.default_rng(base)
            right = rng.choice(p.teacher.POOL,(124,3)).tolist()
            if k=='other':
                left = []
                while len(left)<124:
                    x = rng.choice(p.teacher.POOL,3).tolist()
                    if x not in r.FILM+r.BRAWL:
                        left.append(x)
            elif k=='film':
                left = r.FILM*62
                # Half observed counters, half independent triples per pilot kit.
                right[:62] = r.COUNTER*31
            else:
                left = r.BRAWL*31
            kw = dict(h.settings('random',base),pairs=124,n_slots=248,swap_kits=False,
                      a_kits=left,b_kits=right)
            for name in PILOTS+(() if k=='other' else (k,)):
                yield f'{k}_{j}_{name}',k,name,'k2' if k=='other' else 'parent',kw


def pilots():
    for i,k in enumerate(PATHS):
        yield k,'k2' if k in PILOTS else 'parent',BASE+100000+1000*i


def freeze(seal):
    training = r.verify(r.spec(False),OUT,seal)
    models = {k:h.identify(path) for k,path in PATHS.items()}
    need(training['rounds'][-1]['weights']==models['student'],'student')
    tasks = []
    for name,k,a,b,kw in batches():
        pair = [dict(kind='model',ablate=16 if role=='k2' else 112,actflags=0) for role in (a,b)]
        rows,c = gpu.build_schedule(pa=pair[0],pb=pair[1],**{x:v for x,v in kw.items()
            if x not in ('n_slots','n_threads','temp_a','temp_b','use_bf16')})
        tasks.append([name,k,a,b,kw,digest(rows),r.sha256(bytes(c)).hexdigest()])
    return dict(train=seal,models=models,tasks=tasks,env=r.environment(DEST),parity=list(map(list,pilots())),
                sources={f.name:h.sha(f) for f in (Path(__file__),r.HERE/'PANEL.md')})


def delta(rows,base):
    per_map = defaultdict(list)
    early = []
    for x,y in zip(rows,base,strict=True):
        need(all(x[key]==y[key] for key in ('map','seed','side','kits','b')), 'pair mismatch')
        def points(z):
            return p.teacher.POINTS[z['outcome']]-.5
        per_map[x['map']].append(points(x)-points(y))
        early.append(points(x)*(x['ticks']<=600)-points(y)*(y['ticks']<=600))
    need(len(per_map)==124 and {len(v) for v in per_map.values()}=={4},'map weights')
    diffs = list(map(mean,per_map.values()))
    return dict(pp=100*mean(diffs),half95=196*stdev(diffs)/124**.5,early_pp=100*mean(early))


def score(data):
    result = {}
    for k in TRACKS:
        group = data[k]
        result[k] = {}
        for name,rows in group.items():
            rec = p.teacher.summarize(rows)
            rec['vs_parent'] = delta(rows,group['parent'])
            if name=='student':
                rec['vs_mean'] = delta(rows,group['mean'])
                if k!='other':
                    rec['vs_teacher'] = delta(rows,group[k])
            if k!='other':
                for kit in (r.FILM if k=='film' else r.BRAWL):
                    rec[str(kit)] = p.teacher.summarize([x for x in rows if x['a_kit']==kit])
            if k=='film':
                for label,counter in [('counter',True),('random',False)]:
                    rec[label] = p.teacher.summarize([x for x in rows if (x['pair']<62)==counter])
            result[k][name] = rec
    return result


def replay(plan):
    need(h.read(DEST/'plan.json')==plan==freeze(plan['train']), 'input drift')
    receipt = h.read(DEST/'receipt.json')
    need(receipt['pin']==digest(plan), 'receipt pin')
    for (a,b,seed),rec in zip(pilots(),receipt['parity'],strict=True):
        gate.validate(rec,plan['models'][a],plan['models'][b],seed)
    data = defaultdict(lambda:defaultdict(list))
    expected = {}
    for name,k,a,b,kw in batches():
        path = DEST/(name+'.jsonl')
        r.read_batch(path,kw,PATHS[a],PATHS[b])
        raw = path.read_bytes()
        rows = p.validated(raw,PATHS[a],PATHS[b],kw)
        expected[name] = p.teacher.receipt(raw,rows)
        data[k][a].extend(rows)
    need(expected==receipt['batches'] and len(expected)==22,'receipts')
    return score(data)


def launch(plan):
    with r.device(DEST):
        need(freeze(plan['train'])==plan, 'input drift')
        h.save(DEST/'plan.json',plan)
        actors = {k:gate.load(gpu,path) for k,path in PATHS.items()}
        for k,a in actors.items():
            need(a['ablate']==(16 if k=='k2' else 112) and a['actflags']==0, 'head')
        parity = []
        for a,b,seed in pilots():
            r.guard(DEST)
            parity.append(gate.preflight(h,actors[a],actors[b],seed))
        records = {}
        for name,k,a,b,kw in batches():
            r.guard(DEST)
            path = DEST/(name+'.jsonl')
            result = gpu.evaluate_matchup(str(PATHS[a]),str(PATHS[b]),pa_loaded=actors[a],
                                          pb_loaded=actors[b],games_out=path,**kw)
            raw = path.read_bytes()
            rows = p.validated(raw,PATHS[a],PATHS[b],kw)
            receipt = p.teacher.receipt(raw,rows)
            need(all(result[x]==v for x,v in receipt.items() if x!='sha256'),'batch')
            records[name] = receipt
            print(name,'complete')
        h.save(DEST/'receipt.json',dict(pin=digest(plan),parity=parity,batches=records))
        h.save(DEST/'score.json',replay(plan))


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode',choices=('check','launch','verify'))
    ap.add_argument('--train',required=True)
    ap.add_argument('--pin')
    ap.add_argument('--receipt')
    args = ap.parse_args()
    plan = freeze(args.train)
    if args.mode=='check':
        for k,path in PATHS.items():
            a = gate.load(gpu,path,device='cpu')
            need(a['ablate']==(16 if k=='k2' else 112) and a['actflags']==0,'model '+k)
        print(digest(plan))
    else:
        need(digest(plan)==args.pin,'pin')
        if args.mode=='launch':
            launch(plan)
        else:
            need(h.sha(DEST/'receipt.json')==args.receipt,'receipt')
            scores = replay(plan)
            need(scores==h.read(DEST/'score.json'),'score')
            print(h.sha(DEST/'score.json'))
