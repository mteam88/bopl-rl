"""KC03. A second consolidation initialized at the midpoint of two descendants."""
from pathlib import Path
from unittest.mock import patch
import sys

import branch as b
from branch import r, h, p, gpu, gate, digest, need, A, torch

HERE = Path(__file__).resolve().parent
OUT = A/'kc03'
KS = A/'ks02'
PRIOR = A/'kc01/round10.bin'
START = 'd9729c54aee3f7c9d8bb8946adb536f641775a6bdf7fd5954a3d752a20194719'
ROUNDS = 12
NEW = OUT/f'round{ROUNDS}.bin'


def teachers(seal):
    records = h.read(KS/'complete.json')
    need(h.sha(KS/'complete.json')==seal and records['allocation']==h.sha(KS/'plan.json'),'training seal')
    result = {}
    for k in ('film','brawl','ordinary'):
        path = KS/k/'receipt.json'
        record = h.read(path)
        need(record['pin']==START and records['records'][k]==h.sha(path),'training receipt')
        need(record['initial']['sha256']==h.sha(PRIOR),'parent')
        model = Path(record['path'])
        need(h.identify(model)==[record['endpoint'][x] for x in ('sha256','metadata_sha256')],'teacher')
        result[k] = model
    return result


def spec(seal):
    models = teachers(seal)
    models.pop('ordinary')
    models['parent'] = PRIOR
    tasks = [r.batch(616000000+i*1000,256 if i%3==2 else 144) for i in range(ROUNDS+1)]
    return dict(models={k:h.identify(v) for k,v in models.items()},ks02=seal,env=r.environment(OUT),
                inputs=r.inputs(),sources={f.name:h.sha(f) for f in
                    (HERE/'branch.py',HERE/'merge.py',HERE/'MERGE.md')},
                torch=str(torch.__version__),numpy=h.np.__version__,tasks=tasks)


def run(plan):
    pin = digest(plan)
    seal = plan['ks02']
    models = teachers(seal)
    models.pop('ordinary')
    actors = {k:r.load(v) for k,v in dict(models,parent=PRIOR).items()}
    policies = {k:a['actor'].policy for k,a in actors.items()}
    initial = policies['parent']
    need(all(q.shape==initial.shape and (q.num_layers,q.hidden,q.aim_ar,q.aim_fourier)==(1,512,1,4)
             for q in policies.values()),'architecture')
    def make(flat):
        return r.d.v4.PolicyV4(flat,512,1,4,1,**initial.shape)
    mean = make((policies['brawl'].flat+policies['film'].flat)*.5)
    pilot = r.save(OUT/'mean.bin',mean,0,pin,'KS02 midpoint')
    flat = torch.nn.Parameter(mean.flat.clone())
    opt = torch.optim.Adam([flat],lr=8e-6)
    rng = torch.Generator().manual_seed(616931)
    steps = 0
    log = []
    for i,kw in enumerate(plan['tasks'][:-1],1):
        r.guard(OUT)
        path = OUT/f'round{i}.jsonl'
        data = r.collect(kw,pilot,actors['parent'],path)
        steps += int(data[2].sum())
        target = r.teach(data,policies)
        # Give extra weight to legal ability requests, including chords.
        btn = target[:,:,144:160].masked_fill(~data[1][:,:,256:272],-1e30).softmax(-1)
        weight = data[2].float()*(1+2*btn[:,:,2:].sum(-1))
        for _ in range(2):
            r.d.pass_once(make(flat),opt,(*data[:2],weight),target,torch.randperm(248,generator=rng).cuda())
        del data, target, btn, weight
        dest = OUT/f'round{i}.bin'
        pilot = r.save(dest,make(flat.detach()),steps,pin,'KC03 ability-weighted KL')
        log.append(dict(steps=steps,weights=h.identify(dest),raw=h.sha(path)))
        print('completed',i,steps)
    r.guard(OUT)
    check = OUT/'probe.jsonl'
    data = r.collect(plan['tasks'][-1],pilot,actors['parent'],check)
    kl = r.diagnostic(data,r.teach(data,policies),dict(prior=initial,mean=mean,student=pilot['actor'].policy))
    need(spec(seal)==plan==h.read(OUT/'plan.json'),'input drift')
    h.save(OUT/'complete.json',dict(pin=pin,rounds=log,mean=h.identify(OUT/'mean.bin'),probe=h.sha(check),kl=kl))


def verify(plan,seal):
    # The pilot starts at the mean. The opponent is the prior throughout.
    record = h.read(OUT/'complete.json')
    need(h.sha(OUT/'complete.json')==seal and h.read(OUT/'plan.json')==plan and
         record['pin']==digest(plan) and record['mean']==h.identify(OUT/'mean.bin'),'receipt')
    pilot = OUT/'mean.bin'
    steps = 0
    for i,(kw,line) in enumerate(zip(plan['tasks'][:-1],record['rounds'],strict=True),1):
        path = OUT/f'round{i}.jsonl'
        steps += sum(r.read_batch(path,kw,pilot,PRIOR))
        pilot = OUT/f'round{i}.bin'
        meta = h.read(Path(str(pilot)+'.json'))
        need(line==dict(steps=steps,weights=h.identify(pilot),raw=h.sha(path)) and
             meta['learner_steps']==steps and meta['config']['study']==digest(plan),'round')
    counts = r.read_batch(OUT/'probe.jsonl',plan['tasks'][-1],pilot,PRIOR)
    need(record['probe']==h.sha(OUT/'probe.jsonl') and all(report[k]['n']==sum(counts[sl])
         for report in record['kl'].values() for k,sl in r.SLICES.items()),'probe')
    return record
if __name__=='__main__':
    plan = spec(sys.argv[2])
    pin = digest(plan)
    if sys.argv[1]=='check':
        print(pin)
    elif sys.argv[1]=='launch':
        need(sys.argv[3]==pin,'pin')
        guard = r.guard
        with patch.object(r,'guard',lambda out:b.wait_guard(guard,out)), r.device(OUT):
            need(spec(sys.argv[2])==plan,'inputs')
            h.save(OUT/'plan.json',plan)
            run(plan)
    else:
        need(sys.argv[1]=='verify' and sys.argv[3]==pin,'pin')
        print(verify(plan,sys.argv[4])['kl'])
