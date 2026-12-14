"""KC05. Reuse the complete broad cohort and alternate individual teachers."""
from pathlib import Path
import sys
from unittest.mock import patch

from merge import b,r,h,p,need,digest,A,torch,gate,gpu

HERE = Path(__file__).resolve().parent
OUT = A/'kc05'
ENDPOINTS = HERE.parent/'br_oracle/endpoints.json'
G = ('27579','30381','30518','38067','38683','38969')
R = ('r12881','r13137')
N = 18
BASE = 620000000
ROUTES = dict(brawl=slice(0,64),film=slice(64,128),parent=slice(128,248))
STUDENT = OUT/f'round{N}.bin'


def paths():
    return {**{k:A/f'br01/broad_{k}/train/checkpoints/policy-491520000.bin' for k in G},
            **{k:p.endpoint(k,0) for k in R},'film':r.MODELS['film'],'base':p.BASE}


def batch(i):
    base = BASE+i*1000
    rng = h.np.random.default_rng(base)
    kits = r.BRAWL+r.FILM
    left = r.BRAWL*8+r.FILM*16
    for j,kit in enumerate(kits*4):
        q = 1+(i+j//6)%2
        left.append(kit[q:]+kit[:q])
    while len(left)<124:
        x = rng.choice(p.teacher.POOL,3).tolist()
        if sorted(x) not in [sorted(k) for k in kits]:
            left.append(x)
    right = rng.choice(p.teacher.POOL,(124,3)).tolist()
    right[32:40] = r.COUNTER*4
    return dict(h.settings('random',base),pairs=124,n_slots=248,swap_kits=False,
                a_kits=left,b_kits=right,maps=sorted(h.TRAIN),max_ticks=1024 if i%3==2 else 640)


def spec():
    need(h.sha(ENDPOINTS)=='d013c70273bd0d828cbc7c46d39dd38d32e9f42843301a6f6aa0914873460806','BR01')
    ids = {k:h.identify(v) for k,v in paths().items()}
    need({k:ids[k] for k in G}==h.read(ENDPOINTS),'broad')
    dc = h.read(A/'dc01/panel/plan.json')
    need(dc['pin']=='4b14178b59b984a84c7e7dc200f06f3b1ef3261a70ed8357683a3ca3f75ce6a1','DC01')
    for k in R+('base',):
        need(ids[k]==[dc['models'][k][x] for x in ('sha256','metadata_sha256')],'response')
    need(ids['film']==r.spec(False)['models']['film'],'film')
    tasks = [batch(i) for i in range(N)]
    for kw in tasks:
        for j,row in enumerate(h.schedule(kw)):
            x = row['a_kit']
            need((x in r.BRAWL)==(j<64) and (x in r.FILM)==(64<=j<128),'route')
            need((sorted(x) in [sorted(y) for y in r.BRAWL+r.FILM])==(j<176),'breadth')
    return dict(models=ids,inputs=r.inputs(),env=r.environment(OUT),tasks=tasks,
                sources={f.name:h.sha(f) for f in (Path(__file__),HERE/'ANCHOR.md',Path(b.__file__),HERE/'merge.py')},
                torch=str(torch.__version__),numpy=h.np.__version__)


def start(models):
    def average(keys):
        return torch.stack([models[k].flat for k in keys]).mean(0)
    broad = average(G)
    return broad,.5*broad+.25*average(R)+.25*models['film'].flat


def run(plan):
    pin = digest(plan)
    actors = {k:r.load(v) for k,v in paths().items()}
    policies = {k:a['actor'].policy for k,a in actors.items()}
    shape = policies['base'].shape
    def make(flat):
        return r.d.v4.PolicyV4(flat,512,1,4,1,**shape)
    broad,initial = start(policies)
    r.save(OUT/'broad.bin',make(broad),0,pin,'BR01 mean')
    pilot = r.save(OUT/'blend.bin',make(initial),0,pin,'KC05 initial blend')
    flat = torch.nn.Parameter(initial.clone())
    opt = torch.optim.Adam([flat],lr=8e-6)
    rng = torch.Generator().manual_seed(620931)
    steps,log = 0,[]
    for i,kw in enumerate(plan['tasks']):
        r.guard(OUT)
        path = OUT/f'round{i+1}.jsonl'
        data = r.collect(kw,pilot,actors['base'],path)
        ids = dict(brawl=R[i%2],film='film',parent=G[i%6])
        with patch.object(r,'SLICES',ROUTES):
            target = r.teach(data,{k:policies[v] for k,v in ids.items()})
        steps += int(data[2].sum())
        for _ in range(2):
            r.d.pass_once(make(flat),opt,data,target,torch.randperm(248,generator=rng).cuda())
        del data,target
        dest = OUT/f'round{i+1}.bin'
        pilot = r.save(dest,make(flat.detach()),steps,pin,'KC05 rotating teachers')
        log.append(dict(steps=steps,teachers=ids,weights=h.identify(dest),raw=h.sha(path)))
        print('completed',i+1,steps)
    need(plan==spec()==h.read(OUT/'plan.json'),'drift')
    h.save(OUT/'complete.json',dict(pin=pin,rounds=log,broad=h.identify(OUT/'broad.bin'),
                                    blend=h.identify(OUT/'blend.bin')))


def verify(plan,seal):
    rec = h.read(OUT/'complete.json')
    need(h.sha(OUT/'complete.json')==seal and plan==h.read(OUT/'plan.json') and
         rec['pin']==digest(plan),'receipt')
    np = h.np
    data = {k:np.fromfile(v,np.float32).astype(float) for k,v in paths().items()}
    broad = sum(data[k] for k in G)/6
    blend = broad/2+(data[R[0]]+data[R[1]])/8+data['film']/4
    for k,expected in [('broad',broad),('blend',blend)]:
        dest = OUT/(k+'.bin')
        need(h.identify(dest)==rec[k],'initial')
        np.testing.assert_allclose(np.fromfile(dest,np.float32),expected,atol=2e-7,rtol=1e-6)
    pilot,steps = OUT/'blend.bin',0
    for i,(kw,line) in enumerate(zip(plan['tasks'],rec['rounds'],strict=True)):
        path = OUT/f'round{i+1}.jsonl'
        steps += sum(r.read_batch(path,kw,pilot,p.BASE))
        pilot = OUT/f'round{i+1}.bin'
        meta = h.read(Path(str(pilot)+'.json'))
        need(meta['learner_steps']==steps and meta['config']['study']==digest(plan) and
             line==dict(steps=steps,weights=h.identify(pilot),raw=h.sha(path),
                        teachers=dict(brawl=R[i%2],film='film',parent=G[i%6])),'round')
    return rec


if __name__=='__main__':
    plan = spec()
    pin = digest(plan)
    if sys.argv[1:]==['check']:
        models = {k:gate.load(gpu,v,device='cpu') for k,v in paths().items()}
        for model in models.values():
            q = model['actor'].policy
            need(model['actflags']==0 and model['ablate']==112 and q.shape==models['base']['actor'].policy.shape
                 and (q.num_layers,q.hidden,q.aim_ar,q.aim_fourier)==(1,512,1,4),'architecture')
        print(pin)
    elif sys.argv[1:]==['launch',pin]:
        guard = r.guard
        with patch.object(r,'guard',lambda out:b.wait_guard(guard,out)), r.device(OUT):
            need(spec()==plan,'plan')
            h.save(OUT/'plan.json',plan)
            run(plan)
    else:
        need(sys.argv[1:3]==['verify',pin] and len(sys.argv)==4,'pin')
        print(verify(plan,sys.argv[3])['rounds'][-1])
