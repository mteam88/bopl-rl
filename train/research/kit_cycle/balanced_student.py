"""KC07. One student after externally verified KQ01 nominations."""
from itertools import permutations
from pathlib import Path
import sys
from unittest.mock import patch

import balance
import check_qualify as oracle
import qualify as q
from merge import b, r, h, p, need, digest, A, torch, gate, gpu

HERE = Path(__file__).resolve().parent
OUT = A/'kc07'
N = 18
BASE = 623000000


def batch(i):
    base = BASE+1000*i
    rng = h.np.random.default_rng(base)
    left,right = [],[]
    for kit,counter in zip(r.FILM,r.COUNTER,strict=True):
        orders = list(permutations(kit))
        for j in range(32):
            left.append(list(orders[(32*i+j)%6]))
            right.append(counter if j<8 else rng.choice(p.teacher.POOL,3).tolist())
    while len(left)<124:
        row = rng.choice(p.teacher.POOL,3).tolist()
        if all(sorted(row)!=sorted(k) for k in r.FILM):
            left.append(row)
            right.append(rng.choice(p.teacher.POOL,3).tolist())
    return dict(h.settings('random',base),pairs=124,n_slots=248,swap_kits=False,
                a_kits=left,b_kits=right,maps=sorted(h.TRAIN),max_ticks=2560 if i%3==2 else 640)


def routes(report):
    ids = {}
    for family in oracle.KITS:
        key = oracle.nominate(report,family)
        ids[family] = family if key=='specialist' else (key or 'founder')
    need(set(ids.values())!={'founder'},'no teacher')
    return dict(ids,rehearsal='founder')


def spec(seal):
    need(__debug__ and not (HERE/'PAUSE').exists(),'paused')
    need(h.sha(q.OUT/'receipt.json')==seal,'panel receipt')
    plan = q.freeze(oracle.T,q.TRAIN)
    need(digest(plan)==oracle.P and q.read(plan)==h.read(q.OUT/'score.json'),'panel')
    ids = routes(h.read(q.OUT/'score.json'))
    files = [Path(__file__),HERE/'BALANCE.md',Path(balance.__file__),Path(oracle.__file__),
             Path(b.__file__),HERE/'merge.py']
    return dict(receipt=seal,score=h.sha(q.OUT/'score.json'),routes=ids,models=plan['models'],
                sources={f.name:h.sha(f) for f in files},tasks=[batch(i) for i in range(N)],
                inputs=r.inputs(),env=r.environment(OUT),torch=str(torch.__version__),numpy=h.np.__version__)


def paths(plan):
    actors = q.paths(oracle.T)
    return {k:actors[k] for k in dict.fromkeys(plan['routes'].values())}


def run(plan):
    pin = digest(plan)
    actors = {k:r.load(path) for k,path in paths(plan).items()}
    teachers = {key:actors[name]['actor'].policy for key,name in plan['routes'].items()}
    founder = teachers['rehearsal']
    def make(flat):
        return r.d.v4.PolicyV4(flat,512,1,4,1,**founder.shape)
    initial = .5*founder.flat+.25*teachers['roll'].flat+.25*teachers['bow'].flat
    pilot = r.save(OUT/'blend.bin',make(initial),0,pin,'KC07 initial blend')
    flat = torch.nn.Parameter(initial.clone())
    opt = torch.optim.Adam([flat],lr=8e-6)
    rng = torch.Generator().manual_seed(BASE+931)
    log,steps = [],0
    for i,kw in enumerate(plan['tasks'],1):
        need(not (HERE/'PAUSE').exists(),'pause')
        r.guard(OUT)
        path = OUT/f'round{i}.jsonl'
        data = r.collect(kw,pilot,actors['founder'],path)
        lengths = data[2].sum(0).tolist()
        steps += sum(lengths)
        with patch.object(r,'SLICES',dict(balance.layout())):
            targets = r.teach(data,teachers)
        for _ in range(2):
            weights,order = balance.balanced(data[2],rng)
            r.d.pass_once(make(flat),opt,(*data[:2],weights),targets,order)
        del data,targets,weights
        dest = OUT/f'round{i}.bin'
        pilot = r.save(dest,make(flat.detach()),steps,pin,'KC07 kit-balanced KL')
        log.append(dict(steps=steps,counts=balance.counts(lengths),raw=h.sha(path),weights=h.identify(dest)))
        print('completed',i,steps)
    need(plan==h.read(OUT/'plan.json')==spec(plan['receipt']),'drift')
    h.save(OUT/'complete.json',dict(pin=pin,rounds=log,blend=h.identify(OUT/'blend.bin')))


def verify(plan,seal):
    np = h.np
    rec = h.read(OUT/'complete.json')
    pin = digest(plan)
    need(h.sha(OUT/'complete.json')==seal and rec['pin']==pin and h.read(OUT/'plan.json')==plan,'seal')
    actors = paths(plan)
    expected = sum(w*np.fromfile(actors[plan['routes'][k]],np.float32).astype(float)
                   for w,k in zip((.25,.25,.5),balance.GROUPS,strict=True))
    pilot = OUT/'blend.bin'
    need(rec['blend']==h.identify(pilot),'blend')
    np.testing.assert_allclose(np.fromfile(pilot,np.float32),expected,atol=2e-7,rtol=1e-6)
    steps = 0
    for i,(line,kw) in enumerate(zip(rec['rounds'],plan['tasks'],strict=True),1):
        path = OUT/f'round{i}.jsonl'
        lengths = r.read_batch(path,kw,pilot,actors['founder'])
        steps += sum(lengths)
        pilot = OUT/f'round{i}.bin'
        meta = h.read(pilot.with_suffix('.bin.json'))
        need(meta['learner_steps']==steps and meta['config']['study']==pin and
             line==dict(steps=steps,counts=balance.counts(lengths),raw=h.sha(path),
                        weights=h.identify(pilot)),'round')
        need(np.isfinite(np.fromfile(pilot,np.float32)).all(),'nonfinite')
    return rec


if __name__=='__main__':
    plan = spec(sys.argv[2])
    pin = digest(plan)
    if sys.argv[1]=='check':
        actors = {k:gate.load(gpu,v,device='cpu') for k,v in paths(plan).items()}
        for actor in actors.values():
            policy = actor['actor'].policy
            need(actor['ablate']==112 and actor['actflags']==0 and
                 policy.shape==actors['founder']['actor'].policy.shape and
                 (policy.num_layers,policy.hidden,policy.aim_ar,policy.aim_fourier)==(1,512,1,4),'architecture')
        print(plan['routes'],pin)
    elif sys.argv[1:]==['launch',plan['receipt'],pin]:
        guard = r.guard
        with patch.object(r,'guard',lambda out:b.wait_guard(guard,out)),r.device(OUT):
            need(plan==spec(plan['receipt']),'drift')
            h.save(OUT/'plan.json',plan)
            run(plan)
    else:
        need(sys.argv[1:4]==['verify',plan['receipt'],pin] and len(sys.argv)==5,'pin')
        print(verify(plan,sys.argv[4])['rounds'][-1])
