"""KC08 conditional teacher transfer. Only the design mode runs without KQ03 closure."""
from itertools import permutations
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import balance
import check_kq03 as audit
import kq03 as kq
from merge import b, r, h, p, need, digest, A, torch, gate, gpu

HERE = Path(__file__).resolve().parent
OUT = A/'kc08'
PANEL = '9dc835593e6d34ef107e4535f2bf9b2de86010c9a7110ce0f68d91910e7f3a75'
BASE = 626000000
N = 18
BLEND = 'KC08 founder and routed teachers'
METHOD = 'KC08 kit-balanced forward KL'


def batch(i):
    seed = BASE+1000*i
    rng = h.np.random.default_rng(seed)
    left,right = [],[]
    for kit,counter in zip(r.FILM,r.COUNTER,strict=True):
        orders = list(permutations(kit))
        for j in range(32):
            left.append(list(orders[(i//3+2*(i%3)+j)%6]))
            right.append(counter if j<8 else rng.choice(p.teacher.POOL,3).tolist())
    while len(left)<124:
        row = rng.choice(p.teacher.POOL,3).tolist()
        if all(sorted(row)!=sorted(k) for k in r.FILM):
            left.append(row)
            right.append(rng.choice(p.teacher.POOL,3).tolist())
    return dict(h.settings('random',seed),pairs=124,n_slots=248,swap_kits=False,
                a_kits=left,b_kits=right,maps=sorted(h.TRAIN),max_ticks=2560 if i%3==2 or i==N else 640)


def routes(nominations):
    need(set(nominations)==set(kq.q.TARGETS),'families')
    chosen = {}
    for family in kq.q.TARGETS:
        key = nominations[family]
        need(key in (None,'specialist','joint','tilted'),'ineligible teacher')
        chosen[family] = family if key=='specialist' else (key or 'founder')
    need(set(chosen.values())!={'founder'},'no teacher')
    return dict(chosen,rehearsal='founder')


def assignments(seal):
    folder = kq.OUT
    need((folder/'score.json').is_file() and h.sha(folder/'receipt.json')==seal,'closed KQ03 only')
    with kq.bind():
        plan = kq.freeze(kq.T,kq.q.TRAIN)
        need(digest(plan)==PANEL,'panel pin')
        score = kq.q.read(plan)
    need(score==h.read(folder/'score.json') and h.sha(folder/'receipt.json')==seal,'score drift')
    return routes(score['nominations']),plan


def spec(seal):
    need(not (HERE/'PAUSE').exists(),'paused')
    chosen,panel = assignments(seal)
    files = ['kc08.py','KC08.md','balance.py','switch_stats.py','test_kc08.py','test_switch_stats.py']
    return dict(study='KC08',ks04=kq.T,kq03=PANEL,receipt=seal,score=h.sha(kq.OUT/'score.json'),
                routes=chosen,teachers={k:panel['models'][k] for k in set(chosen.values())},
                sources={name:h.sha(HERE/name) for name in files},inputs=r.inputs(),
                tasks=[batch(i) for i in range(N)],probe=batch(N),env=r.environment(OUT),
                torch=str(torch.__version__),numpy=h.np.__version__)


def paths(plan):
    all_paths = kq.q.paths(plan['ks04'])
    result = {name:all_paths[name] for name in dict.fromkeys(plan['routes'].values())}
    need({k:h.identify(v) for k,v in result.items()}==plan['teachers'],'teacher drift')
    return result


def actors(plan,device):
    models = {k:gate.load(gpu,v,device=device) for k,v in paths(plan).items()}
    for model in models.values():
        policy = model['actor'].policy
        need(model['ablate']==112 and model['actflags']==0 and
             policy.shape==models['founder']['actor'].policy.shape and
             (policy.num_layers,policy.hidden,policy.aim_ar,policy.aim_fourier)==(1,512,1,4),'actor')
    return models


def initial(teachers):
    return .5*teachers['rehearsal'].flat+.25*teachers['roll'].flat+.25*teachers['bow'].flat


def targets(data,teachers):
    with patch.object(r,'SLICES',dict(balance.layout())):
        return r.teach(data,teachers)


def run(plan):
    import switch_stats
    pin = digest(plan)
    models = actors(plan,'cuda')
    teachers = {key:models[name]['actor'].policy for key,name in plan['routes'].items()}
    founder = models['founder']
    def make(w):
        return r.d.v4.PolicyV4(w,512,1,4,1,**teachers['rehearsal'].shape)
    start = initial(teachers)
    blend = pilot = r.save(OUT/'blend.bin',make(start),0,pin,BLEND)
    flat = torch.nn.Parameter(start.clone())
    opt = torch.optim.Adam([flat],lr=8e-6)
    rng = torch.Generator().manual_seed(BASE+931)
    log,steps = [],0
    for i,kw in enumerate(plan['tasks'],1):
        r.guard(OUT)
        path = OUT/f'round{i}.jsonl'
        data = r.collect(kw,pilot,founder,path)
        lengths = data[2].sum(0).tolist()
        steps += sum(lengths)
        labels = targets(data,teachers)
        for _ in range(2):
            weight,order = balance.balanced(data[2],rng)
            r.d.pass_once(make(flat),opt,(*data[:2],weight),labels,order)
        del data,labels,weight
        dest = OUT/f'round{i}.bin'
        pilot = r.save(dest,make(flat.detach()),steps,pin,METHOD)
        log.append(dict(steps=steps,counts=balance.counts(lengths),raw=h.sha(path),weights=h.identify(dest)))
        print('completed',i,steps)
    r.guard(OUT)
    raw,trace = OUT/'probe.jsonl',OUT/'buttons.npz'
    sampled = []
    original = r.Capture.act
    def tap(self,*args,**kwargs):
        result = original(self,*args,**kwargs)
        sampled.append(result[0][:,1].clone())
        return result
    with patch.object(r.Capture,'act',tap):
        data = r.collect(plan['probe'],pilot,founder,raw)
    labels = targets(data,teachers)
    def readout(actor):
        return r.d.labels(actor['actor'].policy,data[0])
    stats = switch_stats.capture(data,labels,readout(blend),readout(pilot),trace,
                                 torch.stack(sampled))
    del data,labels
    need(plan==h.read(OUT/'plan.json')==spec(plan['receipt']),'drift')
    h.save(OUT/'complete.json',dict(pin=pin,rounds=log,blend=h.identify(OUT/'blend.bin'),
                                   probe=dict(raw=h.sha(raw),trace=h.sha(trace),stats=stats)))


def verify(plan,seal):
    import switch_stats
    np = h.np
    close = OUT/'complete.json'
    pin = digest(plan)
    need(h.sha(close)==seal and h.read(OUT/'plan.json')==plan,'seal')
    rec = h.read(close)
    need(rec['pin']==pin and len(rec['rounds'])==len(plan['tasks'])==N,'rounds')
    actors = paths(plan)
    def check(path,steps,method):
        meta = h.read(path.with_suffix('.bin.json'))
        cfg = meta['config']
        need(meta['learner_steps']==steps and cfg['study']==pin and cfg['algorithm']==method and
             cfg['learner_delay_ticks']==cfg['observation_delay_ticks']==0 and
             cfg['native']['env']['action_repeat']==4,'sidecar')
        data = np.fromfile(path,np.float32)
        need(data.shape==expected.shape and np.isfinite(data).all(),'weights')
        return data
    expected = sum(w*np.fromfile(actors[plan['routes'][k]],np.float32).astype(float)
                   for w,k in zip((.25,.25,.5),balance.GROUPS,strict=True))
    pilot = OUT/'blend.bin'
    need(rec['blend']==h.identify(pilot),'blend')
    np.testing.assert_allclose(check(pilot,0,BLEND),expected,atol=2e-7,rtol=1e-6)
    steps = 0
    for i,(line,kw) in enumerate(zip(rec['rounds'],plan['tasks'],strict=True),1):
        path = OUT/f'round{i}.jsonl'
        lengths = r.read_batch(path,kw,pilot,actors['founder'])
        steps += sum(lengths)
        pilot = OUT/f'round{i}.bin'
        check(pilot,steps,METHOD)
        need(line==dict(steps=steps,counts=balance.counts(lengths),raw=h.sha(path),
                        weights=h.identify(pilot)),'round')
    raw,trace = OUT/'probe.jsonl',OUT/'buttons.npz'
    lengths = r.read_batch(raw,plan['probe'],pilot,actors['founder'])
    rows = [json.loads(x)['behavior'] for x in raw.read_bytes().splitlines()]
    latched = [x['latched_a'] for x in rows]
    buttons = [x['buttons_a'] for x in rows]
    need(rec['probe']==dict(raw=h.sha(raw),trace=h.sha(trace),
                           stats=switch_stats.read(trace,lengths,latched,buttons)),'diagnostic')
    need(h.sha(close)==seal,'seal drift')
    return rec


def main(args):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd()==h.ROOT and Path(sys.prefix)==A/'venv','python')
    need(not any(k.startswith('BOPL') for k in os.environ) and os.environ.get('NVIDIA_TF32_OVERRIDE')=='0','env')
    need(args and os.environ.get('CUDA_VISIBLE_DEVICES')==('0' if args[0]=='launch' else ''),'device')
    if args==['design']:
        print(digest([batch(i) for i in range(N+1)]))
        return
    need(len(args)>=2 and args[0] in ('check','launch','verify'),'mode')
    plan = spec(args[1])
    pin = digest(plan)
    if args==['check',plan['receipt']]:
        need(routes(audit.verify(PANEL,plan['receipt'])['nominations'])==plan['routes'],'oracle')
        actors(plan,'cpu')
        print(plan['routes'],pin)
    elif args==['launch',plan['receipt'],pin]:
        guard = r.guard
        def guarded(out):
            need(not (HERE/'PAUSE').exists(),'paused')
            guard(out)
        with patch.object(r,'guard',lambda out:b.wait_guard(guarded,out)),r.device(OUT):
            need(plan==spec(plan['receipt']),'drift')
            h.save(OUT/'plan.json',plan)
            run(plan)
    else:
        need(len(args)==4 and args[:3]==['verify',plan['receipt'],pin],'pin')
        print(verify(plan,args[3])['rounds'][-1])


if __name__=='__main__':
    main(sys.argv[1:])
