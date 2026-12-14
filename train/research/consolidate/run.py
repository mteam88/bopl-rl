"""KC01 local specialist consolidation. Always start at the parent."""
import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys

import torch

import distill as d
import native_checkpoint
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from horizon import panel as h
from defense import panel as p
from layout_gate import gate
from gpu_guard import available

A, ROOT, gpu, need = h.A, h.ROOT, h.gpu, h.require
OUT = A/'kc01'
MODELS = dict(parent=p.BASE, brawl=p.endpoint('r12881',0),
              film=A/'ks01/film/train/checkpoints/policy-073728000.bin')
FILM = [[16,28,14], [4,37,26]]
COUNTER = [[3,2,10], [4,2,30]]
BRAWL = p.teacher.KITS['close-brawl']
ROUNDS = 10
SLICES = dict(brawl=slice(0,96), film=slice(96,160), parent=slice(160,248))
SEAL = '421eaab5554076b20c51cb8599244cc8468e8b99fc856154e789bd79ebadf530'


def digest(x):
    return sha256(p.teacher.canonical(x)).hexdigest()


def environment(out):
    return dict(p.teacher.ENV, BOPL_RL_LOG_DIR=str(out/'logs'))


def inputs():
    files = [HERE/'run.py', HERE/'distill.py', HERE/'PROTOCOL.md', HERE.parent/'gpu_guard.py',
             ROOT/'native/data/map-sets.json', *gate.SOURCES,
             *(Path(m.__file__) for m in (gpu,d.v4,d.v4.layout,native_checkpoint,h,p,p.teacher)),
             *(Path(p.teacher.ENV[k]) for k in ('BOPL_GPU_EVAL_LIB','BOPL_RL_GAME','BOPL_RL_BOOTSTRAP'))]
    return {str(f.relative_to(ROOT)):h.sha(f) for f in files}


def guard(out):
    for folder in (ROOT, ROOT/'train', HERE.parent, HERE, A, OUT, out, *A.glob('*/'), *A.glob('*/panel')):
        need(not (folder/'PAUSE').exists(), 'pause '+str(folder))
    need(shutil.disk_usage(A).free > 28*2**30, 'disk')
    need({k:v for k,v in os.environ.items() if k.startswith('BOPL')} == environment(out), 'env')
    torch.cuda.empty_cache()
    available(allow_self=True)


@contextmanager
def device(out):
    need(os.getenv('CUDA_VISIBLE_DEVICES') == '0' and os.getenv('NVIDIA_TF32_OVERRIDE') == '0'
         and not any(k.startswith('BOPL') for k in os.environ), 'device environment')
    with (A/'research-gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        os.environ.update(environment(out))
        available()
        need(torch.cuda.device_count()==1, 'device count')
        torch.set_float32_matmul_precision('highest')
        guard(out)
        out.mkdir(mode=0o700)
        (out/'logs').mkdir()
        yield


def load(path):
    a = gate.load(gpu,path)
    need(a['ablate']==112 and a['actflags']==0, 'writer')
    return a


def batch(base, steps):
    rng = h.np.random.default_rng(base)
    left = BRAWL*12 + FILM*16
    while len(left)<124:
        kit = rng.choice(p.teacher.POOL,3).tolist()
        if kit not in BRAWL+FILM:
            left.append(kit)
    right = rng.choice(p.teacher.POOL,(124,3)).tolist()
    right[48:56] = COUNTER*4
    return dict(h.settings('random',base),pairs=124,n_slots=248,maps=sorted(h.TRAIN),
                swap_kits=False,a_kits=left,b_kits=right,max_ticks=steps*4)


def spec(smoke):
    base = 610000000 if smoke else 611000000
    out = A/'kc01-smoke' if smoke else OUT
    need(h.sha(A/'ks01/complete.json')==SEAL, 'specialist closure')
    models = {k:h.identify(v) for k,v in MODELS.items()}
    need(models['film'][0]=='908aa4200a31a6295ed27bc8d1a1d1d9fdf1808cdb3c80eb2efad4a3c1c8d49c', 'film')
    return dict(inputs=inputs(), models=models, ks01=SEAL, env=environment(out), smoke=smoke,
                torch=str(torch.__version__), numpy=h.np.__version__, base=base,
                tasks=[batch(base+i*1000, 16 if smoke else 144) for i in range(1,3 if smoke else ROUNDS+2)])


class Capture:
    def __init__(self, actor):
        self.meta, self.init_state, self.actor = actor.meta, actor.init_state, actor
        self.obs, self.mask = [], []

    def act(self, obs, mask, state, **kw):
        self.obs.append(obs.clone())
        self.mask.append(mask.bool())
        return self.actor.act(obs,mask,state,**kw)


def read_batch(path, kw, a, b):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    need(len(rows)==kw['n_slots']==2*kw['pairs']==248,'slots')
    counts = []
    for row, task in zip(rows,h.schedule(kw),strict=True):
        expected = dict(task, a=str(a), b=str(b), seed_base=kw['seed_base'])
        need(digest(expected)==digest({k:row[k] for k in expected}), 'task')
        t, behavior = row['ticks'], row['behavior']
        n = behavior['decisions']
        need(0<t<=kw['max_ticks'] and (t+3)//4==n==behavior['free_a']+behavior['latched_a'], 'clock')
        counts.append(n)
    return counts


def collect(kw,a,b,path):
    tape = Capture(a['actor'])
    result = gpu.evaluate_matchup(a['path'],b['path'],pa_loaded=dict(a,actor=tape),pb_loaded=b,
                                  games_out=path,**kw)
    need(result['delay_a']==result['delay_b']==0, 'delay')
    counts = read_batch(path,kw,a['path'],b['path'])
    need(len(tape.obs)==max(counts), 'trajectory')
    active = torch.arange(len(tape.obs),device='cuda')[:,None] < torch.tensor(counts,device='cuda')
    obs, mask = torch.stack(tape.obs), torch.stack(tape.mask)
    need(all(m.any(-1)[active].all() for m in mask.split([256,16,5],-1)), 'invalid mask')
    return obs, mask, active


@torch.no_grad()
def teach(data,policies):
    return torch.cat([d.labels(policies[k],data[0][:,sl]) for k,sl in SLICES.items()],1)


@torch.no_grad()
def diagnostic(data,targets,policies):
    obs, mask, active = data
    basis = d.v4.fourier_aim_matrix(4).to(obs.device)
    report = {}
    for name, policy in policies.items():
        scores = {}
        for k,sl in SLICES.items():
            z = d.labels(policy,obs[:,sl])
            kl = torch.cat([d.joint(t,s,m,basis) for t,s,m in zip(
                targets[:,sl].flatten(0,1).split(512), z.flatten(0,1).split(512),
                mask[:,sl].flatten(0,1).split(512),strict=True)])
            valid = active[:,sl].flatten()
            scores[k] = dict(n=int(valid.sum()), kl=kl[valid].mean(0).tolist())
        report[name] = scores
    return report


def save(path, policy, steps, pin, method):
    cfg = dict(algorithm=method, training_maps=sorted(h.TRAIN),episode_ticks=10800,
               learner_delay_ticks=0,observation_delay_ticks=0,study=pin,
               native=dict(env=dict(action_repeat=4,learner_delay=0,observation_delay=9,
                                    warmup_ticks=240,stocks=0)))
    native_checkpoint.write_checkpoint(path,lambda name: policy.flat.detach().cpu().numpy().tofile(name),
        obs_size=policy.obs_size,hidden=512,num_layers=1,architecture=d.v4.layout.V4_ARCHITECTURE,
        game_steps=steps*2,learner_steps=steps,config=cfg,aim_fourier=4,aim_ar=1,v4_shape=policy.shape)
    actor = load(path)
    need(torch.equal(actor['actor'].policy.flat,policy.flat),'roundtrip')
    return actor


def train(plan, out):
    pin = digest(plan)
    smoke = plan['smoke']
    h.save(out/'plan.json',plan)
    actors = {k:load(v) for k,v in MODELS.items()}
    parent = actors['parent']
    policies = {k:v['actor'].policy for k,v in actors.items()}
    initial = policies['parent']
    need(all(q.shape==initial.shape and (q.num_layers,q.hidden,q.aim_ar,q.aim_fourier)==(1,512,1,4)
             for q in policies.values()), 'incompatible teachers')
    def make(w):
        return d.v4.PolicyV4(w,512,1,4,1,**initial.shape)
    flat = torch.nn.Parameter(initial.flat.clone())
    optimizer = torch.optim.Adam([flat],lr=2e-5)
    seed = plan['base']
    rng = torch.Generator().manual_seed(seed)
    mean = make(torch.stack([q.flat for q in policies.values()]).mean(0))
    save(out/'mean.bin',mean,0,pin,'equal weight average')
    steps = 0
    pilot = parent
    log = []
    for i,kw in enumerate(plan['tasks'][:-1],1):
        guard(out)
        path = out/f'round{i}.jsonl'
        data = collect(kw,pilot,parent,path)
        steps += int(data[2].sum())
        target = teach(data,policies)
        for _ in range(2):
            d.pass_once(make(flat),optimizer,data,target,torch.randperm(248,generator=rng).cuda())
        del data,target
        dest = out/f'round{i}.bin'
        pilot = save(dest, make(flat.detach()),steps,pin,'KC01 on-policy forward KL')
        log.append(dict(steps=steps,weights=h.identify(dest),raw=h.sha(path)))
        print('completed',i,steps)
    guard(out)
    check = out/'probe.jsonl'
    data = collect(plan['tasks'][-1],pilot,parent,check)
    diag = diagnostic(data,teach(data,policies),dict(parent=initial,mean=mean,student=pilot['actor'].policy))
    need(spec(smoke)==plan==h.read(out/'plan.json'),'plan drift')
    h.save(out/'complete.json',dict(pin=pin,rounds=log,mean=h.identify(out/'mean.bin'),probe=h.sha(check),kl=diag))


def verify(plan,out,seal):
    record = h.read(out/'complete.json')
    need(h.sha(out/'complete.json')==seal and h.read(out/'plan.json')==plan
         and record['pin']==digest(plan) and record['mean']==h.identify(out/'mean.bin'),'closure')
    steps, pilot = 0, MODELS['parent']
    for i,(kw,r) in enumerate(zip(plan['tasks'][:-1],record['rounds'],strict=True),1):
        path = out/f'round{i}.jsonl'
        steps += sum(read_batch(path,kw,pilot,MODELS['parent']))
        pilot = out/f'round{i}.bin'
        meta = h.read(pilot.with_suffix('.bin.json'))
        need(r==dict(steps=steps,weights=h.identify(pilot),raw=h.sha(path)) and
             meta['learner_steps']==steps and meta['config']['study']==digest(plan),'round')
    counts = read_batch(out/'probe.jsonl',plan['tasks'][-1],pilot,MODELS['parent'])
    need(record['probe']==h.sha(out/'probe.jsonl') and all(
        report[k]['n']==sum(counts[sl]) for report in record['kl'].values()
        for k,sl in SLICES.items()), 'probe')
    return record


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode',choices=['check','train','verify'])
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--pin')
    ap.add_argument('--seal')
    args = ap.parse_args()
    plan = spec(args.smoke)
    out = A/'kc01-smoke' if args.smoke else OUT
    if args.mode=='check':
        print(digest(plan))
    else:
        need(args.pin==digest(plan),'pin')
        if args.mode=='train':
            with device(out):
                need(spec(args.smoke)==plan,'drift')
                train(plan,out)
        else:
            print(json.dumps(verify(plan,out,args.seal)['kl']))
