"""Mx01 training only. CPU check/verify; explicit one-shot canary and run."""
import argparse
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0,str(R))
from mirror_train import deals
from response import run as rsp
from response.run import A, ROOT, PYTHON, canonical, digest, expect, read, require
sys.path.pop(0)

OUT, SMOKE, ROUTE = (A/d for d in ('mirror01','mirror01-canary','bank-route-01'))
ENGINE = HERE/'engine.py'
SEEDS, CANARY = (14017,14273), 14529
ARMS = {'ordinary':0., 'mirror':.5}
LEARNER, PHYSICAL, PADDED = 24576, 32768, 57344
UPDATES, SHORT = 16000, 100
STEPS = LEARNER*UPDATES
FINAL = f'train/checkpoints/policy-{PHYSICAL*UPDATES:09d}.bin'
D01 = '5841b13c3ddf76c5d28864d6a7fe29c775ecb60d773c2c4b7e63223a1fc620cc'
PRIVATE = A/'exposure01-build/dependency'
ENV = dict(rsp.ENV, PYTHONPATH=str(PRIVATE), BOPL_BATCHED_FWD='1', BOPL_GPU_SPLIT='32')
ALERT = re.compile(rb'pufferl_load_frozen_bank:|cuda(?: runtime)? (?:failure|error)|illegal memory access|'
                   rb'CUDA_ERROR_|CUBLAS_STATUS_(?!SUCCESS)|CUDNN_STATUS_(?!SUCCESS)|non[- ]?finite|\b(?:nan|inf|infinity)\b|Traceback \(most recent call last\)',re.I)


def checksum(obj):
    return sha256(canonical(obj)).hexdigest()


def base_env():
    return {k:os.environ[k] for k in ('HOME','PATH','LANG','TMPDIR','LD_LIBRARY_PATH') if k in os.environ}


def cpu(**extra):
    return dict(base_env(),CUDA_VISIBLE_DEVICES='',PYTHONNOUSERSITE='1',OPENBLAS_NUM_THREADS='1',
                MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',RAYON_NUM_THREADS='1',**extra)


def jobs(short):
    root, updates = (SMOKE,SHORT) if short else (OUT,UPDATES)
    parent = ROOT/rsp.pins()['models']['142b']['path']
    for index,seed in enumerate((CANARY,) if short else SEEDS):
        for arm in (reversed(ARMS) if index else ARMS):
            name = f'{arm}_{seed}'
            dest = root/name/'train'
            args = ['--output',str(dest),'--init-weights',str(parent),'--game',str(rsp.GAME),
                    '--steps',str(updates*LEARNER),'--schedule-steps',str(STEPS),
                    '--checkpoint-every',str(updates*LEARNER),'--metrics-every',str(rsp.METRICS),
                    '--seed',str(seed),'--mirror-share',str(ARMS[arm]),
                    *'--workers 128 --buffers 4 --banks 4 --historical-every 2 --learner-delay 0 --loadout-pool all-1'.split(),
                    *rsp.common_args(), '--opponents','self','--pool-size','1','--snapshot-interval',str(STEPS+1),
                    '--opponent-timeout',str(STEPS+1),'--min-games',str(STEPS+1)]
            yield dict(name=name,arm=arm,seed=seed,updates=updates,args=args,
                       endpoint=str(dest/f'checkpoints/policy-{updates*PHYSICAL:09d}.bin'))


def probe(mode):
    return json.loads(subprocess.check_output([PYTHON,'-B',ENGINE,mode],env=cpu(PYTHONPATH=str(PRIVATE)),timeout=180))


def plan():
    require(Path.cwd() == ROOT and Path(sys.prefix) == A/'venv' and __debug__, 'need repo root, RL venv, assertions')
    states = [deals.start(s) for s in (*SEEDS,CANARY,57371)]
    for seeds in zip(*states):
        values = np.concatenate(seeds)
        require(values.all() and len(set(values)) == len(values), 'worker seed collision')
    require((STEPS,PHYSICAL*UPDATES,PADDED*UPDATES,SHORT*LEARNER) == (393216000,524288000,917504000,rsp.METRICS), 'clocks')
    pins = rsp.pins()
    require(all(digest(ROOT/k) == v for k,v in pins['inputs'].items()), 'fixture or simulation drift')
    files = [HERE/n for n in ('trial.py','deals.py','engine.py')]
    files += [R/'exposure'/n for n in ('preload.py','preflight.py','build_private.py','recipe.py','registry_pair.py')]
    files += [R/'bank_route/route.py',R/'defense/trial.py',Path(rsp.__file__),rsp.PINS,rsp.STYLE,ROOT/'native/tools/reference.py']
    files += [p for folder in ('train','eval','league') for p in (ROOT/folder).glob('*.py')]
    configs = probe('resolve')
    trials, canary = list(jobs(False)),list(jobs(True))
    for j in trials+canary:
        j['config_sha256'] = configs['configs'][j['name']]
    return dict(protocol='Mx01-training-1', parent=pins['models']['142b'], prerequisite=D01,
                inputs={str(p.relative_to(ROOT)):digest(p) for p in files}, build=configs['build'],
                shape=configs['shape'], runtime=configs['runtime'], python=sys.version, environment=ENV,
                canary=canary,trials=trials)


def check_log(path):
    blob = path.read_bytes()
    require(blob and not ALERT.search(blob),f'empty or alarming log: {path}')
    return sha256(blob).hexdigest()


def guard():
    rsp.guard()
    for folder in (OUT, SMOKE, ROUTE, A/'single01'):
        require(not (folder/'PAUSE').exists(), f'paused: {folder}')
    require(shutil.disk_usage(A).free > 28*2**30, 'low disk')


def save(path, obj):
    # Publish only complete records, and never replace an existing one.
    tmp = path.with_suffix('.tmp')
    with tmp.open('xb') as f:
        f.write(canonical(obj))
    os.link(tmp,path)
    tmp.unlink()


def checkpoint(path, shape, updates):
    sidecar = Path(str(path)+'.json')
    meta = read(sidecar)
    identity = dict(sha256=digest(path),metadata_sha256=digest(sidecar))
    expect(meta,**shape,schema=1,backend='pufferlib-native',precision='float32',
           step_unit='physical_player_decisions',step=updates*PHYSICAL,learner_steps=updates*LEARNER,
           weights_sha256=identity['sha256'])
    require(meta['action_sizes']==meta['config']['layout']['action_sizes'], 'wrong action schema')
    return identity,meta['config']


def check_init(spec, job, dest):
    root = dest/'train'
    initial = root/rsp.INITIAL
    identity,original = checkpoint(initial,spec['shape'],0)
    cfg = read(root/'config.json')
    require(identity['sha256']==spec['parent']['sha256'] and checksum(original)==job['config_sha256'],
            'initial weights or config drift')
    require(cfg==dict(original,evaluation_baseline=str(initial),evaluation_baseline_identity=identity)
            and digest(root/'style.bin')==cfg['style']['sha256'], 'config or style drift')
    return identity,cfg


def metric(row, i):
    canonical(row)  # reject non-finite diagnostics anywhere, even nested
    u = i*SHORT or 1
    expect(row,update=u,learner_steps=u*LEARNER,step=u*PHYSICAL,native_agent_steps=u*PADDED,
           opponent_game_decisions=u*8192,overlap=True,pool_opponents=['self@0']*4)
    expect(row['pool']['pfsp'],candidates=1,serving=1,draws=0)
    require(len(row['pool']['banks'])==4, 'missing banks')
    for b in row['pool']['banks']:
        expect(b,opponent='self@0',group='all',pending=None)
    audit = row['bank_kits']
    expect(audit,redraws=0)
    require(set(audit['banks'])==set('0123'), 'wrong kit banks')
    for b in audit['banks'].values():
        expect(b,pinned=False,off_kit=0,earlier=0,unpinned=16,member_matches=0,bot=0)
    require(all(math.isfinite(row[k]) for k in ('policy_loss','value_loss','kl','entropy','gradient_norm',
                                                'clip_fraction','mean_reward','learning_rate','learner_sps'))
            and math.isclose(row['learning_rate'],2e-5,rel_tol=1e-6), 'bad optimization telemetry')


def receipt(spec, job, dest):
    n = job['updates']
    root = dest/'train'
    final,initial = Path(job['endpoint']),root/rsp.INITIAL
    base,cfg = check_init(spec,job,dest)
    require(set(initial.parent.iterdir()) == {initial,final,Path(str(initial)+'.json'),Path(str(final)+'.json')},
            'not exactly initial and final raw snapshots')
    endpoint,final_cfg = checkpoint(final,spec['shape'],n)
    require(final_cfg==cfg and endpoint['sha256']!=base['sha256'] and final.stat().st_size==initial.stat().st_size
            and np.isfinite(np.fromfile(final,dtype='<f4')).all(),'endpoint drift, unchanged or invalid weights')
    status = read(root/'status.json')
    require(status==read(root/'result.json') and status['matches']>0, 'missing or inconsistent result')
    expect(status,status='complete',step=n*PHYSICAL,learner_steps=n*LEARNER,target_steps=n*PHYSICAL,
           target_learner_steps=n*LEARNER,checkpoint=str(final))
    state = read(root/'pool/state.json')
    expect(state,global_step=n*PADDED,update_index=n,checkpoint=str(final))
    expect(state['counts'],learner_steps=n*LEARNER,game_steps=n*PHYSICAL,opponent_game_decisions=n*8192,
           matches=status['matches'])
    maps,training = state['counts']['map_matches'],cfg['training_maps']
    allowed = set(map(str,training))
    require(set(maps)<=allowed and (n==SHORT or set(maps)==allowed) and sum(maps.values())==status['matches'], 'map coverage')
    pool = state['pool']
    expect(pool,picks=[],num_banks=4,pool=[dict(path=str(initial),name='self@0',permanent=False)])
    require(not (root/'pool.jsonl').read_bytes() and list(state['ledger'])==[str(initial)] and len(pool['banks'])==4,'pool drift')
    for b in pool['banks']:
        expect(b,cur_opp_path=str(initial),pending_opp_path=None,group='all',num_hist_envs=16)
    hist = [b['hist_n'] for b in pool['banks']]
    require(sum(hist)==state['ledger'][str(initial)]['games']<status['matches'], 'bank exposure')
    lines = (root/'metrics.jsonl').read_bytes().splitlines()
    require(len(lines)==1+n//SHORT, 'metric count')
    for i,line in enumerate(lines):
        row = json.loads(line)
        metric(row,i)
    expect(row,matches=status['matches'],map_matches=maps)
    expect(row['pool']['pfsp'],games=sum(hist))
    require([b['games'] for b in row['pool']['banks']]==hist,'metric bank mismatch')
    frozen = [base['sha256']]*4
    require(read(root/'exposure.json')==dict(schema=2,device_load_sha256=frozen,device_final_sha256=frozen,
            seed=job['seed'],config_sha256=digest(root/'config.json'),endpoint=endpoint,status='complete',arm=job['arm'],
            family=None,updates=n,rollout_checks=n,reset_checks=1,learner_steps=n*LEARNER,game_steps=n*PHYSICAL,
            teacher_steps=0,bank_delay_ticks=[0]*4,learner_delay_ticks=0,bank_weights_sha256=frozen,pinned_envs=[0]*4,
            off_kit=0,swaps=0,checkpoint=str(final)), 'device exposure proof')
    audit = deals.audit(dest/'deals.bin',job['seed'],job['arm'],n,training,maps,hist)
    require(audit['completed']['games']==status['matches'] and audit['learner_decisions']==n*LEARNER,'deal totals')
    files = ('status.json','result.json','config.json','pool/state.json','metrics.jsonl','pool.jsonl','style.bin','exposure.json')
    outputs = {f'train/{f}':digest(root/f) for f in files}
    outputs.update({'deals.bin':digest(dest/'deals.bin'),'train.log':check_log(dest/'train.log')})
    return dict(pin=checksum(spec),arm=job['arm'],seed=job['seed'],updates=n,initial=base,endpoint=endpoint,path=str(final),
                outputs=outputs,learner_steps=n*LEARNER,physical_steps=n*PHYSICAL,padded_steps=n*PADDED,
                self_learner_steps=n*16384,historical_learner_steps=n*8192,per_bank_learner_steps=[n*2048]*4,
                matches=status['matches'],deals=audit,overflow=row.get('set_overflow_total'))


def upstream():
    summary = A/'defense01/gate/summary.json'
    require(summary.is_file(),'D01 gate not closed')
    before = digest(summary)
    subprocess.run([PYTHON,'-B',R/'defense/trial.py','verify','--pin',D01],env=cpu(),check=True,
                   timeout=300,stdout=subprocess.DEVNULL)
    require(digest(summary)==before,'D01 changed during verification')
    return before


def allocation(spec,proof):
    return dict(spec=spec,pin=checksum(spec),upstream=proof)


def closure(folder,records):
    return dict(allocation=digest(folder/'plan.json'),records={k:checksum(v) for k,v in records.items()})


def verify_group(spec,short,proof):
    folder = SMOKE if short else OUT
    require((folder/'plan.json').read_bytes()==canonical(allocation(spec,proof)),'wrong allocation')
    records = {}
    for job in spec['canary' if short else 'trials']:
        dest = folder/job['name']
        record = receipt(spec,job,dest)
        require((dest/'receipt.json').read_bytes()==canonical(record), f'changed training: {dest}')
        records[job['name']] = record
    require(len({v['endpoint']['sha256'] for v in records.values()})==len(records),'duplicate endpoints')
    require((folder/'complete.json').read_bytes()==canonical(closure(folder,records)), 'incomplete group')
    return records


def dependencies(spec,short):
    proof = dict(defense=upstream(),route=probe('route'))
    if not short:
        verify_group(spec,True,proof)
        proof['canary'] = digest(SMOKE/'complete.json')
    return proof


def verify(pin, *, short=False):
    spec = plan()
    require(checksum(spec)==pin,'wrong training pin')
    return verify_group(spec,short,dependencies(spec,short))


def supervise(cmd,limit,*,fds=(),log=None,check=None):
    proc = subprocess.Popen(cmd,env=dict(base_env(),**ENV),pass_fds=fds,start_new_session=True,
                            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic()+limit
        while proc.poll() is None:
            guard()
            require(time.monotonic()<deadline,'wall timeout')
            if check:
                check(proc.pid)
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
        require(proc.returncode==0,f'worker exit {proc.returncode}: {cmd}')
    finally:
        if proc.poll() is None:
            # The packed-aim diagnostic is itself a supervisor. Its child may
            # outlive the leader, so target the whole private process group.
            try:
                os.killpg(proc.pid,signal.SIGTERM)
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    pass
                os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=15)


def progress(spec,job,dest):
    root = dest/'train'
    last = time.monotonic()
    previous = i = offset = 0
    n = job['updates']
    def check(pid):
        nonlocal previous,i,offset,last
        require(time.monotonic()-last<600,'stalled training')
        log = dest/'train.log'
        if log.stat().st_size:
            check_log(log)
        if (root/'status.json').is_file():
            status = read(root/'status.json')
            step = status['learner_steps']
            expect(status,pid=pid,target_steps=n*PHYSICAL,target_learner_steps=n*LEARNER,step=step*4//3)
            require(status['status'] in ('starting','running','complete') and previous<=step<=n*LEARNER
                    and step%LEARNER==0,'bad training progress')
            if step>previous:
                if not previous:
                    check_init(spec,job,dest)
                previous,last = step,time.monotonic()
        if (root/'metrics.jsonl').is_file():
            with (root/'metrics.jsonl').open('rb') as f:
                f.seek(offset)
                while (line := f.readline()).endswith(b'\n'):
                    metric(json.loads(line),i)
                    i,offset = i+1,f.tell()
    return check


def launch(spec,short):
    folder = SMOKE if short else OUT
    guard()
    require(not folder.exists(),'would reuse a partial or completed group')
    if short and not ROUTE.exists():
        upstream()
        guard()
        rsp.preflight()
        # Standalone route.py takes the same nonblocking lock, passed through
        # to its workers. If any artifact exists we only verify, never retry.
        supervise([PYTHON,'-B',R/'bank_route/route.py','--gpu',ROUTE],1000)
    proof = dependencies(spec,short)
    with (A/'research-gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        rsp.preflight()
        folder.mkdir(mode=0o700)
        save(folder/'plan.json',allocation(spec,proof))
        records = {}
        for job in spec['canary' if short else 'trials']:
            require(plan()==spec and (folder/'plan.json').read_bytes()==canonical(allocation(spec,proof)),'plan drift')
            guard()
            rsp.preflight()
            dest = folder/job['name']
            dest.mkdir()
            print('Mx01 starting',dest,flush=True)
            cmd = [PYTHON,'-B','-u',ENGINE,'canary' if short else 'run',job['name'],checksum(spec),str(lock.fileno())]
            with (dest/'train.log').open('xb') as log:
                supervise(cmd,360 if short else 7200,fds=(lock.fileno(),),log=log,check=progress(spec,job,dest))
            guard()
            record = receipt(spec,job,dest)
            require(all(v['endpoint']!=record['endpoint'] and v['endpoint']['sha256']!=record['endpoint']['sha256']
                        for v in records.values()),'duplicate endpoint')
            save(dest/'receipt.json',record)
            records[job['name']] = record
        require(plan()==spec and dependencies(spec,short)==proof, 'changed inputs or upstream proof')
        guard()
        save(folder/'complete.json',closure(folder,records))
        verify_group(spec,short,proof)
        print(folder/'complete.json',flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    ap.add_argument('mode',choices=('check','canary','verify-canary','run','verify'))
    ap.add_argument('--pin')
    args = ap.parse_args()
    if args.mode in ('verify-canary','verify'):
        records = verify(args.pin,short=args.mode=='verify-canary')
        print(canonical({name:r['endpoint'] for name,r in records.items()}).decode(),end='')
        return
    spec = plan()
    pin = checksum(spec)
    if args.mode=='check':
        print(pin)
        return
    require(args.pin==pin,'missing or wrong training pin')
    def stop(signum,frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGALRM,stop)
    short = args.mode=='canary'
    signal.alarm(3600 if short else 9*3600)
    launch(spec,short)


if __name__=='__main__':
    main()
