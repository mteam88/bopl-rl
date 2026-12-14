"""KS01: one film-kit specialist. Reuse the frozen D0 trainer & exposure checks in isolation."""
import argparse
import fcntl
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from br_run import study as br
from dc_run import engine, run as dc, audit
from dc_run.study import A, ROOT, PYTHON, mx, rsp, canonical, digest, read, require, design

ENGINE = HERE/'worker.py'
SEED, UPDATES = 112679, 1500
FILM = [([16,28,14], [3,2,10]), ([4,37,26], [4,2,30])]
OUT = A/'ks01'
NAME = 'film'
STEPS = UPDATES*rsp.BATCH


def guard():
    br.guard()
    for p in (ROOT, ROOT/'train', HERE.parent, HERE, OUT, OUT/NAME, A/'fm01', A/'qm01'):
        require(not (p/'PAUSE').exists(), 'paused: '+str(p))


def folder(short):
    require(not short, 'no second job')
    return OUT


def jobs(short):
    if short:
        return []
    args = rsp.command(SEED, OUT/NAME, ROOT/rsp.pins()['models']['142b']['path'])
    for flag in ('--steps','--checkpoint-every'):
        args[args.index(flag)+1] = str(STEPS)
    return [dict(name=NAME, seed=SEED, table_seed=rsp.SEEDS[0], updates=UPDATES, argv=args)]


def rows(job):
    rng = random.Random('KS01-film-v1')
    table = []
    for kit, counter in FILM:
        for i in range(128):
            table.append(kit + (counter if i < 32 else rng.choices(rsp.IDS,k=3)))
    rng.shuffle(table)
    return table


def config(job):
    cfg = read(br.old.reference(job['table_seed']))
    cfg.update(evaluation_baseline=None, evaluation_baseline_identity=None, steps=2*STEPS, learner_steps=STEPS)
    cfg['loadouts'].update(lineups=rows(job), set_file=str(OUT/NAME/'lineups.txt'))
    for part in (cfg,cfg['selfplay'],cfg['native'],cfg['native']['env'],cfg['native']['train']):
        require(part['seed'] == job['table_seed'], 'seed location')
        part['seed'] = SEED
    cfg['native']['train']['total_timesteps'] = 3*STEPS
    return cfg


def spec():
    ref = br.prior()
    job, = jobs(False)
    seed = str(job['table_seed'])
    files = [Path(m.__file__).resolve() for m in (br, engine, dc, audit, mx, rsp)]
    files += [ENGINE, HERE/'specialist.py', HERE/'SPECIALIST.md', rsp.BINDING, rsp.RECORD, rsp.STYLE]
    return dict(protocol='KS01', trials=[job], canary=[], environment=rsp.TRAIN_ENV,
                configs={NAME:design.pin(config(job))}, table=rows(job),
                sources={str(p.relative_to(ROOT)):digest(p) for p in files},
                proposal=dict(parent=ref['parent'], trials={seed:dict(shape=ref['trials'][seed]['shape'])}))


def check_sources(plan):
    require(plan == spec(), 'changed inputs')


def freeze():
    guard()
    plan = spec()
    actual = subprocess.check_output([PYTHON,'-B',ENGINE,'resolve'], timeout=120,
        env=dict(mx.base_env(),**dict(rsp.TRAIN_ENV,CUDA_VISIBLE_DEVICES='')))
    require(actual == canonical(plan['configs']), 'parser mismatch')
    return plan


def launch(plan, pin):
    job, = plan['trials']
    dest = OUT/NAME
    with (A/'research-gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        rsp.preflight()
        OUT.mkdir(mode=0o700)
        mx.save(OUT/'plan.json',mx.allocation(plan,{}))
        dest.mkdir()
        (dest/'lineups.txt').write_bytes(rsp.table(rows(job)))
        cmd = [PYTHON,'-B','-u',ENGINE,'run',NAME,pin,str(lock.fileno())]
        with (dest/'train.log').open('xb') as log, patch.object(mx,'ENV',rsp.TRAIN_ENV):
            check = audit.progress(plan,job,dest)
            def progress(pid):
                guard()
                check(pid)
            mx.supervise(cmd,750,fds=(lock.fileno(),),log=log,check=progress)
        guard()
        record = audit.receipt(plan,job,dest)
        check_sources(plan)
        require(read(OUT/'plan.json') == mx.allocation(plan,{}), 'allocation drift')
        mx.save(dest/'receipt.json',record)
        mx.save(OUT/'complete.json',mx.closure(OUT,{NAME:record}))
        print(OUT/'complete.json')


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('mode',choices=('check','train','verify'))
    parser.add_argument('--pin')
    parser.add_argument('--closure')
    args = parser.parse_args()
    require(__debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT and Path(sys.prefix)==A/'venv'
            and not any(k.startswith('BOPL') for k in os.environ)
            and os.environ['CUDA_VISIBLE_DEVICES']==('0' if args.mode=='train' else '')
            and os.environ['NVIDIA_TF32_OVERRIDE']=='0', 'environment')
    plan = freeze()
    pin = mx.checksum(plan)
    if args.mode == 'check':
        print(pin)
        return
    require(pin == args.pin, 'wrong pin')
    self = sys.modules[__name__]
    with patch.object(dc,'s',self), patch.object(engine,'s',self), patch.object(audit,'s',self):
        if args.mode == 'train':
            def stop(signum, frame):
                raise SystemExit(128+signum)
            signal.signal(signal.SIGTERM,stop)
            launch(plan,pin)
        else:
            require(digest(OUT/'complete.json')==args.closure, 'closure')
            record = dc.verify_group(plan,False,{})[NAME]
            require(digest(OUT/'complete.json')==args.closure, 'closure changed')
            print(canonical(record).decode(),end='')


if __name__ == '__main__':
    main()
