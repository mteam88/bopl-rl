"""FM01 supervisor: one explicit, independently sealed stage. No automatic advancement."""
import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import signal
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mix_run import audit, panel, study as s
from mix_run.panel import ev, f
from mix_run.study import A, PYTHON, mx, rsp, canonical, digest, read, require


@contextmanager
def exclusive(limit):
    with (A/'research-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline = time.monotonic()+limit
        signal.alarm(limit)
        try:
            yield lock.fileno(), deadline
        finally:
            signal.alarm(0)


def boundary(deadline, training):
    # Keep the upstream 120 s contention rule. Check FM PAUSE on *each* poll.
    ready = ev.ready
    def check(*, allow_self):
        s.guard()
        ready(allow_self=allow_self and not training)
    with patch.object(ev,'ready',check):
        ev._boundary(deadline)
    s.guard()


def group(spec, short):
    jobs = s.jobs(short)
    contracts = spec['canary' if short else 'trials']
    require(canonical(contracts) == canonical([j.contract() for j in jobs]), 'assignment drift')
    return zip(jobs, contracts, strict=True)


def add(records, job, receipt):
    require(receipt['path'] == job.final and (receipt['arm'],receipt['seed']) == (job.arm,job.seed)
            and job.key not in records and all(x['endpoint']['sha256'] != receipt['endpoint']['sha256']
                                               for x in records.values()), 'duplicate or wrong endpoint')
    records[job.key] = receipt


def record_job(job, contract, allocation):
    attempt = job.dest/'attempt.json'
    require(not os.path.lexists(job.dest/'attempt.tmp'), 'unfinished attempt')
    marker = s.pinned(attempt,mx.checksum(s.attempt(job,allocation)))
    return dict(audit.receipt(job,contract), attempt_sha256=marker)


def reconstruct_group(spec, short, proof):
    root = s.folder(short)
    allocation = mx.checksum(mx.allocation(spec,proof))
    s.pinned(root/'plan.json',allocation)
    records = {}
    for job, contract in group(spec, short):
        s.guard()
        record = record_job(job,contract,allocation)
        path = job.dest/'receipt.json'
        require(not path.is_symlink() and path.read_bytes() == canonical(record), 'changed receipt: '+job.key)
        add(records, job, record)
    s.pinned(root/'plan.json',allocation)
    return records


def verify_group(spec, short, proof, seal):
    root = s.folder(short)
    closure = root/'complete.json'
    s.pinned(closure, seal)
    records = reconstruct_group(spec,short,proof)
    require(closure.read_bytes() == canonical(mx.closure(root,records)), 'changed closure')
    s.pinned(closure, seal)
    return records


def dependencies(spec, short, canary):
    proof = s.upstream()
    if not short:
        verify_group(spec, True, proof, canary)
        proof['canary'] = canary
    return proof


def launch(spec, short, canary):
    root = s.folder(short)
    s.guard()
    require(not os.path.lexists(root), 'existing training reservation')
    with exclusive(1800 if short else 8*3600) as (fd,deadline):
        rsp.preflight()
        proof = dependencies(spec, short, canary)
        plan = mx.allocation(spec, proof)
        allocation = mx.checksum(plan)
        s.check_sources(spec)
        s.guard()
        rsp.preflight()
        root.mkdir(mode=0o700)
        mx.save(root/'plan.json',plan)
        records = {}
        for job,contract in group(spec,short):
            s.check_sources(spec)
            require((root/'plan.json').read_bytes() == canonical(plan), 'plan drift')
            boundary(deadline, True)
            job.dest.mkdir()
            cmd = [PYTHON,'-B','-u',s.HERE/'worker.py','canary' if short else 'run',job.key,plan['pin'],allocation,str(fd)]
            print('FM01 starting',job.key,flush=True)
            with (job.dest/'train.log').open('xb') as log, patch.object(mx,'ENV',s.TRAIN_ENV), \
                    patch.object(mx,'guard',s.guard):
                mx.supervise(cmd,360 if short else 7200,fds=(fd,),log=log,check=audit.progress(job,contract))
            s.guard()
            record = record_job(job,contract,allocation)
            add(records,job,record)
            mx.save(job.dest/'receipt.json',record)
        require(canonical(s.freeze()) == canonical(spec) and dependencies(spec,short,canary) == proof
                and (root/'plan.json').read_bytes() == canonical(plan), 'changed upstream or allocation')
        rebuilt = reconstruct_group(spec,short,proof)
        require(canonical(rebuilt) == canonical(records), 'training changed before closure')
        s.check_sources(spec)
        s.guard()
        mx.save(root/'complete.json',mx.closure(root,rebuilt))
    return root/'complete.json'


def participants(spec, test, canary, training):
    require(canonical(test) == canonical(s.prospective(spec)), 'wrong panel design')
    proof = dependencies(spec, False, canary)
    records = verify_group(spec, False, proof, training)
    models = proof['models'].copy()
    for job in s.jobs(False):
        key = job.arm.lower()+str(job.seed)
        require(str(f.PATHS[key]) == job.final, 'panel path: '+key)
        models[key] = [records[job.key]['endpoint'][k] for k in ('sha256','metadata_sha256')]
    panel._roster(models)
    require(all(f.h.identify(f.PATHS[k]) == pair for k,pair in models.items()), 'actor changed')
    s.check_sources(spec)
    return models


def launch_panel(spec, test, canary, training):
    root = s.folder(False)/'panel'
    env = test['environment']
    pin = mx.checksum(test)
    with exclusive(4*3600) as (_,deadline):
        def guard(start=False, proof=False):
            left = int(deadline-time.monotonic())
            require(left > 0, 'panel timeout')
            signal.alarm(min(left, 1800 if proof else 600))
            s.guard()
            if start:
                ev.ready()
                require(not os.path.lexists(root) and ev.gpu._LIB is None, 'existing reservation or evaluator')
            else:
                boundary(deadline,False)
                require({k:v for k,v in os.environ.items() if k.startswith('BOPL')} == env, 'environment drift')
                ev.layout._precision('cuda')

        guard(start=True, proof=True)
        models = participants(spec,test,canary,training)
        guard(start=True)
        root.mkdir(mode=0o700)
        with patch.dict(os.environ, env):
            ev.gpu.torch.set_float32_matmul_precision('highest')
            require(ev.gpu.torch.cuda.device_count() == 1, 'one device required')
            guard()
            plan,blocks = panel.dispatch(root,test,pin,models,guard)
            guard(proof=True)
            require(participants(spec,test,canary,training) == models, 'participant drift')
            guard()
            receipt = dict(allocation=mx.checksum(plan), blocks=blocks)
            mx.save(root/'receipt.json',receipt)
            result = panel.reconstruct(root,plan,mx.checksum(receipt))
            guard()
            mx.save(root/'summary.json',dict(result, canary=canary, training=training))
    return root/'summary.json'


def verify_panel(spec, test, canary, training, receipt, summary):
    root = s.folder(False)/'panel'
    path = root/'summary.json'
    s.pinned(path,summary)
    s.pinned(root/'receipt.json',receipt)
    models = participants(spec,test,canary,training)
    plan = dict(spec=test, pin=mx.checksum(test), models=models, parity=read(root/'plan.json')['parity'])
    result = panel.reconstruct(root,plan,receipt)
    require(path.read_bytes() == canonical(dict(result, canary=canary, training=training)), 'summary drift')
    s.pinned(path,summary)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('mode',choices=('check','canary','verify-canary','run','verify','panel','verify-panel'))
    parser.add_argument('--pin')
    for key in ('canary','training','receipt','summary'):
        parser.add_argument('--'+key+'-sha256',dest=key)
    args = parser.parse_args()
    mode = args.mode
    s.runtime(mode in ('canary','run','panel'))
    require(not any(k.startswith('BOPL') for k in os.environ), 'dirty environment')
    s.guard()
    if mode not in ('check','canary'):
        s.pinned(s.folder(True)/'complete.json',args.canary)
    if mode in ('verify','panel','verify-panel'):
        s.pinned(s.folder(False)/'complete.json',args.training)
    spec = s.freeze()
    test = s.prospective(spec)
    pin, test_pin = mx.checksum(spec), mx.checksum(test)
    if mode == 'check':
        proof = s.upstream()
        print(canonical(dict(training=pin, panel=test_pin, schedule=test['panel']['schedule_sha256'],
                             canary_allocation=mx.checksum(mx.allocation(spec,proof)),
                             upstream=proof)).decode(),end='')
        return
    require(args.pin == (test_pin if mode in ('panel','verify-panel') else pin), 'wrong pin')
    def stop(signum,frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGALRM,stop)
    if mode == 'verify-panel':
        print(verify_panel(spec,test,args.canary,args.training,args.receipt,args.summary))
    elif mode == 'panel':
        print(launch_panel(spec,test,args.canary,args.training))
    elif mode in ('verify','verify-canary'):
        short = mode == 'verify-canary'
        proof = dependencies(spec,short,args.canary)
        records = verify_group(spec,short,proof,args.canary if short else args.training)
        if short:
            plan = mx.allocation(spec,dict(proof,canary=args.canary))
            print('training_allocation='+mx.checksum(plan),file=sys.stderr)
        print(canonical({k:v['endpoint'] for k,v in records.items()}).decode(),end='')
    else:
        print(launch(spec,mode=='canary',args.canary))


if __name__ == '__main__':
    main()
