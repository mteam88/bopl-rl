"""DC01. One explicit stage per invocation, no continuation after failure."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dc_run import study as s, audit
from dc_run.study import A, PYTHON, mx, rsp, canonical, digest, require


def panel(spec):
    from dc_eval import run as ev
    actual = ev.freeze(mx.checksum(spec))
    require(ev.checksum(dict(actual,trainer='0'*64)) == spec['panel_design'], 'panel changed')
    return actual


def verify_group(spec,short,proof):
    folder = s.folder(short)
    require((folder/'complete.json').is_file(), 'training not closed')
    require((folder/'plan.json').read_bytes()==canonical(mx.allocation(spec,proof)), 'changed allocation')
    records = {}
    for job in spec['canary' if short else 'trials']:
        dest = folder/job['name']
        record = audit.receipt(spec,job,dest)
        require((dest/'receipt.json').read_bytes()==canonical(record),'receipt drift')
        records[job['name']] = record
    require(len({r['endpoint']['sha256'] for r in records.values()}) == len(records), 'duplicate endpoint')
    require((folder/'complete.json').read_bytes()==canonical(mx.closure(folder,records)),'wrong closure')
    return records


def dependencies(spec,short):
    proof = dict(defense=s.upstream())
    if not short:
        verify_group(spec,True,proof)
        proof['canary'] = digest(s.folder(True)/'complete.json')
    return proof


def verify_train(pin,short=False):
    require((s.folder(short)/'complete.json').is_file(), 'missing closure')
    spec = s.freeze()
    require(mx.checksum(spec)==pin,'wrong training pin')
    records = verify_group(spec,short,dependencies(spec,short))
    return {r['seed']:[r['endpoint'][k] for k in ('sha256','metadata_sha256')] for r in records.values()}


def launch(spec,short):
    folder = s.folder(short)
    s.guard()
    require(not folder.exists(), 'output already exists')
    proof = dependencies(spec,short)
    pin = mx.checksum(spec)
    alloc = mx.allocation(spec,proof)
    with (A/'research-gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        s.guard()
        rsp.preflight()
        folder.mkdir(mode=0o700)
        mx.save(folder/'plan.json',alloc)
        records = {}
        for job in spec['canary' if short else 'trials']:
            require(mx.checksum(s.freeze())==pin and (folder/'plan.json').read_bytes()==canonical(alloc),'drift')
            s.guard()
            rsp.preflight()
            dest = folder/job['name']
            dest.mkdir()
            with (dest/'lineups.txt').open('xb') as f:
                f.write(rsp.table(s.rows(job)))
            cmd = [PYTHON,'-B','-u',s.ENGINE,'canary' if short else 'run',job['name'],pin,str(lock.fileno())]
            print('DC01 starting',job['name'],flush=True)
            with (dest/'train.log').open('xb') as log, patch.object(mx,'ENV',rsp.TRAIN_ENV), patch.object(mx,'guard',s.guard):
                mx.supervise(cmd,360 if short else 7200,fds=(lock.fileno(),),log=log,check=audit.progress(spec,job,dest))
            s.guard()
            record = audit.receipt(spec,job,dest)
            require(all(r['endpoint']['sha256']!=record['endpoint']['sha256'] for r in records.values()),'duplicate endpoint')
            mx.save(dest/'receipt.json',record)
            records[job['name']] = record
        require(mx.checksum(s.freeze())==pin and dependencies(spec,short)==proof and
                (folder/'plan.json').read_bytes()==canonical(alloc),'changed inputs or upstream')
        s.guard()
        mx.save(folder/'complete.json',mx.closure(folder,records))
        print(folder/'complete.json',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('mode',choices=('check','canary','verify-canary','run','verify','panel','verify-panel'))
    parser.add_argument('--pin')
    args = parser.parse_args()
    require(not any(k.startswith('BOPL') for k in os.environ) and os.environ.get('NVIDIA_TF32_OVERRIDE')=='0',
            'need clean environment with TF32 off')
    if args.mode in ('verify','verify-canary'):
        print(canonical(verify_train(args.pin,args.mode=='verify-canary')).decode(),end='')
        return
    spec = s.freeze()
    train_pin = mx.checksum(spec)
    test = panel(spec)
    panel_pin = mx.checksum(test)
    if args.mode=='check':
        print(canonical(dict(training=train_pin,panel=panel_pin,**test['panel'])).decode(),end='')
        return
    def stop(signum,frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGALRM,stop)
    if args.mode in ('panel','verify-panel'):
        from dc_eval import run as ev
        require(args.pin==panel_pin,'wrong panel pin')
        (ev.launch if args.mode=='panel' else ev.verify)(test,panel_pin,verify_train)
        print(ev.OUT/'summary.json')
    else:
        require(args.pin==train_pin,'wrong trainer pin')
        short = args.mode=='canary'
        signal.alarm(900 if short else 5*3600)
        launch(spec,short)


if __name__=='__main__':
    main()
