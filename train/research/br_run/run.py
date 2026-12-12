"""BR01 independent replication. One explicit stage only; no retries or partial scores."""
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
from br_run import study as s, panel
from br_run.study import A, PYTHON, mx, rsp, canonical, digest, read, require
from dc_run import audit, engine, run as dc


def prospective(spec):
    actual = panel.freeze(mx.checksum(spec))
    require(mx.checksum(dict(actual,trainer='0'*64)) == spec['panel_design'], 'panel changed')
    return actual


@contextmanager
def contract():
    # These three modules share the historical study singleton. Never leave it
    # redirected during upstream validation (which reverifies DC01 itself).
    with patch.object(dc,'s',s), patch.object(audit,'s',s), patch.object(engine,'s',s):
        yield


def coverage(dest):
    counts = read(dest/'witness.json')['exposure']['boundary_witnessed']
    require(len(counts) == 256 and all(len(pair) == 2 and min(pair) > 0 for pair in counts),
            'missing witnessed row or seat')


def verify_group(spec, short, proof):
    with contract():
        records = dc.verify_group(spec,short,proof)
    if not short:
        for key in records:
            coverage(s.folder(False)/key)
    return records


def dependencies(spec, short):
    proof = s.upstream()
    if not short:
        verify_group(spec,True,proof)
        proof['canary'] = digest(s.folder(True)/'complete.json')
    return proof


def verify_train(pin, short=False):
    require((s.folder(short)/'complete.json').is_file(), 'missing closure')
    spec = s.freeze()
    require(mx.checksum(spec) == pin, 'wrong training pin')
    records = verify_group(spec, short, dependencies(spec,short))
    return {r['seed']:[r['endpoint'][k] for k in ('sha256','metadata_sha256')] for r in records.values()}


def launch(spec, short):
    folder = s.folder(short)
    s.guard()
    require(not folder.exists(), 'output already exists')
    deadline = time.monotonic()+(900 if short else 18000)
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
            require(mx.checksum(s.freeze()) == pin and (folder/'plan.json').read_bytes() == canonical(alloc), 'drift')
            panel.boundary(deadline,training=True)
            dest = folder/job['name']
            dest.mkdir()
            with (dest/'lineups.txt').open('xb') as stream:
                stream.write(rsp.table(s.rows(job)))
            cmd = [PYTHON,'-B','-u',s.ENGINE,'canary' if short else 'run',job['name'],pin,str(lock.fileno())]
            print('BR01 starting',job['name'],flush=True)
            with contract(), (dest/'train.log').open('xb') as log, patch.object(mx,'ENV',rsp.TRAIN_ENV), \
                    patch.object(mx,'guard',s.guard):
                mx.supervise(cmd,360 if short else 7200,fds=(lock.fileno(),),log=log,check=audit.progress(spec,job,dest))
                s.guard()
                record = audit.receipt(spec,job,dest)
            if not short:
                coverage(dest)
            require(all(r['endpoint']['sha256'] != record['endpoint']['sha256'] for r in records.values()),
                    'duplicate endpoint')
            mx.save(dest/'receipt.json',record)
            records[job['name']] = record
        require(mx.checksum(s.freeze()) == pin and dependencies(spec,short) == proof and
                (folder/'plan.json').read_bytes() == canonical(alloc), 'changed inputs or upstream')
        s.guard()
        mx.save(folder/'complete.json',mx.closure(folder,records))
        print(folder/'complete.json',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('mode',choices=('check','canary','verify-canary','run','verify','panel','verify-panel'))
    parser.add_argument('--pin')
    args = parser.parse_args()
    require(not any(k.startswith('BOPL') for k in os.environ) and os.getenv('NVIDIA_TF32_OVERRIDE') == '0',
            'need clean environment with TF32 off')
    if args.mode in ('verify','verify-canary'):
        print(canonical(verify_train(args.pin,args.mode=='verify-canary')).decode(),end='')
        return
    spec = s.freeze()
    train_pin = mx.checksum(spec)
    test = prospective(spec)
    panel_pin = mx.checksum(test)
    if args.mode == 'check':
        print(canonical(dict(training=train_pin,panel=panel_pin,schedule=test['panel']['schedule_sha256'],
                             games=test['panel']['games'],upstream=s.upstream())).decode(),end='')
        return
    def stop(signum,frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGALRM,stop)
    if args.mode in ('panel','verify-panel'):
        require(args.pin == panel_pin,'wrong panel pin')
        (panel.launch if args.mode=='panel' else panel.verify)(test,panel_pin,verify_train)
        print(panel.OUT/'summary.json')
    else:
        require(args.pin == train_pin,'wrong trainer pin')
        short = args.mode == 'canary'
        signal.alarm(900 if short else 18000)
        launch(spec,short)


if __name__=='__main__':
    main()
