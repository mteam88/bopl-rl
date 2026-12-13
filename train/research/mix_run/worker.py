"""One fresh FM01 worker. No evaluator imports, retry, resume or caller-supplied CLI."""
import fcntl
import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dc_run import engine as dc
from mix_run import study as s, engine
from mix_run.study import A, mx, canonical, read, require


def inherited_lock(fd):
    path = A/'research-gpu.lock'
    require(not path.is_symlink() and path.is_file() and os.path.samestat(os.fstat(fd),path.stat()),
            'missing GPU lock')
    # Linux flock is shared by inherited descriptors, not fresh opens. A
    # second open must find an exclusive holder before we test the passed fd.
    with path.open('rb') as probe:
        try:
            fcntl.flock(probe,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise ValueError('GPU lock was not held exclusively')
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)


def worker(mode, key, pin, allocation, fd):
    s.runtime(True, worker=True)
    require(mode in ('canary','run') and all(os.getenv(k) == v for k,v in s.TRAIN_ENV.items())
            and not any(k.startswith('BOPL') and k not in s.TRAIN_ENV for k in os.environ), 'worker mode or env')
    inherited_lock(int(fd))
    short = mode == 'canary'
    root = s.folder(short)
    path = root/'plan.json'
    s.pinned(path,allocation)
    plan = read(path)
    spec = plan['spec']
    proof = s.worker_proof()
    if not short:
        canary = s.folder(True)
        prior = mx.allocation(spec,proof)
        seal = s.pinned(canary/'complete.json',plan['upstream'].get('canary'))
        s.pinned(canary/'plan.json',mx.checksum(prior))
        records = {j.key:read(j.dest/'receipt.json') for j in s.jobs(True)}
        require((canary/'complete.json').read_bytes() == canonical(mx.closure(canary,records)), 'canary allocation')
        proof = dict(proof,canary=seal)
    require(plan['pin'] == pin == mx.checksum(spec) and path.read_bytes() == canonical(mx.allocation(spec,proof))
            and not os.path.lexists(root/'complete.json'), 'wrong or closed allocation')
    s.check_sources(spec)
    jobs = s.jobs(short)
    group = spec['canary' if short else 'trials']
    require(canonical(group) == canonical([job.contract() for job in jobs]), 'unplanned training')
    i, = (n for n,j in enumerate(jobs) if j.key == key)
    job = jobs[i]
    log = job.dest/'train.log'
    require(all((j.dest/'receipt.json').is_file() for j in jobs[:i])
            and not any(os.path.lexists(j.dest) for j in jobs[i+1:]) and not job.dest.is_symlink()
            and set(job.dest.iterdir()) == {log} and not log.is_symlink() and log.is_file()
            and log.stat().st_size == 0, 'worker order or existing attempt')
    s.guard()
    s.pinned(path,allocation)
    mx.save(job.dest/'attempt.json',s.attempt(job,allocation))
    t,_ = dc.trainer()
    with patch.object(sys,'argv',group[i]['argv'][3:]):
        engine.train(t,job,group[i])


if __name__ == '__main__':
    worker(*sys.argv[1:])
