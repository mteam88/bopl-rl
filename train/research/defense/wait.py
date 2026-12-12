"""Wait on the exact teacher process. No torch/CUDA import until after exit."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import select
import subprocess


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('pid', type=int)
    ap.add_argument('invocation')
    ap.add_argument('pin')
    args = ap.parse_args()
    runner = Path(__file__).resolve().with_name('trial.py')
    original = sha256(runner.read_bytes()).digest()
    fd = os.pidfd_open(args.pid)
    try:
        current = subprocess.check_output(['systemctl','--user','show','bopl-teacher01',
                                           '-p','MainPID','-p','InvocationID'], text=True, timeout=10)
        if set(current.splitlines()) != {f'MainPID={args.pid}', f'InvocationID={args.invocation}'}:
            raise RuntimeError('teacher process changed')
        print('Waiting on Tch01', args.invocation, flush=True)
        select.select([fd], [], [])
    finally:
        os.close(fd)
    if original != sha256(runner.read_bytes()).digest():
        raise RuntimeError('runner changed')
    env = dict(HOME=os.environ['HOME'], PATH='/usr/local/bin:/usr/bin:/bin', CUDA_VISIBLE_DEVICES='0',
               NVIDIA_TF32_OVERRIDE='0', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               RAYON_NUM_THREADS='1', PYTHONNOUSERSITE='1')
    py = 'native/artifacts/rl/venv/bin/python'
    os.execve(py, [py,'-B','-u',str(runner),'run','--pin',args.pin], env)


if __name__ == '__main__':
    main()
