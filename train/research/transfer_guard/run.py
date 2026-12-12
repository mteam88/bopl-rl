"""Extra release guards only for the frozen TX01. No queueing or alternate scoring."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from device_yield import idle
from response_transfer import transfer as tx
from response.run import digest, require

PIN = '9af65666e82d7fbf56b71f9c26cd7aba107da8b773ed13a48cf912563c6f26f4'
IDLE_SHA = '1929904ae2c6865bf4e4203c5570cb350b2c678db0aada3420e74f915219325c'
SCRIPT = Path(__file__).resolve()


def snapshot():
    inputs, spec, plan = tx.freeze()
    require(tx.d.checksum(inputs) == PIN, 'TX01 drift')
    return tx.upstream(spec, plan)


def release(sha):
    original_guard, preflight, save = tx.rsp.guard, tx.rsp.preflight, tx.d.save

    def guard():
        original_guard()
        for folder in (tx.p.A/'horizon01/panel',tx.d.OUT,tx.OUT):
            require(not (folder/'PAUSE').exists(), f'paused: {folder}')
        require(digest(idle.SOURCE) == IDLE_SHA and digest(SCRIPT) == sha, 'launcher drift')

    guard()
    require(not tx.OUT.exists() and tx.gpu._LIB is None, 'nonfresh output or evaluator')
    before = snapshot()
    checked = False

    def reserve(*, allow_self=False):
        nonlocal checked
        guard()
        if not allow_self:
            require(not checked and not tx.OUT.exists(), 'duplicate reservation')
            require(snapshot() == before, 'upstream drift at reservation')
            checked = True
        require(checked, 'unverified reservation')
        idle.check(preflight, allow_self=allow_self)  # every check calls the augmented guard

    def publish(path, data):
        guard()
        require(checked, 'no reservation')
        save(path, data)

    # The original run takes the lock then calls preflight() before mkdir/device.
    # It already recomputes the complete upstream proof again before publication.
    with patch.object(tx.rsp, 'guard', guard), patch.object(tx.rsp, 'preflight', reserve), \
            patch.object(tx.d, 'save', publish):
        tx.run(PIN, before)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('mode', choices=['check','run'])
    parser.add_argument('--sha')
    args = parser.parse_args()
    if args.mode == 'check':
        print(PIN, digest(SCRIPT), snapshot()['gate_sha256'])
    else:
        require(__debug__ and args.sha == digest(SCRIPT), 'explicit launcher SHA required')
        release(args.sha)
        print(tx.OUT/'summary.json')
