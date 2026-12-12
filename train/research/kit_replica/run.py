"""KX02: one fresh, non-resumable KX transfer screen. No outcomes on check."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from device_yield import idle
from kit_transfer import kit_transfer as original
from response.run import canonical, digest, require

KX01 = '130c005317c28cd5795e79733722f51f287fa2af6fba028ea76ed92c768c3a9a'
BASE = 497_000_000
OUT = original.p.A / 'kit_transfer02'
AMENDMENT = (HERE/'run.py', HERE/'README.md', idle.SOURCE)


def fixtures():
    for block, track, kw in original.fixtures():
        yield block, track, dict(kw, seed_base=BASE + 1000*block)


# Reuse the exact frozen launcher, batch validation and scoring in a private
# namespace. The original's input digest must NEVER see amended fixtures/ENV.
def replica():
    source = spec_from_file_location('_kx02', original.__file__)
    module = module_from_spec(source)
    source.loader.exec_module(module)
    module.OUT = OUT
    module.ENV = dict(original.ENV, BOPL_RL_LOG_DIR=str(OUT/'logs'))
    module.fixtures = fixtures
    score = module.report

    def report(folder, pin, proof):
        return dict(score(folder, pin, proof), protocol='KX02', original_pin=KX01)

    module.report = report
    return module


trial = replica()


def amendment():
    return {str(path.relative_to(original.p.ROOT)): digest(path) for path in AMENDMENT}


def freeze():
    old, _, _ = original.freeze()  # design only; never open the aborted trial
    require(original.d.checksum(old) == KX01, 'original KX01 design drift')
    inputs, spec, plan = trial.freeze()
    require(inputs['audit'] == old['audit'] and inputs['schedule_sha256'] != old['schedule_sha256'],
            'wrong KX02 fixture change')
    inputs.update(protocol='KX02', original_pin=KX01, amendment=amendment())
    return inputs, spec, plan


def snapshot(pin):
    inputs, spec, plan = freeze()
    require(original.d.checksum(inputs) == pin, 'KX02 pin mismatch')
    return original.upstream(spec, plan)


def release(pin):
    rsp = original.rsp
    base_guard, preflight = rsp.guard, rsp.preflight
    files = amendment()

    def guard():
        base_guard()
        for folder in (trial.p.A/'horizon01/panel', trial.d.OUT, trial.OUT):
            require(not (folder/'PAUSE').exists(), f'paused: {folder}')
        require(amendment() == files, 'amendment drift')

    def reserve(*, allow_self=False):
        if not allow_self:
            require(not trial.OUT.exists() and trial.p.gpu._LIB is None, 'nonfresh output or evaluator')
        idle.check(preflight, allow_self=allow_self)  # calls augmented guard on every retry

    def revalidate(expected, before):
        require(snapshot(expected) == before, 'D01 provenance drift')

    guard()
    require(not trial.OUT.exists() and trial.p.gpu._LIB is None, 'nonfresh output or evaluator')
    proof = snapshot(pin)
    # trial.run owns the nonblocking lock, revalidates under it before mkdir
    # and after play, and checks PAUSE again before publishing the closure.
    with patch.object(rsp, 'guard', guard), patch.object(rsp, 'preflight', reserve), \
            patch.object(trial, 'revalidate', revalidate):
        trial.run(pin, proof)


def verify(pin):
    summary = trial.OUT/'summary.json'
    require(summary.is_file(), 'no completed KX02')
    data = canonical(trial.report(trial.OUT, pin, snapshot(pin)))
    require(summary.read_bytes() == data, 'KX02 summary drift')
    return digest(summary)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument('mode', choices=('check', 'verify', 'run'))
    ap.add_argument('--pin')
    args = ap.parse_args()
    if args.mode == 'check':
        inputs, _, _ = freeze()
        print(canonical(dict(pin=original.d.checksum(inputs), **inputs)).decode(), end='')
    else:
        require(__debug__ and args.pin and len(args.pin) == 64, 'explicit KX02 pin required')
        if args.mode == 'run':
            release(args.pin)
            print(trial.OUT/'summary.json')
        else:
            print(verify(args.pin))
