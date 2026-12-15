"""KB15. Remove the other ability presses once on a naturally sampled Roll start."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from unittest.mock import patch

import numpy as np

import kb14 as parent
import kb15_metrics as metrics
from kb14 import A, HERE, digest, h, k, need, runner, torch

OUT = A/'kb15'
BASE = 645000000
PARENT = '26438da48fdaf4e6c775774d2731f8c0ca6ad0950b008c3a7197f2e2d78f8a04'
SEAL = 'd41df0b63707b922402e023d59de35abb6d03dbf32b09c8c9b6566d92c4eb29e'
REPORT = '9b8a253c5f316f8d1ea9a25e8c395a33d823efef29e2d4121e85f0e9e2d042e2'
SCHEDULE = '80f2dccddef321590325bdf4228d34053245e83f3200bf9983697d8ac1f55097'
FILES = ('KB15.md', 'kb15.py', 'kb15_metrics.py', 'check_kb15.py', 'check_kb15_score.py',
         'test_kb15.py', 'test_check_kb15.py', 'test_check_kb15_score.py')


def design():
    with patch.multiple(parent, BASE=BASE, SCHEDULE=SCHEDULE):
        return parent.design()


def spec():
    source = parent.spec()
    need(digest(source) == PARENT and source == h.read(parent.OUT/'plan.json')
         and h.sha(parent.OUT/'complete.json') == SEAL and h.sha(parent.OUT/'report.json') == REPORT,
         'KB14 closure')
    files = dict(source['files'])
    for name in FILES:
        files[str((HERE/name).relative_to(h.ROOT))] = h.sha(HERE/name)
    return dict(source, study='KB15', parent=PARENT, kb14=SEAL, files=files, tasks=design(),
                env=dict(k.r.environment(OUT), BOPL_GPU_EVAL_LIB=str(k.LIB)))


def roots(tape, kit):
    slot = kit.index(16)
    bit = 2 << slot
    n = tape.shape[1]
    bits = np.full(n, bit, np.int32)
    x = tape[:60]
    if len(x) <= 31:
        return np.full(n, -1), bits
    # Never skip an earlier disqualifying request to find a later match.
    requested = (x[:, :, 1] & 14) != 0
    t = requested.argmax(0)
    row = x[t, np.arange(n)]
    before = np.arange(len(x))[:, None] < t
    eligible = ((t >= 31) & (row[:, 22] == 65535) & (row[:, 2] == 0)
                & (row[:, 6:9] == kit).all(1) & (row[:, 9+slot] == 1)
                & (row[:, 9:12].sum(1) == 1) & ((row[:, 1] & bit) != 0)
                & ((row[:, 1] & (14 ^ bit)) != 0)
                & ~(before & x[:, :, 12:15].any(2)).any(0))
    return np.where(eligible, t, -1), bits


def excluded(plan):
    models = k.actors(plan['paths'])
    players = [models[key]['actor'] for key in ('mixed', 'r2')]
    kw = dict(plan['tasks'][-1][4], seed_base=BASE+600000)
    with TemporaryDirectory() as tmp:
        lib = k.library(Path(tmp))
        base = runner.collect(lib, kw, 'r2', players, steps=160)
        early = runner.collect(lib, kw, 'r2', players, base=base, steps=160)
        idx, _ = roots(base['tape'], kw['a_kits'][0])
        actual = np.any(base['tape'][:, :, 1] != early['tape'][:, :, 1], axis=0)
        need((idx >= 0).any() and np.array_equal(actual, idx >= 0), 'excluded support')
        for game in (base, early):
            runner.replay_check(lib, kw, 'r2', game, steps=160)
        print('excluded native replays matched, edits', int(actual.sum()), 'at 31', int((idx == 31).sum()))


def main(args):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd() == h.ROOT and Path(sys.prefix) == A/'venv', 'python')
    need(not any(n.startswith('BOPL') for n in os.environ) and os.getenv('NVIDIA_TF32_OVERRIDE') == '0', 'env')
    torch.set_float32_matmul_precision('highest')
    k.guard()
    plan = spec()
    pin = digest(plan)
    if args == ['check']:
        import check_kb15
        check_kb15.validate_plan(plan, pin)
        k.actors(plan['paths'])
        print(pin)
        return
    # 'spec' is a reserved keyword of patch.multiple, so bind it separately.
    with patch.object(runner, 'spec', spec), patch.multiple(runner, OUT=OUT, roots=roots, metrics=metrics):
        need(runner.launch.__globals__['spec'] is spec and runner.verify.__globals__['spec'] is spec,
             'plan binding')
        need(runner.collect.__globals__['roots'] is roots and runner.records.__globals__['roots'] is roots,
             'trigger binding')
        if args == ['excluded']:
            excluded(plan)
        elif args == ['launch', pin]:
            need(not OUT.exists() and not OUT.is_symlink(), 'reserved')
            runner.launch(plan, pin)
        else:
            need(len(args) == 3 and args[:2] == ['verify', pin], 'arguments')
            runner.verify(plan, pin, args[2])


if __name__ == '__main__':
    main(sys.argv[1:])
