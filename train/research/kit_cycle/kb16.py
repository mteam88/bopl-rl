"""KB16. Omit Roll alone at a naturally sampled opening combination."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from unittest.mock import patch

import numpy as np

import kb15 as parent
import kb16_metrics as metrics
from kb15 import A, HERE, digest, h, k, need, runner, torch

OUT = A/'kb16'
BASE = 648000000
PARENT = '11ddba3681d90730fbb9c169603c36f5551efa2a4c9dfac5beacfaa1ac351afc'
SEAL = '7faaddfe26774febe2fabec48f144c9dba8c28fa46b36c6e0c4898a97957b8b9'
REPORT = '55f669c48b227decdf8617545af4d70d03308f8dfdf7f51a9a9ee7f2400cada2'
SCHEDULE = '1f8c3676858ec86d04145f41db6ea3747184ff76e79b5f5417849b8a4f5ae44e'
FILES = ('KB16.md', 'kb16.py', 'kb16_metrics.py', 'check_kb16.py', 'check_kb16_score.py',
         'test_kb16.py', 'test_check_kb16.py', 'test_check_kb16_score.py')


def design():
    with patch.multiple(parent, BASE=BASE, SCHEDULE=SCHEDULE):
        return parent.design()


def spec():
    source = parent.spec()
    need(digest(source) == PARENT and source == h.read(parent.OUT/'plan.json')
         and h.sha(parent.OUT/'complete.json') == SEAL and h.sha(parent.OUT/'report.json') == REPORT,
         'KB15 closure')
    files = dict(source['files'])
    for name in FILES:
        files[str((HERE/name).relative_to(h.ROOT))] = h.sha(HERE/name)
    return dict(source, study='KB16', parent=PARENT, kb15=SEAL, files=files, tasks=design(),
                env=dict(k.r.environment(OUT), BOPL_GPU_EVAL_LIB=str(k.LIB)))


def roots(tape, kit):
    # Choose restores jump from the original draw and accepts a per-lane
    # combination of ability bits. Retain all sampled companions.
    idx, roll = parent.roots(tape, kit)
    take = np.flatnonzero(idx >= 0)
    bits = np.zeros_like(roll)
    bits[take] = tape[idx[take], take, 1] & (14 ^ roll[take])
    need((bits[take] > 0).all(), 'missing companion')
    return idx, bits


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
        import check_kb16
        check_kb16.validate_plan(plan, pin)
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
