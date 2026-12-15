"""KB18. Add Beam at first readiness after a natural Roll."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from unittest.mock import patch

import numpy as np

import kb16 as parent
import kb18_metrics as metrics
from kb16 import A, HERE, digest, h, k, need, runner, torch

OUT = A/'kb18'
BASE = 650000000
PARENT = 'f9a457bf4b66d1c2cbce97c7ae528bdeaea9365b459fe596b0a23f6a37617798'
SEAL = 'e7a22f5c57115f67869fc92cf5da45a8049e6039917d19985f5ddd7ff98aa388'
REPORT = '546a8e8979e401f81f21f09596d7197e1bd4fffd798054e213788114f9d39c18'
SCHEDULE = '378dfbcc7e7f646dab748707004abf5a40ff56b70fd53cb11b30068aaee2b7f6'
FILES = ('KB18.md', 'kb18.py', 'kb18_metrics.py', 'check_kb18.py', 'check_kb18_score.py',
         'test_kb18.py', 'test_check_kb18.py', 'test_check_kb18_score.py')


def design():
    with patch.multiple(parent, BASE=BASE, SCHEDULE=SCHEDULE):
        return parent.design()


def spec():
    source = parent.spec()
    need(digest(source) == PARENT and source == h.read(parent.OUT/'plan.json')
         and h.sha(parent.OUT/'complete.json') == SEAL and h.sha(parent.OUT/'report.json') == REPORT,
         'KB16 closure')
    files = dict(source['files'])
    for name in FILES:
        files[str((HERE/name).relative_to(h.ROOT))] = h.sha(HERE/name)
    return dict(source, study='KB18', parent=PARENT, kb16=SEAL, files=files, tasks=design(),
                env=dict(k.r.environment(OUT), BOPL_GPU_EVAL_LIB=str(k.LIB)))


def roots(tape, kit):
    # KB16 natural combination before any intervention. The parent of KB16
    # supplies the original trigger without computing an omission packet.
    r, _ = parent.parent.roots(tape, kit)
    roll, beam, platform = map(kit.index, (16, 28, 14))
    bits = np.full(len(r), 2 << beam, np.int32)
    x = tape[:150]
    if len(x) <= 32:
        return np.full_like(r, -1), bits
    lane = np.arange(len(r))
    time = np.arange(len(x))[:, None]
    ready = (time > r) & (x[:, :, 9+beam] == 1)
    t = ready.argmax(axis=0)
    candidate = x[t, lane]
    wrong_ids = (x[:, :, 6:9] != kit).any(axis=2)
    companion = (x[:, :, 12+beam] > 0) | (x[:, :, 12+platform] > 0)
    # Only IDs, timers, mask and the original packet are available at t.
    blocked = (time >= r) & (((time <= t) & wrong_ids) | ((time < t) & companion))
    eligible = ((r >= 0) & (x[r, lane, 12+roll] > 0) & ready.any(axis=0)
                & ~blocked.any(axis=0) & (candidate[:, 9:12].sum(axis=1) == 1)
                & (candidate[:, 22] == 65535) & (candidate[:, 2] == 0)
                & ((candidate[:, 1] & 14) == 0))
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
        print('excluded native replays matched, edits', int(actual.sum()), 'first', int(idx[actual].min()))


def main(args):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd() == h.ROOT and Path(sys.prefix) == A/'venv', 'python')
    need(not any(n.startswith('BOPL') for n in os.environ) and os.getenv('NVIDIA_TF32_OVERRIDE') == '0', 'env')
    torch.set_float32_matmul_precision('highest')
    k.guard()
    plan = spec()
    pin = digest(plan)
    if args == ['check']:
        import check_kb18
        check_kb18.validate_plan(plan, pin)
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
