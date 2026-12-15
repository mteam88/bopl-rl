"""KB14. Add one Roll request at decision 31, then play to termination."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import kb10 as runner
import kb13 as opening
import kb14_metrics as metrics
from kb10 import A, HERE, digest, h, k, need, torch

OUT = A/'kb14'
BASE = 644000000
PARENT = '5714795d44c2d99f90f98ab8ac5aa20a6e4648cc9979b62cc45d6e922810fdff'
SEAL = 'aefdd5c2a7ebde0460fb3221167035d219b554c0efb136ef86a725a1aeb306e1'
FULL = '619ff86cc7065e12834e388fe1403d6aab88e5a865004f32704cf96d56139584'
SCHEDULE = 'cc2eaf299def6faea84d50e1256c34b41b937c69a10ef8eccf135e1491b56986'
FILES = ('KB14.md', 'kb14.py', 'kb14_metrics.py', 'check_kb14.py', 'check_kb14_score.py',
         'test_kb14.py', 'test_kb14_metrics.py', 'test_check_kb14.py', 'test_check_kb14_score.py')


def design():
    tasks = []
    for i, rival in enumerate(k.RIVALS):
        for order, kit in enumerate(opening.metrics.ORDERS):
            kw = dict(h.settings('random', BASE+1000*i), pairs=124, n_slots=248, n_threads=1,
                      swap_kits=False, a_kits=[list(kit)]*124, b_kits=[k.r.COUNTER[0]]*124)
            encoded = k.r.sha256(bytes(k.native(kw, rival)[1])).hexdigest()
            tasks.append([f'{rival}_counter_{order}_mixed', 'mixed', rival, order, kw, encoded])
    need(digest(tasks) == SCHEDULE, 'assignment')
    return tasks


def spec():
    source = opening.spec()
    root = opening.OUT
    need(digest(source) == PARENT and h.read(root/'plan.json') == source and
         h.sha(root/'complete.json') == SEAL, 'KB13')
    done = h.read(root/'complete.json')
    need(done['pin'] == PARENT and done['report'] == h.sha(root/'report.json'), 'KB13 receipt')
    full = h.read(A/'kb10/plan.json')
    need(digest(full) == FULL and full['inputs'] == source['inputs'], 'full runner')
    files = dict(source['files'])
    for name, sha in full['files'].items():
        need(files.setdefault(name, sha) == sha, 'source conflict')
    need(all(h.sha(h.ROOT/f) == sha for f, sha in files.items()), 'source drift')
    for name in FILES:
        files[str((HERE/name).relative_to(h.ROOT))] = h.sha(HERE/name)
    for field in ('paths', 'models'):
        source[field] = {key:source[field][key] for key in ('mixed', *k.RIVALS)}
    return dict(source, study='KB14', parent=PARENT, kb13=SEAL, files=files, tasks=design(),
                env=dict(k.r.environment(OUT), BOPL_GPU_EVAL_LIB=str(k.LIB)))


def roots(tape, kit):
    # Eligibility ends at sampling, before either action takes effect at t=31.
    n = tape.shape[1]
    slot = kit.index(16)
    bits = np.full(n, 2 << slot, np.int32)
    if len(tape) <= 31:
        return np.full(n, -1), bits
    row = tape[31]
    eligible = ((row[:, 22] == 65535) & (row[:, 2] == 0) & (row[:, 6:9] == kit).all(1)
                & (row[:, 9+slot] == 1) & ~(tape[:32, :, 1] & 14).any(0)
                & ~tape[:31, :, 12:15].any((0, 2)))
    return np.where(eligible, 31, -1), bits


def excluded(plan):
    models = k.actors(plan['paths'])
    players = [models[key]['actor'] for key in ('mixed', 'r2')]
    kw = dict(plan['tasks'][-1][4], seed_base=BASE+600000)
    with TemporaryDirectory() as tmp:
        lib = k.library(Path(tmp))
        base = runner.collect(lib, kw, 'r2', players, steps=160)
        early = runner.collect(lib, kw, 'r2', players, base=base, steps=160)
        idx, _ = roots(base['tape'], kw['a_kits'][0])
        need((idx == 31).any(), 'excluded support')
        for game in (base, early):
            runner.replay_check(lib, kw, 'r2', game, steps=160)
        print('excluded native replays matched, edits', int((idx == 31).sum()))


def main(args):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd() == h.ROOT and Path(sys.prefix) == A/'venv', 'python')
    need(not any(n.startswith('BOPL') for n in os.environ) and os.getenv('NVIDIA_TF32_OVERRIDE') == '0', 'env')
    torch.set_float32_matmul_precision('highest')
    k.guard()
    plan = spec()
    pin = digest(plan)
    if args == ['check']:
        import check_kb14
        check_kb14.validate_plan(plan, pin)
        k.actors(plan['paths'])
        print(pin)
        return
    # KB10's fixed-lane sampler keeps jump and replaces ability bits after sampling.
    # No ability was pressed here, so replacement adds exactly the Roll bit.
    with patch.object(runner, 'spec', spec), patch.multiple(runner, OUT=OUT, roots=roots, metrics=metrics):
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
