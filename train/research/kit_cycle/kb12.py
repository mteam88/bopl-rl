"""Fresh terminal replication of KB11 in the two Meteor-first orders."""
import os
from pathlib import Path
import sys
from unittest.mock import patch

import kb11 as prior
from kb11 import A, HERE, digest, h, k, need, q, torch
import kb12_metrics as metrics

OUT = A/'kb12'
PARENT = '4e6de1cafa20ccc857c75f88e42e6e8a4e40b963cb19c2e2770bb0f9ea715df0'
SEAL = 'bd6b55cbdd2d3249b2a8ab502828b29ccf90ef0927f5580919170cdaa89e5c2c'
SCHEDULE = '671718b6a25778af380c01fdd0e1a55e1cc65a693a6c0587b1391661c48be837'
PANELS = ('84157750a7ea42c9123fff63a1baf62f7067257671977e45b7b65fa78f0938b8',
          '71de0133b0dd7b9f66b2ac53e55f4f2bf2200cf2d99a1b40f6695d178069a569',
          'f1692e2abd4a2c20e5ffc0046d04cf150e72bbd734298b847e8c2f7f5544df2b')
FILES = ('KB12.md', 'kb12.py', 'kb12_metrics.py', 'check_kb12.py',
         'test_kb12.py', 'test_kb12_metrics.py', 'test_check_kb12.py')


def design():
    tasks = []
    for panel, expected in enumerate(PANELS):
        with patch.multiple(prior, BASE=640000000+10000*panel, SCHEDULE=expected):
            full = prior.design()
        for name, pilot, rival, order, kw, encoded in full:
            if order in (2, 3):
                tasks.append([f'p{panel}_{name}', pilot, rival, order, kw, encoded])
    need(len(tasks) == 12 and digest(tasks) == SCHEDULE, 'assignment')
    return tasks


def spec():
    plan = prior.spec()
    root = prior.OUT
    need(digest(plan) == PARENT and h.read(root/'plan.json') == plan and
         h.sha(root/'complete.json') == SEAL, 'KB11')
    receipt = h.read(root/'complete.json')
    need(receipt['pin'] == PARENT and receipt['report'] == h.sha(root/'report.json'), 'receipt')
    for name in FILES:
        path = HERE/name
        plan['files'][str(path.relative_to(h.ROOT))] = h.sha(path)
    return dict(plan, study='KB12', parent=PARENT, kb11=SEAL, tasks=design(),
                env=dict(k.r.environment(OUT), BOPL_GPU_EVAL_LIB=str(k.LIB)))


def records(plan, hashes, lib=None):
    # Each frozen reader batch yields 248 consecutive lanes in task order.
    labels = ((name, rival, order, kw['seed_base']) for name, _, rival, order, kw, _ in plan['tasks']
              for _lane in range(248))
    with patch.object(prior, 'OUT', OUT):
        for label, row in zip(labels, prior.records(plan, hashes, lib), strict=True):
            name, rival, order, seed = label
            panel = (seed-640000000)//10000
            need(name == f'p{panel}_{rival}_{order}_mixed' and
                 (rival, order) == (row['rival'], row['order']), 'panel')
            yield dict(row, panel=panel)


def main(args):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd() == h.ROOT and Path(sys.prefix) == A/'venv', 'python')
    need(not any(n.startswith('BOPL') for n in os.environ) and os.getenv('NVIDIA_TF32_OVERRIDE') == '0', 'env')
    torch.set_float32_matmul_precision('highest')
    k.guard()
    plan = spec()
    pin = digest(plan)
    if args == ['check']:
        import check_kb12
        check_kb12.validate_plan(plan, pin)
        k.actors(plan['paths'])
        print(pin)
        return
    if args == ['excluded']:
        with patch.object(prior, 'BASE', 640000000):
            prior.excluded(plan)
        return
    with patch.object(q, 'spec', spec), patch.multiple(q, OUT=OUT, collect=prior.collect,
                                                       records=records, metrics=metrics):
        need(q.launch.__globals__['spec'] is spec and q.verify.__globals__['records'] is records, 'binding')
        if args == ['launch', pin]:
            q.launch(plan, pin)
        else:
            need(len(args) == 3 and args[:2] == ['verify', pin], 'arguments')
            q.verify(plan, pin, args[2])


if __name__ == '__main__':
    main(sys.argv[1:])
