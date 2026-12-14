"""KB11. Remove only the Meteor bit on the decision following a natural cast."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import kb10 as q
from kb10 import k, h, digest, need, torch, HERE, A
import kb11_metrics as metrics

OUT = A/'kb11'
BASE = 639000000
PARENT = '619ff86cc7065e12834e388fe1403d6aab88e5a865004f32704cf96d56139584'
SEAL = '7a762d6ca6d7bb6698281436062339d33eb728648b41da4d272d8448264038d5'
SCHEDULE = '49557790e41213932f665c71916399ac6915502aa18471421bcc2d3ed41abd31'
FILES = ('KB11.md', 'kb11.py', 'kb11_metrics.py', 'check_kb11.py', 'check_kb11_score.py',
         'test_kb11.py', 'test_check_kb11.py', 'test_check_kb11_score.py')
original_spec = q.spec


def design():
    with patch.multiple(q, BASE=BASE, SCHEDULE=SCHEDULE):
        return q.design()


def spec():
    root = A/'kb10'
    with patch.object(q, 'OUT', root):
        plan = original_spec()
    need(digest(plan) == PARENT and h.read(root/'plan.json') == plan and
         h.sha(root/'complete.json') == SEAL, 'KB10')
    receipt = h.read(root/'complete.json')
    need(receipt['pin'] == PARENT and receipt['report'] == h.sha(root/'report.json'), 'receipt')
    for name in FILES:
        path = HERE/name
        plan['files'][str(path.relative_to(h.ROOT))] = h.sha(path)
    return dict(plan, study='KB11', parent=PARENT, kb10=SEAL, tasks=design(),
                env=dict(k.r.environment(OUT), BOPL_GPU_EVAL_LIB=str(k.LIB)))


def roots(tape, kit):
    # Never scan beyond the first KB09 contest for a more favorable opportunity.
    index, _, _ = q.prior.roots(tape, kit)
    m, d = kit.index(20), kit.index(2)
    t = index + 1
    lane = np.arange(len(index))
    start = tape[index, lane, 12:15]
    row = tape[np.minimum(t, len(tape)-1), lane]
    code = row[:, 1]
    meteor, dash = 2 << m, 2 << d
    use = ((index >= 0) & (t < len(tape)) & (start[:, m] == 1) & (start.sum(1) == 1)
           & (row[:, 6:9] == kit).all(1) & (row[:, 2] == 0) & (row[:, 22] > 0)
           & ((code & meteor) != 0) & ((code & dash) != 0)
           & (((row[:, 22] >> (code & (15 ^ meteor))) & 1) != 0))
    # Choose restores the original jump. Keep every non-Meteor ability bit.
    return np.where(use, t, -1), code & (14 ^ meteor)


def collect(lib, kw, rival, actors=None, base=None, replay=None, steps=2700):
    if base is not None:
        idx, bits = roots(base['tape'], kw['a_kits'][0])
        actors = [q.prior.Choose(actors[0], base['tape'], idx, bits), actors[1]]
    with patch.object(q.full, 'drill_flags', lambda obs, row, kit: -1):
        game = q.full.play(lib, kw, rival, actors=actors, replay=replay, steps=steps)
    del game['active']
    if base is not None:
        q.prior.compare(base, game, idx, bits)
    return game


def excluded(plan):
    models = k.actors(plan['paths'])
    actors = [models[key]['actor'] for key in ('mixed', 'r2')]
    kit = [20, 2, 9]
    kw = dict(h.settings('random', BASE+600000), pairs=124, n_slots=248, n_threads=1,
              swap_kits=False, a_kits=[kit]*124, b_kits=[k.r.COUNTER[1]]*124)
    with TemporaryDirectory() as tmp:
        lib = k.library(Path(tmp))
        base = collect(lib, kw, 'r2', actors, steps=160)
        release = collect(lib, kw, 'r2', actors, base=base, steps=160)
        idx, _ = roots(base['tape'], kit)
        need((idx >= 0).any(), 'excluded support')
        for game in (base, release):
            q.replay_check(lib, kw, 'r2', game, steps=160)
        print('excluded native replays matched, edits', int((idx >= 0).sum()))


def records(plan, hashes, lib=None):
    expected = {name+'_'+key for name, *_ in plan['tasks'] for key in metrics.ARMS}
    need(len(expected) == 24 and set(hashes) == expected == {p.stem for p in OUT.glob('*.npz')}, 'archives')
    for name, _, rival, order, kw, encoded in plan['tasks']:
        meta, tasks = k.native(kw, rival)
        need(k.r.sha256(bytes(tasks)).hexdigest() == encoded, 'assignment')
        kit = kw['a_kits'][0]
        arms = {}
        for key in metrics.ARMS:
            k.guard()
            stem = name+'_'+key
            path = OUT/(stem+'.npz')
            need(h.sha(path) == hashes[stem], 'digest')
            with np.load(path, allow_pickle=False) as raw:
                need(sorted(raw.files) == ['result', 'tape', 'ticks'], 'archive')
                data = arms[key] = dict(raw)
            tape, ticks, result = (data[field] for field in ('tape', 'ticks', 'result'))
            need(tape.shape == (2700, 248, 24) and ticks.shape == result.shape == (248,) and
                 all(x.dtype == np.int32 for x in (tape, ticks, result)), 'layout')
            need(((ticks > 0) & (ticks <= 10800)).all() and np.isin(result, [0, 1, 2]).all()
                 and (result[ticks == 10800] == 2).all(), 'outcome')
            live = np.arange(2700)[:, None]*4 < ticks
            need((tape[~live] == -1).all() and (tape[live, 12:22] >= 0).all(), 'tape')
            for seat in range(2):
                aim, code, hold = tape[live, 3*seat:3*seat+3].T
                need(((aim >= 0) & (aim < 256) & (code >= 0) & (code < 16) & (hold >= 0) & (hold < 5)).all()
                     and ((tape[live, 22+seat] >> code) & 1).all(), 'packet')
            if lib is not None:
                q.replay_check(lib, kw, rival, data)
        idx, bits = roots(arms['base']['tape'], kit)
        q.prior.compare(arms['base'], arms['release'], idx, bits)
        for j, m in enumerate(meta):
            games = {}
            for key, data in arms.items():
                n = int(data['ticks'][j])
                games[key] = dict(ticks=n, outcome=q.old.OUTCOMES[data['result'][j]],
                                  tape=data['tape'][:(n+3)//4, j])
            yield dict(map=m['map'], side=m['side'], rival=rival, kit=kit, order=order,
                       root=int(idx[j]), **games)


def main(args):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd() == h.ROOT and Path(sys.prefix) == A/'venv', 'python')
    need(not any(n.startswith('BOPL') for n in os.environ) and os.getenv('NVIDIA_TF32_OVERRIDE') == '0', 'env')
    torch.set_float32_matmul_precision('highest')
    k.guard()
    plan = spec()
    pin = digest(plan)
    # "spec" is a reserved argument to patch.multiple.
    with patch.object(q, 'spec', spec), patch.multiple(q, OUT=OUT, collect=collect, records=records, metrics=metrics):
        need(q.launch.__globals__['spec'] is spec and q.verify.__globals__['records'] is records, 'binding')
        if args == ['excluded']:
            excluded(plan)
        elif args == ['check']:
            import check_kb11
            check_kb11.validate_plan(plan, pin)
            k.actors(plan['paths'])
            print(pin)
        elif args == ['launch', pin]:
            q.launch(plan, pin)
        else:
            need(len(args) == 3 and args[:2] == ['verify', pin], 'arguments')
            q.verify(plan, pin, args[2])


if __name__ == '__main__':
    main(sys.argv[1:])
