"""KB10. One legal slot-priority choice on fresh complete games, both policies reacting."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import kb06 as full
import kb08 as opening
import kb09 as prior
import kb10_metrics as metrics
from kb04 import A, HERE, RIVALS, digest, h, need, torch
from kb06 import k, old

OUT = A/'kb10'
BASE = 637000000
PARENT = '95172cc51fa89bb0339a268a13abd34130c3a4e47556074e8b2e1e7dcd4fadce'
SEAL = 'af3b33f4a6ee1bde96cb4c12e02b97dcf2b9db8595f1aa0faed6ef920eab3783'
SCHEDULE = '452ea6884cced9d3b900b215cce133c9ddbf5e7bd2c11872f7dded8a6e7bd569'
FILES = ('KB10.md','kb10.py','kb10_metrics.py','check_kb10.py','check_kb10_score.py',
         'test_kb10.py','test_check_kb10.py','test_check_kb10_score.py','kb06.py',
         'kb06_trigger.py','kb06_metrics.py','check_kb06.py','check_kc09.py','check_kc10.py',
         'drill_exit.py','kb04_follow.py')


def design():
    with patch.multiple(opening, BASE=BASE, PILOTS=('mixed',), SCHEDULE=SCHEDULE):
        return opening.design()


def spec():
    parent = prior.plan()
    need(digest(parent) == PARENT and parent == h.read(prior.OUT/'plan.json') and
         h.sha(prior.OUT/'complete.json') == SEAL, 'KB09')
    receipt = h.read(prior.OUT/'complete.json')
    need(receipt['pin'] == PARENT and receipt['report'] == h.sha(prior.OUT/'report.json'), 'KB09 receipt')
    plan = h.read(opening.OUT/'plan.json')
    need(digest(plan) == prior.PARENT, 'KB08')
    files = dict(plan['files'])
    files.update(parent['files'])
    for name in FILES:
        files[str((HERE/name).relative_to(h.ROOT))] = h.sha(HERE/name)
    for field in ('paths', 'models'):
        plan[field] = {key:plan[field][key] for key in ('mixed', *RIVALS)}
    return dict(plan, study='KB10', parent=PARENT, kb09=SEAL, tasks=design(), files=files,
                env=dict(k.r.environment(OUT), BOPL_GPU_EVAL_LIB=str(k.LIB)))


def roots(tape, kit):
    index, bits, _ = prior.roots(tape, kit)
    # Physical slot bits are 2, 4, 8. The smaller one is earlier, irrespective of ability ID.
    return index, np.minimum(bits['dash'], bits['other'])


def collect(lib, kw, rival, actors=None, base=None, replay=None, steps=2700):
    if base is not None:
        index, bit = roots(base['tape'], kw['a_kits'][0])
        actors = [prior.Choose(actors[0], base['tape'], index, bit), actors[1]]
    # KB06's extra Drill sensor has no meaning on Rock / Meteor / Dash.
    # Pass no KB06 intervention. The KB09 wrapper above edits after sampling.
    with patch.object(full, 'drill_flags', lambda obs, row, kit: -1):
        data = full.play(lib, kw, rival, actors=actors, replay=replay, steps=steps)
    del data['active']
    if base is not None:
        prior.compare(base, data, index, bit)
    return data


def replay_check(lib, kw, rival, game, steps=2700):
    restored = collect(lib, kw, rival, replay=game['tape'], steps=steps)
    need(all(np.array_equal(v, restored[key]) for key, v in game.items()), 'native replay')


def excluded(plan):
    models = k.actors(plan['paths'])
    players = [models[x]['actor'] for x in ('mixed', 'r2')]
    kit = [9, 2, 20]
    kw = dict(h.settings('random', BASE+600000), pairs=124, n_slots=248, n_threads=1,
              swap_kits=False, a_kits=[kit]*124, b_kits=[k.r.COUNTER[1]]*124)
    with TemporaryDirectory() as tmp:
        lib = k.library(Path(tmp))
        base = collect(lib, kw, 'r2', players, steps=160)
        early = collect(lib, kw, 'r2', players, base=base, steps=160)
        idx, bit = roots(base['tape'], kit)
        need(set(bit[idx >= 0]) == {2, 4}, 'both priorities')
        for game in (base, early):
            replay_check(lib, kw, 'r2', game, steps=160)
        print('excluded native replays matched, edits by retained slot', np.bincount(bit[idx >= 0]).tolist())


def records(plan, hashes, lib=None):
    expected = {name+'_'+arm for name, *_ in plan['tasks'] for arm in metrics.ARMS}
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
                replay_check(lib, kw, rival, data)
        idx, bit = roots(arms['base']['tape'], kit)
        prior.compare(arms['base'], arms['early'], idx, bit)
        for j, m in enumerate(meta):
            games = {}
            for key, data in arms.items():
                n = int(data['ticks'][j])
                games[key] = dict(ticks=n, outcome=old.OUTCOMES[data['result'][j]],
                                  tape=data['tape'][:(n+3)//4, j])
            yield dict(map=m['map'], side=m['side'], rival=rival, kit=kit, order=order,
                       root=int(idx[j]), **games)


def launch(plan, pin):
    models = k.actors(plan['paths'])
    k.guard()
    need(plan == spec() and digest(plan) == pin, 'reservation')
    OUT.mkdir(mode=0o700)
    h.save(OUT/'plan.json', plan)
    lib = k.library(OUT)
    hashes = {}
    for name, pilot, rival, _, kw, _ in plan['tasks']:
        actors = [models[x]['actor'] for x in (pilot, rival)]
        base = None
        for key in metrics.ARMS:
            k.guard()
            need({n:v for n, v in os.environ.items() if n.startswith('BOPL')} == plan['env'], 'env')
            data = collect(lib, kw, rival, actors, base=base)
            if key == 'base':
                base = data
            stem = name+'_'+key
            path = OUT/(stem+'.npz')
            with path.open('xb') as stream:
                np.savez(stream, **data)
            hashes[stem] = h.sha(path)
            print(stem, 'complete', flush=True)
    report = metrics.score(records(plan, hashes))
    need(plan == spec() == h.read(OUT/'plan.json'), 'drift')
    h.save(OUT/'report.json', report)
    h.save(OUT/'complete.json', dict(pin=pin, batches=hashes, report=h.sha(OUT/'report.json')))


def verify(plan, pin, seal):
    close = OUT/'complete.json'
    need(h.sha(close) == seal and h.read(OUT/'plan.json') == plan, 'seal')
    done = h.read(close)
    need(done['pin'] == pin and h.sha(OUT/'report.json') == done['report'], 'receipt')
    with TemporaryDirectory() as tmp:
        report = metrics.score(records(plan, done['batches'], k.library(Path(tmp))))
    need(report == h.read(OUT/'report.json') and plan == spec() and h.sha(close) == seal, 'reconstruction')
    print(done['report'])


def main(args):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd() == h.ROOT and Path(sys.prefix) == A/'venv', 'python')
    need(not any(n.startswith('BOPL') for n in os.environ) and os.getenv('NVIDIA_TF32_OVERRIDE') == '0', 'env')
    torch.set_float32_matmul_precision('highest')
    k.guard()
    plan = spec()
    pin = digest(plan)
    if args == ['excluded']:
        excluded(plan)
    elif args == ['check']:
        import check_kb10
        check_kb10.validate_plan(plan, pin)
        k.actors(plan['paths'])
        print(pin)
    elif args == ['launch', pin]:
        launch(plan, pin)
    else:
        need(len(args) == 3 and args[:2] == ['verify', pin], 'arguments')
        verify(plan, pin, args[2])


if __name__ == '__main__':
    main(sys.argv[1:])
