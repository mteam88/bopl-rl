"""KB17. Change only the order of an unfamiliar pilot kit on each world."""
from itertools import combinations, permutations
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

import kb15 as parent
import kb17_metrics as metrics
from kb15 import A, HERE, digest, h, k, need, runner, torch

OUT = A/'kb17'
BASE = 649000000
PARENT = '11ddba3681d90730fbb9c169603c36f5551efa2a4c9dfac5beacfaa1ac351afc'
SEAL = '7faaddfe26774febe2fabec48f144c9dba8c28fa46b36c6e0c4898a97957b8b9'
KC15 = '19f524537b532a2a880306b5fd5e5801d9df64ead2be8620bf4dc3fd27959c1e'
SCHEDULE = '225b0c292dfe889e0b94c28bc37b0b6d7fc3bf8cc0aae9810f36925ee0f32d10'
FILES = ('KB17.md', 'kb17.py', 'kb17_metrics.py', 'check_kb17.py', 'check_kb17_score.py',
         'test_kb17.py', 'test_check_kb17.py', 'test_kb17_score.py')


def orders():
    tables = []
    for study, sha in [('ks07', '406a88db0e33b9c47448591891a291f3483d04353e83df01fbf3bc64cc527912'),
                       ('ks08', 'bf855d864674e194830fd851aaf18c71020abd1c47f20b2dba8042b60bbf6e3e')]:
        path = A/study/'plan.json'
        need(h.sha(path) == sha, 'training table')
        tables.append(h.read(path)['spec']['tables'])
    mixed, ordinary = [tables[0][key] for key in ('mixed', 'ordinary')]
    need(mixed == tables[1]['mixed'] and ordinary == tables[1]['ordinary'], 'matched assignments')
    pool = set(k.r.p.teacher.POOL)
    slots = [{row[j] for row in mixed} for j in range(3)]
    need([len(s) for s in slots] == [26, 30, 25]
         and all({row[j] for row in ordinary} == pool for j in range(3)), 'slot coverage')
    banned = {tuple(sorted(row[:3])) for row in mixed + ordinary}
    candidates = []
    for triple in combinations(sorted(pool - {16, 28, 14, 4, 37, 26, 9, 20, 2, 6, 11}), 3):
        if triple in banned:
            continue
        by_count = {3: [], 0: []}
        for kit in permutations(triple):
            count = sum(a in slots[j] for j, a in enumerate(kit))
            if count in by_count:
                by_count[count].append(list(kit))
        if all(by_count.values()):
            candidates.append(by_count)
    need(len(candidates) == 292, 'eligible triples')
    rng = np.random.default_rng(BASE+100000)
    selected = []
    for idx in rng.permutation(len(candidates))[:248]:
        selected.append([choices[rng.integers(len(choices))] for choices in candidates[idx].values()])
    return selected


def design():
    pilots = orders()
    blocked = k.ref.exclusions()
    path = A/'ks05/plan.json'
    need(h.sha(path) == 'fa0580afa4ec7ca3723628f993a1c1293e7211ba3b5730d415933345531fddf4', 'KS05')
    blocked.update(tuple(sorted(x[3:])) for x in h.read(path)['spec']['tables']['joint'])
    need(len(blocked) == 290, 'defender exclusions')
    tasks = []
    for b, rival in enumerate(metrics.RIVALS*2):
        seed = BASE+1000*b
        rng = np.random.default_rng(seed)
        opponents = []
        while len(opponents) < 124:
            kit = rng.choice(k.r.p.teacher.POOL, 3).tolist()
            if tuple(sorted(kit)) not in blocked:
                opponents.append(kit)
        kw = dict(h.settings('random', seed), pairs=124, n_slots=248, n_threads=1, swap_kits=False)
        maps = [x['map'] for x in h.schedule(kw)[::2]]
        need(sorted(maps) == list(range(124)), 'maps')
        for i, condition in enumerate(metrics.CONDITIONS):
            kits = [pilots[124*(b//2)+m][i] for m in maps]
            opts = dict(kw, a_kits=kits, b_kits=opponents)
            encoded = k.r.sha256(bytes(k.native(opts, rival)[1])).hexdigest()
            for pilot in metrics.PILOTS:
                tasks.append([f'b{b}_{condition}_{pilot}', pilot, rival, condition, opts, encoded])
    return tasks


def spec():
    source = parent.spec()
    need(digest(source) == PARENT and source == h.read(parent.OUT/'plan.json')
         and h.sha(parent.OUT/'complete.json') == SEAL
         and h.sha(parent.OUT/'report.json') == h.read(parent.OUT/'complete.json')['report'], 'KB15')
    paths = {r: source['paths'][r] for r in metrics.RIVALS}
    models = {r: source['models'][r] for r in metrics.RIVALS}
    for tag, panel, pin in [('7', 'kc13', source['kc13']), ('8', 'kc15', KC15)]:
        previous = h.read(A/panel/'plan.json')
        need(digest(previous) == pin, 'panel')
        for role in ('mixed', 'ordinary'):
            name = role + tag
            paths[name] = previous['paths'][role]
            models[name] = h.identify(Path(paths[name]))
            need(models[name] == previous['models'][role], 'actor')
    need(len({v[0] for v in models.values()}) == 6, 'distinct')
    files = dict(source['files'])
    for name in FILES:
        files[str((HERE/name).relative_to(h.ROOT))] = h.sha(HERE/name)
    tasks = design()
    need(digest(tasks) == SCHEDULE, 'assignment')
    return dict(source, study='KB17', parent=PARENT, kb15=SEAL, kc15=KC15, files=files,
                tasks=tasks, paths=paths, models=models,
                env=dict(k.r.environment(OUT), BOPL_GPU_EVAL_LIB=str(k.LIB)))


def records(plan, batches, lib=None):
    need({p.stem for p in OUT.glob('*.npz')} == set(batches) == {x[0] for x in plan['tasks']}
         and len(batches) == 32, 'batch set')
    for name, pilot, rival, condition, kw, encoded in plan['tasks']:
        k.guard()
        path = OUT/(name+'.npz')
        meta, tasks = k.native(kw, rival)
        need(h.sha(path) == batches[name] and k.r.sha256(bytes(tasks)).hexdigest() == encoded, 'digest')
        with np.load(path, allow_pickle=False) as archive:
            need(sorted(archive.files) == ['result', 'tape', 'ticks'], 'archive')
            data = dict(archive)
        tape, ticks, result = (data[x] for x in ('tape', 'ticks', 'result'))
        need(tape.shape == (2700, 248, 24) and ticks.shape == result.shape == (248,)
             and all(v.dtype == np.int32 for v in data.values()), 'layout')
        need(np.isin(result, [0, 1, 2]).all() and ((ticks > 0) & (ticks <= 10800)).all(), 'terminal')
        need(np.array_equal(tape[0, :, 6:9], [m['a_kit'] for m in meta]), 'initial kits')
        active = 4*np.arange(2700)[:, None] < ticks
        need((tape[~active] == -1).all() and (tape[active, 12:22] >= 0).all(), 'history')
        for side in range(2):
            aim, code, hold = tape[active, 3*side:3*side+3].T
            need(((aim >= 0) & (aim < 256) & (code >= 0) & (code < 16) & (hold >= 0) & (hold < 5)).all()
                 and ((tape[active, 22+side] >> code) & 1).all(), 'packet')
        if lib is not None:
            runner.replay_check(lib, kw, rival, data)
        for j, m in enumerate(meta):
            yield dict(block=(kw['seed_base']-BASE)//1000, pilot=pilot, rival=rival, condition=condition,
                       map=int(m['map']), side=int(m['side']), ticks=int(ticks[j]),
                       outcome=('b', 'a', 'draw')[result[j]])


def excluded(plan):
    models = k.actors(plan['paths'])
    players = [models[key]['actor'] for key in ('mixed8', 'r2')]
    with TemporaryDirectory() as tmp:
        lib = k.library(Path(tmp))
        for _, pilot, rival, condition, kw, _ in plan['tasks'][-8:]:
            if pilot != 'mixed8':
                continue
            fixture = dict(kw, seed_base=BASE+600000)
            game = runner.collect(lib, fixture, rival, players, steps=160)
            need(np.array_equal(game['tape'][0, :, 6:9], np.repeat(kw['a_kits'], 2, axis=0)), 'initial kits')
            runner.replay_check(lib, fixture, rival, game, steps=160)
            print('excluded replay matched', condition)


def launch(plan, pin):
    models = k.actors(plan['paths'])
    k.guard()
    need(plan == spec() and digest(plan) == pin, 'reservation')
    OUT.mkdir(mode=0o700)
    h.save(OUT/'plan.json', plan)
    lib = k.library(OUT)
    batches = {}
    for name, pilot, rival, _, kw, _ in plan['tasks']:
        k.guard()
        need({n:v for n, v in os.environ.items() if n.startswith('BOPL')} == plan['env'], 'env')
        game = runner.collect(lib, kw, rival, [models[x]['actor'] for x in (pilot, rival)])
        path = OUT/(name+'.npz')
        with path.open('xb') as stream:
            np.savez(stream, **game)
        batches[name] = h.sha(path)
        print(name, 'complete', flush=True)
    report = metrics.score(records(plan, batches))
    need(plan == spec() == h.read(OUT/'plan.json'), 'drift')
    h.save(OUT/'report.json', report)
    h.save(OUT/'complete.json', dict(pin=pin, batches=batches, report=h.sha(OUT/'report.json')))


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
    if args == ['check']:
        import check_kb17
        check_kb17.validate_plan(plan, pin)
        k.actors(plan['paths'])
        print(pin)
    elif args == ['excluded']:
        excluded(plan)
    elif args == ['launch', pin]:
        need(not OUT.exists() and not OUT.is_symlink(), 'reserved')
        launch(plan, pin)
    else:
        need(len(args) == 3 and args[:2] == ['verify', pin], 'arguments')
        verify(plan, pin, args[2])


if __name__ == '__main__':
    main(sys.argv[1:])
