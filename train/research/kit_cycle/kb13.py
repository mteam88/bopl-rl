"""KB13. Cross the two defender assignments within every Roll opening."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import kb04 as k
from kb04 import A, HERE, RIVALS, digest, h, need, np, r
import kb13_metrics as metrics
from kb13_metrics import PILOTS

OUT = A/'kb13'
BASE = 642000000
KB04 = 'a5f78fc7b985a62c7a5a46978a13880d85e8016f18410db2aab02cf69805cbab'
KC13 = 'b2104eee1663f35d163e29573e3c7f753d6c3d2e9d4c53b7f7db312b29cce99b'
RECEIPT = 'e350bc7799e2dea6a5d570e85fdc3b3d974b78c956afe20257a29767d846949b'
SCORE = 'b1a78cb7165a90b4594db76752503451789b439fa4687a23dca4ca504bd2b50a'
SCHEDULE = '84cd7b19b9a7103d6f528bea9c336e4e2fe9e04b65a64baed6c7e0b60597a7a4'
FILES = ('KB13.md', 'kb13.py', 'kb13_metrics.py', 'check_kb13.py', 'test_kb13.py', 'test_check_kb13.py')
PARENT = k.OUT
PARENT_SPEC = k.spec


def design():
    path = A/'ks05/plan.json'
    need(h.sha(path) == 'fa0580afa4ec7ca3723628f993a1c1293e7211ba3b5730d415933345531fddf4', 'KS05')
    banned = k.ref.exclusions()
    banned.update(tuple(sorted(x[3:])) for x in h.read(path)['spec']['tables']['joint'])
    need(len(banned) == 290 and tuple(r.COUNTER[0]) == metrics.COUNTER, 'defenders')
    tasks = []
    for i, rival in enumerate(RIVALS):
        seed = BASE+1000*i
        rng = np.random.default_rng(seed)
        random = []
        while len(random) < 124:
            enemy = rng.choice(r.p.teacher.POOL, 3).tolist()
            if tuple(sorted(enemy)) not in banned:
                random.append(enemy)
        for condition, right in zip(metrics.CONDITIONS, (random, [r.COUNTER[0]]*124), strict=True):
            for order, kit in enumerate(metrics.ORDERS):
                kw = dict(h.settings('random', seed), pairs=124, n_slots=248, n_threads=1,
                          swap_kits=False, a_kits=[list(kit)]*124, b_kits=right)
                encoded = r.sha256(bytes(k.native(kw, rival)[1])).hexdigest()
                for pilot in PILOTS:
                    name = f'{rival}_{condition}_{order}_{pilot}'
                    tasks.append([name, pilot, rival, order, kw, encoded])
    need(digest(tasks) == SCHEDULE, 'schedule')
    return tasks


def spec():
    # Recreate KB04 with its own directory even inside its launch and verify calls.
    with patch.multiple(k, OUT=PARENT, BASE=628000000, PILOTS=('ordinary', 'joint', 'student')):
        parent = PARENT_SPEC()
    need(h.sha(PARENT/'complete.json') == KB04 and parent == h.read(PARENT/'plan.json'), 'KB04')
    done = h.read(PARENT/'complete.json')
    need(digest(parent) == done['pin'] and h.sha(PARENT/'report.json') == done['report'], 'parent')
    root = A/'kc13'
    previous = h.read(root/'plan.json')
    need(digest(previous) == KC13 and h.sha(root/'receipt.json') == RECEIPT and
         h.sha(root/'score.json') == SCORE, 'KC13')
    paths, models = {}, {}
    for key in PILOTS + RIVALS:
        source = previous if key in PILOTS else parent
        paths[key] = source['paths'][key]
        models[key] = h.identify(Path(paths[key]))
        need(models[key] == source['models'][key], 'model')
    need(len({x[0] for x in models.values()}) == 5, 'distinct actors')
    files = dict(parent['files'])
    for name in FILES:
        file = HERE/name
        files[str(file.relative_to(h.ROOT))] = h.sha(file)
    return dict(parent, study='KB13', kb04=KB04, kc13=KC13, receipt=RECEIPT, score=SCORE,
                paths=paths, models=models, files=files, tasks=design(),
                env=dict(r.environment(OUT), BOPL_GPU_EVAL_LIB=str(k.LIB)))


def excluded():
    players = k.actors(spec()['paths'])
    kw = dict(h.settings('random', BASE+600000), pairs=124, n_slots=248, n_threads=1,
              swap_kits=False, a_kits=[r.FILM[0]]*124, b_kits=[r.COUNTER[0]]*124)
    with TemporaryDirectory() as tmp:
        lib = k.library(Path(tmp))
        data = k.play(lib, kw, 'r2', actors=[players[x]['actor'] for x in ('blend', 'r2')])
        replay = k.play(lib, kw, 'r2', replay=data['tape'])
        need(all(np.array_equal(v, replay[key]) for key, v in data.items()), 'replay')
        print('excluded full opening replay matched')


def main(args):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd() == h.ROOT and Path(sys.prefix) == A/'venv', 'python')
    need(not any(x.startswith('BOPL') for x in k.os.environ) and k.os.getenv('NVIDIA_TF32_OVERRIDE') == '0', 'env')
    k.torch.set_float32_matmul_precision('highest')
    k.guard()
    if args == ['design']:
        print(digest(design()))
        return
    if args == ['excluded']:
        return excluded()
    plan = spec()
    pin = digest(plan)
    if args == ['check']:
        import check_kb13
        check_kb13.validate_plan(plan, pin)
        k.actors(plan['paths'])
        print(pin)
        return
    with patch.object(k, 'spec', spec), patch.multiple(k, OUT=OUT, BASE=BASE, PILOTS=PILOTS, kb04_metrics=metrics):
        need(k.launch.__globals__['spec'] is spec and k.verify.__globals__['spec'] is spec, 'bindings')
        if args == ['launch', pin]:
            need(not OUT.exists() and not OUT.is_symlink(), 'reserved')
            k.launch(plan, pin)
        else:
            need(len(args) == 3 and args[:2] == ['verify', pin], 'arguments')
            k.verify(plan, pin, args[2])


if __name__ == '__main__':
    main(sys.argv[1:])
