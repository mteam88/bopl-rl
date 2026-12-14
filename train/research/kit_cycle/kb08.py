"""KB08. Paired permutations of Rock, Meteor and Dash with natural inputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys

import kb04 as k
from kb04 import A, HERE, RIVALS, h, r, need, digest, np
import kb08_metrics as metrics
from kb08_metrics import PILOTS

OUT = A/'kb08'
BASE = 635000000
PARENT = k.OUT
PARENT_SPEC = k.spec
KB04 = 'a5f78fc7b985a62c7a5a46978a13880d85e8016f18410db2aab02cf69805cbab'
KS06 = '8dd45b94442f0e868d84f956dd3099a18a16557411b623a9c556f0f9c10b1149'
SCHEDULE = 'cb30db2a2480e77c99a1af21501afb5ef1a2fb119d435ba004dbe8a3ca5e2f1e'


def design():
    path = A/'ks05/plan.json'
    need(h.sha(path)=='fa0580afa4ec7ca3723628f993a1c1293e7211ba3b5730d415933345531fddf4','KS05')
    excluded = k.ref.exclusions()
    excluded.update(tuple(sorted(x[3:])) for x in h.read(path)['spec']['tables']['joint'])
    need(len(excluded)==290,'defenders')
    tasks = []
    for i,rival in enumerate(RIVALS):
        seed = BASE+1000*i
        rng = np.random.default_rng(seed)
        right = []
        while len(right)<124:
            row = rng.choice(r.p.teacher.POOL,3).tolist()
            if tuple(sorted(row)) not in excluded:
                right.append(row)
        for j,kit in enumerate(metrics.ORDERS):
            kw = dict(h.settings('random',seed),pairs=124,n_slots=248,n_threads=1,
                      swap_kits=False,a_kits=[list(kit)]*124,b_kits=right)
            encoded = r.sha256(bytes(k.native(kw,rival)[1])).hexdigest()
            for pilot in PILOTS:
                tasks.append([f'{rival}_{j}_{pilot}',pilot,rival,j,kw,encoded])
    need(digest(tasks)==SCHEDULE,'schedule')
    return tasks


def spec():
    # Restore the KB04 globals only while reproducing its pinned upstream plan.
    with patch.multiple(k,OUT=PARENT,BASE=628000000,PILOTS=('ordinary','joint','student'),
                        design=PARENT_DESIGN,SCHEDULE=PARENT_SCHEDULE):
        plan = PARENT_SPEC()
    need(h.sha(PARENT/'complete.json')==KB04 and plan==h.read(PARENT/'plan.json'),'KB04')
    receipt = h.read(PARENT/'complete.json')
    need(digest(plan)==receipt['pin'] and h.sha(PARENT/'report.json')==receipt['report'],'parent')
    root = A/'ks06'
    need(h.sha(root/'complete.json')==KS06,'KS06')
    done = h.read(root/'complete.json')
    need(h.sha(root/'plan.json')==done['allocation'],'training plan')
    paths = {x:plan['paths'][x] for x in RIVALS}
    for actor in PILOTS:
        file = root/actor/'receipt.json'
        need(h.sha(file)==done['records'][actor],'training receipt')
        rec = h.read(file)
        model = root/actor/'train/checkpoints/policy-983040000.bin'
        need(rec['path']==str(model) and rec['learner_steps']==491520000 and
             h.identify(model)==[rec['endpoint'][field] for field in ('sha256','metadata_sha256')],'actor')
        paths[actor] = str(model)
    models = {x:h.identify(Path(v)) for x,v in paths.items()}
    need(len({v[0] for v in models.values()})==4,'distinct')
    for name in ('KB08.md','kb08.py','kb08_metrics.py','check_kb08.py','test_kb08.py','test_check_kb08.py'):
        file = HERE/name
        plan['files'][str(file.relative_to(h.ROOT))] = h.sha(file)
    return dict(plan,study='KB08',kb04=KB04,ks06=KS06,paths=paths,models=models,tasks=design(),
                env=dict(r.environment(OUT),BOPL_GPU_EVAL_LIB=str(k.LIB)))


PARENT_DESIGN,PARENT_SCHEDULE = k.design,k.SCHEDULE


def excluded():
    models = k.actors(spec()['paths'])
    kw = dict(h.settings('random',BASE+600000),pairs=124,n_slots=248,n_threads=1,
              swap_kits=False,a_kits=[list(metrics.ORDERS[0])]*124,b_kits=[r.COUNTER[1]]*124)
    with TemporaryDirectory() as tmp:
        lib = k.library(Path(tmp))
        data = k.play(lib,kw,'dc',actors=[models[x]['actor'] for x in ('mixed','dc')])
        check = k.play(lib,kw,'dc',replay=data['tape'])
        need(all(np.array_equal(v,check[key]) for key,v in data.items()),'replay')
        print('excluded full opening replay matched')


def main(args):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd()==h.ROOT and Path(sys.prefix)==A/'venv','python')
    need(not any(x.startswith('BOPL') for x in k.os.environ) and k.os.getenv('NVIDIA_TF32_OVERRIDE')=='0','env')
    k.torch.set_float32_matmul_precision('highest')
    k.guard()
    if args==['design']:
        print(digest(design()))
        return
    if args==['excluded']:
        return excluded()
    plan = spec()
    pin = digest(plan)
    if args==['check']:
        import check_kb08
        check_kb08.validate_plan(plan,pin)
        k.actors(plan['paths'])
        print(pin)
        return
    # "spec" is a mock option in patch.multiple, so bind the plan builder separately.
    with patch.object(k,'spec',spec), patch.multiple(k,OUT=OUT,BASE=BASE,PILOTS=PILOTS,kb04_metrics=metrics):
        need(k.launch.__globals__['spec'] is spec and k.verify.__globals__['spec'] is spec,'bindings')
        if args==['launch',pin]:
            k.launch(plan,pin)
        else:
            need(len(args)==3 and args[:2]==['verify',pin],'arguments')
            k.verify(plan,pin,args[2])


if __name__=='__main__':
    main(sys.argv[1:])
