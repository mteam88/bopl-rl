"""KC14. Fresh matched games after verified KS08 closure."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import kc12 as runner
from kc12 import A, HERE, digest, h, need, p, r
import kc14_score as scoring

OUT = A/'kc14'
CONTROL = A/'kc14-controls'
KS = A/'ks08'
BASE = 641000000
TRAIN = '0b582baa11c8b0780a05f5d5df7a0d9efc49d2f2ac060592ebd9e74f3ff374a6'
ALLOCATION = 'bf855d864674e194830fd851aaf18c71020abd1c47f20b2dba8042b60bbf6e3e'
KC13 = 'b2104eee1663f35d163e29573e3c7f753d6c3d2e9d4c53b7f7db312b29cce99b'
RECEIPT = 'e350bc7799e2dea6a5d570e85fdc3b3d974b78c956afe20257a29767d846949b'
SCORE = 'b1a78cb7165a90b4594db76752503451789b439fa4687a23dca4ca504bd2b50a'
SCHEDULE = 'ad868c266743755822b7f1918ae96716eacac526ff0d843340fa7fbb3fa3fdfb'
JOBS = ('mixed', 'ordinary', 'coverage')
BLENDS = dict(blend=('founder', 'mixed'), coverblend=('founder', 'coverage'))
FILES = ('KC14.md', 'kc14.py', 'kc14_score.py', 'check_kc14.py', 'check_kc14_score.py',
         'kc14_phases.py', 'test_kc14.py', 'test_kc14_score.py', 'test_check_kc14.py',
         'test_check_kc14_score.py', 'test_kc14_phases.py')


def training(seal):
    need(len(seal) == 64 and h.sha(KS/'complete.json') == seal, 'KS08 seal')
    done = h.read(KS/'complete.json')
    need(h.sha(KS/'plan.json') == done['allocation'] == ALLOCATION and
         set(done['records']) == set(JOBS), 'allocation')
    plan = h.read(KS/'plan.json')
    spec = plan['spec']
    need(r.sha256(p.teacher.canonical(spec)+b'\n').hexdigest() == plan['pin'] == TRAIN
         and spec['protocol'] == 'KS08', 'training pin')
    return spec, done['records']


def participants(seal):
    spec, records = training(seal)
    root = A/'kc13'
    old = h.read(root/'plan.json')
    need(digest(old) == KC13 and h.sha(root/'receipt.json') == spec['proof']['kc13'] == RECEIPT
         and h.sha(root/'score.json') == spec['score'] == SCORE, 'prior panel')
    models = {}
    for key in ('founder', 'kc05', 'student', 'prior', 'oldblend', 'pair', *scoring.RIVALS):
        alias = {'prior': 'mixed', 'oldblend': 'blend'}.get(key, key)
        models[key] = Path(old['paths'][alias])
        need(h.identify(models[key]) == old['models'][alias], 'prior identity')
    for key in JOBS:
        path = KS/key/'receipt.json'
        need(h.sha(path) == records[key], 'receipt')
        rec = h.read(path)
        steps = 28000*24576
        model = KS/key/f'train/checkpoints/policy-{2*steps}.bin'
        need(rec['path'] == str(model) and rec['pin'] == TRAIN and rec['learner_steps'] == steps
             and rec['physical_steps'] == 2*steps and rec['seed'] == 156731 and rec['updates'] == 28000
             and rec['initial']['sha256'] == old['models']['founder'][0]
             and h.identify(model) == [rec['endpoint'][k] for k in ('sha256', 'metadata_sha256')], 'endpoint')
        models[key] = model
    return old, models


def method(pair):
    return 'KC14 '+' and '.join(pair)


def freeze(seal, training_pin):
    need(training_pin == TRAIN and runner.OUT == OUT, 'binding')
    old, _ = participants(seal)
    tasks = runner.design()
    need(digest(tasks) == SCHEDULE, 'schedule drift')
    models = runner.paths(seal)
    ids = {name:h.identify(v) for name, v in models.items()}
    need(len({x[0] for x in ids.values()}) == 13, 'distinct actors')
    files = dict(old['files'])
    for name, sha in training(seal)[0]['sources'].items():
        need(files.setdefault(name, sha) == sha, 'upstream disagreement')
    for name in FILES:
        path = HERE/name
        files[str(path.relative_to(h.ROOT))] = h.sha(path)
    need(all(h.sha(h.ROOT/name) == sha for name, sha in files.items()) and
         old['inputs'] == r.inputs(), 'source drift')
    return dict(study='KC14', ks=seal, kc=training_pin, kc13=KC13, tasks=tasks, models=ids,
                paths={key:str(v) for key,v in models.items()}, files=files, inputs=r.inputs(),
                env=r.environment(OUT), numpy=h.np.__version__, torch=str(r.torch.__version__),
                pilots=[[name, 'founder', BASE+500000+1000*i] for i, name in enumerate(models)])


@contextmanager
def bind():
    # The common runner owns the guarded launch, midpoint writer and batch validation.
    with patch.multiple(runner, OUT=OUT, CONTROL=CONTROL, BASE=BASE, TRAIN=TRAIN, SCHEDULE=SCHEDULE,
                        PILOTS=scoring.PILOTS, RIVALS=scoring.RIVALS, BLENDS=BLENDS, scoring=scoring,
                        participants=participants, method=method, freeze=freeze):
        need(runner.launch.__globals__['freeze'] is freeze and runner.read.__globals__['scoring'] is scoring,
             'runner binding')
        yield


def main(args):
    need(args and args[0] in ('design', 'controls', 'check', 'launch', 'verify'), 'mode')
    if args[0] in ('launch', 'controls'):
        need(not OUT.exists() and not OUT.is_symlink(), 'reserved')
    with bind():
        if args[0] == 'check':
            import check_kc12
            import check_kc14
            with patch.object(check_kc12, 'validate_plan', check_kc14.validate_plan):
                runner.main(args)
        else:
            runner.main(args)


if __name__ == '__main__':
    main(sys.argv[1:])
