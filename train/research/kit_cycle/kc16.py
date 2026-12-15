"""KC16. Fresh matched games after verified KS09 closure."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import kc12 as runner
from kc12 import A, HERE, digest, h, need, p, r
import kc16_score as scoring

OUT = A/'kc16'
CONTROL = A/'kc16-controls'
KS = A/'ks09'
BASE = 647000000
TRAIN = 'f91c42dffbf6183f59550260d310be2b3830a079a3d132cd2b09930ed69f7fc4'
ALLOCATION = '3139478a99f83cdeaaef5ce2cf1099331def1b9daa9314b13d6cc0257690f862'
KC15 = '19f524537b532a2a880306b5fd5e5801d9df64ead2be8620bf4dc3fd27959c1e'
RECEIPT = 'af2ee7d3b91b178b7c368baad03d4fd733a37d17c98868b4e0c37fbddd1aedb7'
SCORE = '7de22e181b32632696bf8f238a08b844529b849010b9359598d7d24244cb62ca'
SCHEDULE = '9892b7a4a0cbdf637eb6b83fb127b7f7357ba7e5edb3fea27b252fd9a4c5c586'
JOBS = ('mixed', 'ordinary', 'standard')
BLENDS = dict(blend=('founder', 'mixed'), stdblend=('founder', 'standard'))
FILES = ('KC16.md', 'kc16.py', 'kc16_score.py', 'check_kc16.py', 'check_kc16_score.py',
         'kc16_phases.py', 'test_kc16.py', 'test_kc16_score.py', 'test_check_kc16.py',
         'test_check_kc16_score.py', 'test_kc16_phases.py')


def training(seal):
    need(len(seal) == 64 and h.sha(KS/'complete.json') == seal, 'KS09 seal')
    done = h.read(KS/'complete.json')
    need(h.sha(KS/'plan.json') == done['allocation'] == ALLOCATION and
         set(done['records']) == set(JOBS), 'allocation')
    plan = h.read(KS/'plan.json')
    spec = plan['spec']
    need(r.sha256(p.teacher.canonical(spec)+b'\n').hexdigest() == plan['pin'] == TRAIN
         and spec['protocol'] == 'KS09', 'training pin')
    return spec, done['records']


def participants(seal):
    spec, records = training(seal)
    root = A/'kc15'
    old = h.read(root/'plan.json')
    need(digest(old) == KC15 and h.sha(root/'receipt.json') == spec['proof']['kc15'] == RECEIPT
         and h.sha(root/'score.json') == spec['score'] == SCORE, 'prior panel')
    models = {}
    for key in ('founder', 'kc05', 'student', 'prior', 'previous', 'pair', *scoring.RIVALS):
        alias = 'mixed' if key == 'previous' else key
        models[key] = Path(old['paths'][alias])
        need(h.identify(models[key]) == old['models'][alias], 'prior identity')
    for key in JOBS:
        path = KS/key/'receipt.json'
        need(h.sha(path) == records[key], 'receipt')
        rec = h.read(path)
        steps = 28000*24576
        model = KS/key/f'train/checkpoints/policy-{2*steps}.bin'
        need(rec['path'] == str(model) and rec['pin'] == TRAIN and rec['learner_steps'] == steps
             and rec['physical_steps'] == 2*steps and rec['padded_steps'] == 3*steps
             and rec['seed'] == 165047 and rec['updates'] == 28000
             and rec['initial']['sha256'] == old['models']['founder'][0]
             and h.identify(model) == [rec['endpoint'][k] for k in ('sha256', 'metadata_sha256')], 'endpoint')
        models[key] = model
    return old, models


def method(pair):
    return 'KC16 '+' and '.join(pair)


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
    return dict(study='KC16', ks=seal, kc=training_pin, kc15=KC15, tasks=tasks, models=ids,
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
            import check_kc16
            with patch.object(check_kc12, 'validate_plan', check_kc16.validate_plan):
                runner.main(args)
        else:
            runner.main(args)


if __name__ == '__main__':
    main(sys.argv[1:])
