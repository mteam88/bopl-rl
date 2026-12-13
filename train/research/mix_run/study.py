"""FM01. Worker-safe contracts; import the evaluator only in the supervisor."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from br_run import study as br
from br_run.study import A, ROOT, PYTHON, R, mx, rsp, canonical, digest, read, require
from mix_design import units
from mix_run.engine import Job

HERE = R/'mix_run'
TRAIN_ENV = dict(rsp.TRAIN_ENV, RAYON_NUM_THREADS='1')
BR_TRAIN = '4aaac81fea8735c45cddc4225aa5a4e1f1f00272a10dddb3d0bcba6218fc5bee'
BR_PANEL = 'd9d1b2126cf5cd27312e05b4fedee9cdd0defa75a7a6993ec28808d3e08c9864'
# Independently reconstructed BR01; external record in br_oracle/RESULTS.md and STATUS.md.
BR_CLOSURE = '2278608c3112ef4d9105fa8120e5529b06892ac3dd993947c4aea74c5fd1a163'
BR_SUMMARY = 'c0f63b7d5f82e2f0abcc4350588977f066b0fda857bf301f268ad7e380959107'


def folder(short):
    return A/('fm01-canary' if short else 'fm01')


def guard():
    br.guard()
    for path in (folder(True), folder(False), folder(False)/'panel'):
        require(not (path/'PAUSE').exists(), 'paused: '+str(path))


def runtime(cuda, *, worker=False):
    require(not {'LD_PRELOAD','LD_LIBRARY_PATH','LD_AUDIT','PYTHONHOME'} & os.environ.keys()
            and os.getenv('PYTHONPATH') == (TRAIN_ENV['PYTHONPATH'] if worker else None),
            'unexpected import or loader environment')
    require(__debug__ and sys.dont_write_bytecode and Path.cwd() == ROOT and Path(sys.prefix) == A/'venv'
            and os.environ.get('CUDA_VISIBLE_DEVICES') == ('0' if cuda else '')
            and os.environ.get('NVIDIA_TF32_OVERRIDE') == '0'
            and all(os.environ.get(k) == '1' for k in ('PYTHONNOUSERSITE','OPENBLAS_NUM_THREADS',
                                                     'OMP_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS')),
            'wrong runtime or device visibility')


def pinned(path, expected):
    require(isinstance(expected,str) and re.fullmatch('[a-f0-9]{64}',expected) and path.is_file()
            and not path.is_symlink() and digest(path) == expected, 'missing or changed seal: '+str(path))
    return expected


def br_seals():
    root = br.folder(False)
    return dict(training=BR_TRAIN, panel=BR_PANEL, closure=pinned(root/'complete.json', BR_CLOSURE),
                summary=pinned(root/'panel/summary.json', BR_SUMMARY))


def worker_proof():
    """Follow the sealed BR chain without importing evaluator code in the worker."""
    proof = br_seals()
    root = br.folder(False)/'panel'
    report = read(root/'summary.json')
    require(report['pin'] == BR_PANEL and report['decision']['review_mix'] is True, 'BR01 gate')
    receipt = pinned(root/'receipt.json', report['receipt_sha256'])
    allocation = pinned(root/'plan.json', read(root/'receipt.json')['allocation'])
    models = read(root/'plan.json')['models']
    keys = ('base','k2','r2',*(f'g{seed}' for seed in br.tables.SEEDS))
    return dict(**proof, allocation=allocation, receipt=receipt, models={k:models[k] for k in keys})


def attempt(job, allocation):
    return dict(stage='canary' if job.short else 'run', key=job.key, allocation=allocation)


def upstream():
    """Only the full BR01 verifier can supply the nine existing participants."""
    proof = br_seals()
    from br_run import run as b
    from mix_panel import fixture as f
    spec = br.freeze()
    require(mx.checksum(spec) == BR_TRAIN, 'BR01 training drift')
    test = b.prospective(spec)
    require(mx.checksum(test) == BR_PANEL, 'BR01 panel drift')
    path = b.panel.OUT/'plan.json'
    before = digest(path)
    report = b.panel.verify(test, BR_PANEL, b.verify_train)
    require(report['decision']['review_mix'] is True, 'BR01 did not authorize mix review')
    models = read(path)['models']
    require(br_seals() == proof and digest(path) == before, 'BR01 changed during verification')
    verified = dict(**proof, allocation=before, receipt=report['receipt_sha256'],
                    models={k:models[k] for k in ('base',*f.RIVALS,*f.br.G)})
    require(canonical(verified) == canonical(worker_proof()), 'worker dependency drift')
    return verified


def jobs(short):
    return [Job(arm,seed,short,folder(short)/f'{arm.lower()}_{seed}') for arm,seed in units.jobs(short)]


def sources():
    # Bind the direct FM files, the prior study's complete source chain, and
    # training and evaluation entry points (including the native libraries).
    paths = [p for d in ('mix_design','mix_panel','mix_run','mix_model') for p in (R/d).iterdir()
             if p.suffix in ('.py','.md','.c')]
    paths += [R/'gpu_guard.py', R/'dc_run/engine.py', R/'dc_run/study.py', R/'mirror_train/trial.py',
              R/'mx_clear/check.py', rsp.RECORD, rsp.BINDING, rsp.PINS, rsp.STYLE]
    paths += [ROOT/k for k in rsp.pins()['inputs']]
    paths += [p for d in ('train','eval','league') for p in (ROOT/d).glob('*.py')]
    prior = read(br.folder(False)/'plan.json')
    require(prior['pin'] == BR_TRAIN == mx.checksum(prior['spec']), 'BR01 allocation')
    br.check_sources(prior['spec'])
    return prior['spec']['sources'] | {str(p.relative_to(ROOT)):digest(p) for p in paths}


def check_sources(spec):
    require(spec['protocol'] == 'FM01' and spec['environment'] == TRAIN_ENV and spec['python'] == sys.version
            and spec['sources'] == sources() and spec['upstream'] == br_seals(), 'FM01 source or seal drift')


def resolve():
    env = mx.cpu(PYTHONPATH=str(rsp.fp32.PRIVATE), NVIDIA_TF32_OVERRIDE='0')
    return json.loads(subprocess.check_output([PYTHON,'-B',HERE/'resolve.py'], env=env, timeout=120))


def panel_spec(trainer):
    from mix_run import panel as p
    shape = p.f.fingerprint()
    require(shape['schedule_sha256'] == p.SCHEDULE and p.f.h.gpu is p.ev.gpu and p.f.dc is p.ev.panel,
            'panel schedule or module drift')
    env = dict(p.ev.ENV, BOPL_RL_LOG_DIR=str(folder(False)/'panel/logs'))
    return dict(protocol='FM01', trainer=trainer, panel=shape, environment=env,
                gate=p.ev.layout.VERSION, teacher=p.ev.teacher.check_pins(), upstream=br_seals())


def freeze():
    proof = br_seals()
    files = sources()
    trials, canary = jobs(False), jobs(True)
    for job in trials+canary:
        job.audit()  # routing & draw invariants before reservation
    spec = dict(protocol='FM01', python=sys.version, environment=TRAIN_ENV, sources=files,
                panel_design=mx.checksum(panel_spec('0'*64)), upstream=proof,
                trials=[j.contract() for j in trials], canary=[j.contract() for j in canary])
    require(resolve() == {j['name']:j['config_sha256'] for j in spec['trials']+spec['canary']}, 'parser drift')
    check_sources(spec)
    return spec


def prospective(spec):
    test = panel_spec(mx.checksum(spec))
    require(mx.checksum(dict(test, trainer='0'*64)) == spec['panel_design'], 'panel drift')
    return test
