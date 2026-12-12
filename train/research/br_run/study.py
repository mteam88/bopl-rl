"""BR01 replication: no evaluator import from the training worker."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R))
from br_design import tables
from dc_run import study as old
from dc_run.study import design, rsp, mx, A, PYTHON, ROOT, canonical, digest, read, require

ENGINE = HERE/'worker.py'
TRAIN = 'ba1068ac1e5a53f43268090a1b72bcc04adbfcdf272120b0965a71d60c329c69'
SCREEN = '0fbc59b733772092a05581f0e4cdd20dec7a5ae501ca1c5eb758ecb85b5e5f7c'
SUMMARY = '2353b26b6856e052fc69ceca2687e7738827ba932faa1ac6f286f47b08c4b0f1'


def folder(short):
    return A/('br01-canary' if short else 'br01')


def guard():
    old.guard()
    for path in (folder(True), folder(False), folder(False)/'panel', A/'br01-screen', A/'bridge01',
                 A/'bridge02', A/'mirror01/panel'):
        require(not (path/'PAUSE').exists(), 'paused: '+str(path))


def jobs(short):
    parent = ROOT/rsp.pins()['models']['142b']['path']
    group = []
    for seed in ((tables.CANARY,) if short else tables.SEEDS):
        name = f'broad_{seed}'
        argv = rsp.command(seed, folder(short)/name, parent)
        if short:
            for flag in ('--steps','--checkpoint-every'):
                argv[argv.index(flag)+1] = str(rsp.METRICS)
        group.append(dict(name=name,seed=seed,table_seed=seed,argv=argv,updates=100 if short else 10000))
    return group


def rows(job):
    seed = job['seed']
    table = tables.lineups(seed)
    draws = read(R/'br_design/draws.json')
    require(seed == job['table_seed'] and sha256(rsp.table(table)).hexdigest() ==
            draws['tables'][str(seed)]['sha256'], 'table drift')
    return table


def config(job):
    seed = job['seed']
    ref = rsp.SEEDS[0]
    dest = folder(seed == tables.CANARY)/job['name']
    cfg = read(old.reference(ref))
    cfg.update(evaluation_baseline=None, evaluation_baseline_identity=None)
    cfg['loadouts'].update(lineups=rows(job), set_file=str(dest/'lineups.txt'))
    for sub in (cfg,cfg['selfplay'],cfg['native'],cfg['native']['env'],cfg['native']['train']):
        require(sub['seed'] == ref, 'seed location')
        sub['seed'] = seed
    if seed == tables.CANARY:
        cfg.update(steps=2*rsp.METRICS, learner_steps=rsp.METRICS)
        cfg['native']['train']['total_timesteps'] = 3*rsp.METRICS
    return cfg


def resolve():
    actual = json.loads(subprocess.check_output([PYTHON,'-B',ENGINE,'resolve'], timeout=120,
        env=dict(mx.base_env(),**dict(rsp.TRAIN_ENV,CUDA_VISIBLE_DEVICES=''))))
    require(actual == {j['name']:design.pin(config(j)) for j in jobs(False)+jobs(True)}, 'parser drift')
    return actual


def prior():
    plan = read(old.folder(False)/'plan.json')
    require(plan['pin'] == TRAIN == design.pin(plan['spec']), 'wrong reference study')
    old.check_sources(plan['spec'])
    return plan['spec']['proposal']


def sources():
    groups = {'br_run':('study.py','worker.py','run.py','panel.py','test_run.py','README.md'),
              'br_panel':('README.md','fixture.py','test_fixture.py','score.py','test_score.py'),
              'br_design':('design.py','tables.py','draws.json','test_design.py','README.md')}
    files = [R/d/name for d,names in groups.items() for name in names]
    files += [old.folder(False)/'plan.json', A/'br01-screen/plan.json', A/'br01-screen/summary.json',
              old.folder(False)/'panel/plan.json', R/'broad_screen/run.py', R/'broad_screen/fixture.py']
    for path, pin in ((old.folder(False)/'panel/plan.json',
                       '4b14178b59b984a84c7e7dc200f06f3b1ef3261a70ed8357683a3ca3f75ce6a1'),
                      (A/'br01-screen/plan.json', SCREEN)):
        plan = read(path)
        require(plan['pin'] == pin == mx.checksum(plan['spec']), 'upstream plan drift')
        for name,sha in plan['spec']['inputs'].items():
            require(digest(ROOT/name) == sha, 'panel input drift: '+name)
    return {str(p.relative_to(ROOT)):digest(p) for p in files}


def check_sources(spec):
    require(spec['sources'] == sources() and spec['screen'] == SCREEN and spec['summary'] == SUMMARY,
            'replication drift')
    ref = prior()
    require(spec['proposal']['parent'] == ref['parent'] and spec['environment'] == ref['environment'] == rsp.TRAIN_ENV,
            'parent or private environment drift')


def upstream():
    from broad_screen import run as br
    path = br.OUT/'summary.json'
    require(path.is_file() and digest(path) == SUMMARY, 'Step 0 not closed')
    spec = br.freeze()
    require(mx.checksum(spec) == SCREEN, 'Step 0 drift')
    report = br.reconstruct(dict(spec=spec,pin=SCREEN,parity=read(br.OUT/'plan.json')['parity']),br.OUT)
    require(report['review_replication'] is True and canonical(report) == path.read_bytes(), 'Step 0 gate')
    return dict(screen=SCREEN, summary=SUMMARY, receipt=report['receipt_sha256'])


def freeze():
    from br_design import design as d
    from br_run import panel
    require(__debug__ and Path.cwd()==ROOT and Path(sys.prefix)==A/'venv', 'wrong interpreter or cwd')
    ref = prior()
    require(d.report() == read(R/'br_design/draws.json') and digest(A/'br01-screen/summary.json') == SUMMARY,
            'draw or screen drift')
    full, short = jobs(False), jobs(True)
    shape = ref['trials'][str(rsp.SEEDS[0])]['shape']
    proposal = dict(parent=ref['parent'], trials={str(j['seed']):dict(shape=shape) for j in full+short})
    spec = dict(protocol='BR01-replication', panel_design=mx.checksum(panel.freeze('0'*64)),
                trials=full, canary=short, configs=resolve(), sources=sources(), proposal=proposal,
                screen=SCREEN, summary=SUMMARY, environment=rsp.TRAIN_ENV)
    check_sources(spec)
    return spec
