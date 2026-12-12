"""DC01 training contract. No native binding imports, CLI or reservation here."""
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R))
from dc_train import plan as design
from mirror_train import trial as mx
from response import run as rsp
from response.run import A, ROOT, PYTHON, canonical, digest, read, require

PROPOSAL = '9ac067c066086d6197d0babd2e8c7fb47d7c9781e82003720ebb0479a802734e'
D01_SUMMARY = 'ef5a4726a82fa437ac9ee7ca03953b1ea0b7e4b96bc8629974221374a842e8ee'
SHORT = 14785
ENGINE = HERE/'engine.py'
_base_guard = mx.guard


def folder(short):
    return A/('dc01-canary' if short else 'dc01')


def guard():
    _base_guard()
    for path in (folder(False), folder(True), folder(False)/'panel', A/'defense01/gate', A/'horizon01/panel'):
        require(not (path/'PAUSE').exists(), f'paused: {path}')


def jobs(short):
    parent = ROOT/rsp.pins()['models']['142b']['path']
    group = []
    for seed in ((SHORT,) if short else rsp.SEEDS):
        name = f'broad_{seed}'
        argv = rsp.command(seed, folder(short)/name, parent)
        if short:
            # Preserve the schedule horizon and all three no-swap thresholds.
            for flag in ('--steps','--checkpoint-every'):
                argv[argv.index(flag)+1] = str(rsp.METRICS)
        group.append(dict(name=name, seed=seed, updates=100 if short else 10000,
                          table_seed=rsp.SEEDS[0] if short else seed, argv=argv))
    return group


def rows(job):
    table = design.lineups(job['table_seed'])
    design.check_table(job['table_seed'], table)
    return table


def reference(seed):
    return rsp.directory(design.FAMILY, seed)/'train/config.json'


def config(job):
    """Predict entire pre-baseline config from the paired historical arm, not the new run."""
    seed = job['seed']
    dest = folder(seed == SHORT)/job['name']
    cfg = read(reference(job['table_seed']))
    cfg.update(evaluation_baseline=None, evaluation_baseline_identity=None)
    cfg['loadouts'].update(lineups=rows(job), set_file=str(dest/'lineups.txt'))
    if seed == SHORT:
        for sub in (cfg,cfg['selfplay'],cfg['native'],cfg['native']['env'],cfg['native']['train']):
            require(sub['seed'] == job['table_seed'], 'canary seed location')
            sub['seed'] = seed
        cfg.update(steps=2*rsp.METRICS, learner_steps=rsp.METRICS)
        cfg['native']['train']['total_timesteps'] = 3*rsp.METRICS
    return cfg


def sources():
    paths = [HERE/n for n in ('study.py','engine.py','run.py','audit.py','README.md','test_engine.py','test_run.py')]
    paths += [R/'mirror_train/trial.py',R/'mirror_train/deals.py',R/'exposure/build_private.py',
              R/'mx_clear/check.py',R/'response_debug/build_private.py',*(reference(seed) for seed in rsp.SEEDS)]
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


def check_sources(spec):
    require(sources() == spec['sources'], 'DC01 source drift')
    for group in ('inputs','sources'):
        for name,sha in spec['proposal'][group].items():
            require(digest(ROOT/name) == sha, 'input drift: '+name)
    require(design.pin(spec['proposal']) == PROPOSAL, 'proposal changed')


def upstream():
    require(mx.upstream() == D01_SUMMARY and read(A/'defense01/gate/summary.json')['advance'] is True,
            'D01 gate did not advance')
    from defense_audit import audit
    proof = audit.audit(A)
    require(proof['advance'] is True and proof['summary_sha256']==D01_SUMMARY and proof['pin']==mx.D01,
            'independent D01 proof changed')
    return D01_SUMMARY


def freeze():
    # One-way subprocess isolation: dry parser uses an import stub, engine uses real private _C.
    require(__debug__ and Path.cwd()==ROOT and Path(sys.prefix)==A/'venv', 'wrong interpreter or cwd')
    proposal = json.loads(subprocess.check_output([PYTHON,'-B','-c',
        'import sys;sys.path.insert(0,"train/research");from dc_train import plan as p;'
        'print(p.rsp.canonical(p.manifest()).decode())'], env=mx.cpu(),timeout=120))
    require(design.pin(proposal)==PROPOSAL, 'proposal drift')
    full,short = jobs(False), jobs(True)
    for job in full:
        require(job['argv'] == proposal['trials'][str(job['seed'])]['argv'], 'command drift')
    for fn in (lambda seed,i: seed^i, lambda seed,i: seed^((i*2654435761)&0xffffffff)^0x9e3779b9):
        seeds = {fn(job['seed'],i) for job in full+short for i in range(192)}
        require(len(seeds)==3*192 and 0 not in seeds,'worker seed collision')
    expected = {job['name']:design.pin(config(job)) for job in full+short}
    resolved = json.loads(subprocess.check_output([PYTHON,'-B',ENGINE,'resolve'], timeout=120,
        env=dict(mx.base_env(),**dict(rsp.TRAIN_ENV,CUDA_VISIBLE_DEVICES=''))))
    require(expected==resolved, 'resolved configuration changed')
    # Break the hash cycle by committing the entire panel with one sentinel.
    # The panel CLI verifies the inverse substitution using the real training pin.
    from dc_eval import run as ev
    panel = ev.freeze('0'*64)
    spec = dict(protocol='DC01',panel_design=ev.checksum(panel),trials=full,canary=short,configs=expected,sources=sources(),
                proposal=proposal,defense=D01_SUMMARY,defense_pin=mx.D01)
    check_sources(spec)
    return spec
