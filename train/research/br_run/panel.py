"""BR01 mixed-width panel. Reuse DC01 checks without changing frozen study files."""
import fcntl
import os
import re
import signal
import time
from unittest.mock import patch

from br_panel import fixture as f, score
from br_run import study as s
from broad_screen import run as br
from broad_screen.run import ev
from response.run import A, ROOT, canonical, digest, read, require

OUT = s.folder(False)/'panel'
ENV = dict(ev.ENV, BOPL_RL_LOG_DIR=str(OUT/'logs'))
SCHEDULE = '0b6a4483728b2c854cf9f2c2d3470d85625563f6a4f9f90a73a127209cd220e0'


def freeze(trainer):
    require(re.fullmatch('[0-9a-f]{64}', trainer) and f.h is ev.horizon and f.h.gpu is ev.gpu
            and f.dc is ev.panel and f.screen is br.f and s.rsp is ev.rsp is f.rsp, 'study identity')
    panel = f.fingerprint()
    require(panel['schedule_sha256'] == SCHEDULE, 'schedule drift')
    history = ev._historical()
    models = {k: ev._pair(history[k]) for k in ('base', *f.KIN)} | br.rivals()
    require(all(f.h.identify(f.PATHS[k]) == pair for k,pair in models.items()), 'historical actor drift')
    return dict(protocol='BR01-replication', trainer=trainer, historical=models, panel=panel,
                environment=ENV, gate=ev.layout.VERSION, teacher=ev.teacher.check_pins(), sources=s.sources())


def roster(models):
    require(set(models) == set(f.PATHS) and len({pair[0] for pair in models.values()}) == 11,
            'duplicate or missing participant')


def identities(spec, verify_train):
    verified = verify_train(spec['trainer'])
    require(set(verified) == set(f.SEEDS), 'training roster')
    models = spec['historical'].copy()
    parent = s.prior()['parent']
    with patch.object(ev, 'panel', f):
        for seed in f.SEEDS:
            key = f'g{seed}'
            model = ev._endpoint(key, seed, f.design.lineups(seed), parent)
            require(ev._pair(model) == verified[seed], 'endpoint drift: '+key)
            models[key] = verified[seed]
    roster(models)
    require(all(f.h.identify(f.PATHS[k]) == pair for k,pair in models.items()), 'participant drift')
    return models


def load(key, pair, device='cuda'):
    if key in f.FOREIGN:
        require(f.PATHS[key] == br.f.PATHS[key] and f.WRITERS[key] == br.f.WRITERS[key], 'foreign routing')
        return br.load(key, pair, device)
    path = f.PATHS[key]
    require(f.h.identify(path) == pair, 'changed weights: '+key)
    part = ev.layout.load(ev.gpu, path, device=device)
    actor = part['actor']
    require(part['path'] == str(path.resolve()) and part['ablate'] == actor.ablate == f.WRITERS[key] == 112
            and part['actflags'] == actor.actflags == 0 and not actor.use_bf16
            and (actor.hidden, actor.aim_ar) == (512,1) and actor.layout_gate == ev.layout.VERSION
            and f.h.identify(path) == pair, 'routing: '+key)
    return part


def validate(models, parity):
    roster(models)
    probes = list(f.pilots())
    require(len(probes) == len(parity) == 28 and set(parity) == {a+'/'+b for a,b,_ in probes}, 'pilot roster')
    for a,b,seed in probes:
        ev.layout.validate(parity[a+'/'+b], models[a], models[b], seed)


def reconstruct(plan):
    validate(plan['models'], plan['parity'])
    receipt = OUT/'receipt.json'
    result = score.score(f.validated_records(OUT, plan, receipt))
    require(result['protocol'] == plan['spec']['protocol'] and result['games'] == plan['spec']['panel']['games'],
            'summary identity')
    return dict(result, pin=plan['pin'], receipt_sha256=digest(receipt))


def dispatch(spec, pin, models, guard):
    actors = {k:load(k,pair) for k,pair in models.items()}
    parity = {}
    for a,b,seed in f.pilots():
        guard()
        parity[a+'/'+b] = ev.layout.preflight(f.h, actors[a], actors[b], seed)
    validate(models, parity)
    plan = dict(spec=spec, pin=pin, models=models, parity=parity)
    guard()
    ev.trial.save(OUT/'plan.json', plan)
    blocks = {}
    for name,_,a,b,kw in f.batches():
        guard()
        path = OUT/(name+'.jsonl')
        require(name not in blocks and not path.exists(), 'duplicate batch')
        left, right = f.PATHS[a], f.PATHS[b]
        result = ev.gpu.evaluate_matchup(str(left),str(right),pa_loaded=actors[a],pb_loaded=actors[b],
                                         games_out=path, **kw)
        blocks[name] = ev.trial.check_batch(name,left,right,kw,result,path)
        print(len(blocks), '/', f.BATCHES, 'blocks complete', flush=True)
    require(len(blocks) == f.BATCHES, 'missing batch')
    return plan, blocks


def boundary(deadline, *, training):
    ready = ev.ready
    def checked(*, allow_self):
        s.guard()
        ready(allow_self=allow_self and not training)
    with patch.object(ev,'ready',checked):
        ev._boundary(deadline)
    s.guard()


def participants(spec, pin, verify_train):
    require(ev.checksum(spec) == pin, 'wrong panel pin')
    models = identities(spec, verify_train)
    require(ev.checksum(freeze(spec['trainer'])) == pin, 'panel inputs changed')
    return models


def launch(spec, pin, verify_train):
    with (A/'research-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline = time.monotonic()+10800

        def guard(start=False, proof=False):
            left = int(deadline-time.monotonic())
            require(left > 0, 'panel timeout')
            signal.alarm(min(left, 900 if proof else 600))
            s.guard()
            if start:
                ev.ready()
                require(not OUT.exists() and ev.gpu._LIB is None, 'existing output or evaluator')
            else:
                boundary(deadline, training=False)
                require({k:v for k,v in os.environ.items() if k.startswith('BOPL')} == ENV, 'environment drift')
                ev.layout._precision('cuda')

        try:
            guard(start=True, proof=True)
            models = participants(spec, pin, verify_train)
            guard(start=True)
            OUT.mkdir(mode=0o700)
            for k in list(os.environ):
                if k.startswith('BOPL'):
                    del os.environ[k]
            os.environ.update(ENV)
            ev.gpu.torch.set_float32_matmul_precision('highest')
            require(ev.gpu.torch.cuda.device_count() == 1, 'expected one device')
            guard()
            plan, blocks = dispatch(spec, pin, models, guard)
            guard(proof=True)
            require(participants(spec, pin, verify_train) == models, 'participants changed')
            guard()
            ev.trial.save(OUT/'receipt.json', dict(allocation=ev.checksum(plan), blocks=blocks))
            report = reconstruct(plan)
            guard()
            ev.trial.save(OUT/'summary.json', report)
        finally:
            signal.alarm(0)


def verify(spec, pin, verify_train):
    summary = OUT/'summary.json'
    require(summary.is_file(), 'panel not closed')
    models = participants(spec, pin, verify_train)
    plan = dict(spec=spec, pin=pin, models=models, parity=read(OUT/'plan.json')['parity'])
    report = reconstruct(plan)
    require(summary.read_bytes() == canonical(report), 'summary drift')
    return report
