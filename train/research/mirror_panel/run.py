"""Mx01. Pin the entire screen before training. No trainer launch and no partial scoring."""
import argparse
import fcntl
import math
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from defense import trial as audit
from horizon import panel as h
from mirror_panel import fixture as m, score
from mirror_train import trial as train
from response import run as rsp
from response.run import canonical, digest, read, require
from teacher_screen import screen as t
from transfer_panel import fixture as f

OUT = train.OUT/'panel'
ENV = dict(t.ENV, BOPL_RL_LOG_DIR=str(OUT/'logs'))
PILOT = 185_000_000


def freeze():
    require(score.SEEDS == train.SEEDS and tuple(train.ARMS) == score.ARMS[:2], 'design mismatch')
    sources = [HERE/n for n in ('run.py','fixture.py','score.py','SCORING.md','README.md')]
    sources += [Path(module.__file__) for module in (f,t,h,audit,m.p,rsp)]
    sources += [m.p.MIX, f.ROOT/'native/data/map-set.json', f.ROOT/'eval/gpu_eval.c']
    plan = train.plan()
    return dict(protocol='Mx01', trainer=train.checksum(plan), teacher=t.check_pins(),
                s2=f.identify(f.GENERAL, 9)[0], environment=ENV, pilot=PILOT, panel=m.fingerprint(),
                inputs={str(path.relative_to(f.ROOT)):digest(path) for path in sources})


def identities(spec):
    receipts = train.verify(spec['trainer'])
    models = {k:f.identify(v, 9)[0] for k,v in m.OPP.items()}
    require(models['s2'] == spec['s2'] and models['base'] == rsp.pins()['models']['142b'], 'historical actor')
    require(set(receipts) == {j['name'] for j in train.jobs(False)}, 'missing or extra endpoint')
    for key, record in receipts.items():
        arm, seed = key.split('_')
        path = train.OUT/key/train.FINAL
        side = Path(str(path)+'.json')
        weight = digest(path)
        require(record['path'] == str(path) and record['endpoint'] == dict(sha256=weight, metadata_sha256=digest(side)),
                'wrong endpoint')
        meta = read(side)
        cfg = meta['config']
        require(meta['weights_sha256'] == weight and meta['learner_steps'] == train.STEPS
                and meta['step'] == train.PHYSICAL*train.UPDATES and meta['precision'] == 'float32'
                and cfg.get('weights','raw') == 'raw' and cfg['seed'] == int(seed)
                and cfg['loadouts']['mirror_share'] == train.ARMS[arm]
                and cfg['learner_delay_ticks'] == cfg['observation_delay_ticks'] == 0
                and f.gpu.layout.action_flags(cfg) == 0, 'invalid candidate: '+key)
        models[key] = dict(path=str(path.relative_to(f.ROOT)), receipt=audit.checksum(record), **record['endpoint'])
    require(len({v['sha256'] for v in models.values()}) == 8, 'duplicate policy')
    return models


def pilots(models):
    keys = ['base', 's2', 'close-brawl', 'magnet-pull']
    for i,key in enumerate([*keys, *sorted(set(models)-set(keys))]):
        yield key, keys[i%4], PILOT+1000*i


def check_parity(models, records):
    expected = set()
    for key, rival, base in pilots(models):
        expected.add(key)
        record = records[key]
        for field, name in [('a',key),('b',rival)]:
            v = models[name]
            require(record[field] == [v['sha256'],v['metadata_sha256']], 'preflight actor')
        require(record['device']=='cuda' and record['seed']==base and record['rows'] >= 992
                and math.isfinite(record['max_abs']) and record['max_abs'] >= 0, 'invalid preflight')
    require(set(records) == expected, 'incomplete preflight')


def guard(allow_self=False):
    train.guard()
    require(not (OUT/'PAUSE').exists(), 'panel paused')
    rsp.preflight(allow_self=allow_self)


def launch(spec, pin, models):
    with (f.A/'research-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard()
        require(not OUT.exists() and f.gpu._LIB is None, 'existing output or evaluator')
        deadline = time.monotonic()+3600
        def budget():
            left = int(deadline-time.monotonic())
            require(left > 0, 'panel timed out')
            signal.alarm(min(left, 600))
        budget()
        OUT.mkdir()
        for k in list(os.environ):
            if k.startswith('BOPL'):
                del os.environ[k]
        os.environ.update(ENV)
        torch = f.gpu.torch
        require(torch.cuda.device_count() == 1, 'expected one GPU')
        torch.set_float32_matmul_precision('highest')
        require(not torch.backends.cuda.matmul.allow_tf32, 'TF32 enabled')
        paths = {k:f.ROOT/model['path'] for k,model in models.items()}
        parity = {}
        for key, rival, base in pilots(models):
            guard(True)
            budget()
            parity[key] = h.preflight(paths[key], paths[rival], base, pairs=124)
        check_parity(models, parity)
        allocation = dict(spec=spec, pin=pin, models=models, parity=parity)
        audit.save(OUT/'plan.json', allocation)
        actors = {}
        for k,path in paths.items():
            actor = f.gpu.parse_participant(str(path), device='cuda', use_bf16=False)
            require(actor['path'] == str(path.resolve()) and actor['ablate'] == 112 and actor['actflags'] == 0
                    and not actor['actor'].use_bf16 and actor['actor'].aim_ar == 1, 'invalid actor: '+k)
            actors[k] = actor
        records = {}
        for name, _, left, right, kw in m.batches():
            guard(True)
            budget()
            path = OUT/f'{name}.jsonl'
            require(not path.exists(), 'duplicate block')
            a, b = paths[left], paths[right]
            result = f.gpu.evaluate_matchup(str(a), str(b), pa_loaded=actors[left], pb_loaded=actors[right],
                                            games_out=path, **kw)
            require(all(os.environ.get(k) == v for k,v in ENV.items()), 'environment drift')
            records[name] = audit.check_batch(name, a, b, kw, result, path)
            print(len(records), '/ 96 blocks complete', flush=True)
        budget()
        guard(True)
        require(freeze() == spec and identities(spec) == models, 'input drift')
        audit.save(OUT/'receipt.json', dict(allocation=audit.checksum(allocation), blocks=records))
        report = m.reconstruct(OUT, allocation)
        guard(True)
        audit.save(OUT/'summary.json', report)
        signal.alarm(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument('mode', choices=('check','run','verify'))
    ap.add_argument('--pin')
    args = ap.parse_args()
    spec = freeze()
    pin = audit.checksum(spec)
    if args.mode == 'check':
        print(canonical(dict(panel_pin=pin, trainer_pin=spec['trainer'], **spec['panel'])).decode(), end='')
        return
    require(pin == args.pin, 'panel pin mismatch')
    if args.mode == 'verify':
        require((OUT/'summary.json').is_file(), 'no complete panel')
    models = identities(spec)
    if args.mode == 'run':
        launch(spec, pin, models)
        print(OUT/'summary.json')
    else:
        parity = read(OUT/'plan.json')['parity']
        check_parity(models, parity)
        allocation = dict(spec=spec, pin=pin, models=models, parity=parity)
        report = m.reconstruct(OUT, allocation)
        require((OUT/'summary.json').read_bytes() == canonical(report), 'summary drift')
        print(canonical(report).decode(), end='')


if __name__ == '__main__':
    main()
