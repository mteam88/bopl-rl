"""D01 stage 1 only. Check or verify on CPU. Run both responses and then the gate, never students."""
import argparse
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from defense import panel as p
from response import run as rsp
from response.run import canonical, digest, read, require
from teacher_screen import screen as t

OUT = p.D/'gate'
ENV = dict(t.ENV, BOPL_RL_LOG_DIR=str(OUT/'logs'))
H01 = ['c18cc304b384697f37384a58d1c1117ed01ae405054fd81677aca3fe4eb0fa50',
       '6d8d84fcea420115e2e7fe72fa7b0a103c8bbef0eceb14669d030c677f62f871']


def checksum(obj):
    return sha256(canonical(obj)).hexdigest()


def freeze():
    files = [HERE/name for name in ('trial.py', 'wait.py', 'panel.py', 'score.py', 'README.md', 'SCORING.md')]
    plan = rsp.manifest(p.FAMILY)
    panel = p.fingerprint()
    require(panel['schedule_sha256'] == '661be360b5c1399d5b2540346398d745942b25d36239835806705b4c5b749ee3',
            'schedule drift')
    spec = dict(protocol='D01 gate', family=p.FAMILY, responses=checksum(plan), teacher=t.check_pins(),
                horizon=H01, environment=ENV, panel=panel,
                inputs={str(f.relative_to(p.ROOT)):digest(f) for f in files})
    return spec, plan


def dependencies():
    """Check completion, not which policy won. No condition on H01/Tch01 scores."""
    folder = p.A/'horizon01/panel'
    summary = read(folder/'summary.json')
    expected = {f'{arm}_{seed}_{opp}_{track}' for arm in ('legacy','direct','long','directlong')
                for seed in (12631,12632) for opp in ('k2','r2','p1') for track in ('random','mirror')}
    require(summary['panel'] == H01 and expected == set(summary['blocks']), 'wrong H01 panel')
    for name in expected:
        receipt = read(folder/f'{name}.json')
        result = receipt['result']
        require(summary['blocks'][name]['games'] == result['games'] == 992 and
                result['delay_a'] == result['delay_b'] == 0 and receipt['key']['panel'] == H01
                and receipt['sha256'] == digest(folder/f'{name}.jsonl'), 'invalid H01 receipt')
    require((t.OUT/'summary.json').read_bytes() == canonical(t.score(t.OUT)), 'invalid Tch01 result')
    return dict(horizon=digest(folder/'summary.json'), teacher=digest(t.OUT/'summary.json'))


def identities(plan):
    models = {'base': t.identify(p.BASE, 9)[0]}
    require(models['base'] == rsp.pins()['models']['142b'], 'base mismatch')
    for seed in rsp.SEEDS:
        receipt = rsp.verify(plan, seed)
        arm = f'r{seed}'
        path = p.endpoint(arm, 0)
        require(receipt['path'] == str(path) and receipt['endpoint'] == rsp.trainer_module().checkpoint_identity(path),
                'wrong response')
        models[arm] = dict(path=str(path), receipt=checksum(receipt), **receipt['endpoint'])
    require(len({m['sha256'] for m in models.values()}) == 3, 'duplicate models')
    return models


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    with tmp.open('xb') as out:
        out.write(canonical(obj))
    require(not path.exists(), 'would overwrite ' + str(path))
    tmp.rename(path)


def check_batch(name, a, b, kw, result, path):
    data = path.read_bytes()
    receipt = t.receipt(data, p.validated(data, a, b, kw))
    for field in ('games','pairs','delay_a','delay_b','wins','losses','draws'):
        require(type(result[field]) is int and result[field] == receipt[field], f'{name}: {field}')
    return receipt


def run_gate(spec, plan, pin):
    with (p.A/'research-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rsp.preflight()
        require(freeze() == (spec, plan) and checksum(spec) == pin, 'gate input drift')
        models = identities(plan)
        OUT.mkdir()
        for k in list(os.environ):
            if k.startswith('BOPL'):
                del os.environ[k]
        os.environ.update(ENV)
        torch = p.gpu.torch
        deadline = time.monotonic() + 3600
        signal.alarm(600)
        require(torch.cuda.device_count() == 1, 'expected one visible GPU')
        torch.set_float32_matmul_precision('highest')
        require(not torch.backends.cuda.matmul.allow_tf32, 'TF32 enabled')
        actors = {}
        for arm in models:
            path = p.endpoint(arm, 0)
            actor = p.gpu.parse_participant(str(path), device='cuda', use_bf16=False)
            require(actor['path'] == str(path.resolve()) and actor['ablate'] == 112 and actor['actflags'] == 0
                    and not actor['actor'].use_bf16 and actor['actor'].aim_ar == 1, f'bad actor: {arm}')
            actors[path] = actor
        records = {}
        for name, _, a, b, kw in p.blocks('gate'):
            rsp.preflight(allow_self=True)
            left = int(deadline-time.monotonic())
            require(left > 0, 'gate timeout')
            signal.alarm(min(left, 600))
            path = OUT/f'{name}.jsonl'
            require(not path.exists(), 'duplicate block')
            result = p.gpu.evaluate_matchup(str(a), str(b), pa_loaded=actors[a], pb_loaded=actors[b],
                                            games_out=path, **kw)
            require(all(os.environ[k] == v for k,v in ENV.items()), 'environment drift')
            records[name] = check_batch(name, a, b, kw, result, path)
            print(len(records), '/ 48 blocks complete', flush=True)
        rsp.guard()
        require(freeze() == (spec, plan) and identities(plan) == models, 'inputs changed during play')
        save(OUT/'receipt.json', dict(pin=pin, models=models, blocks=records))
        report = p.results('gate', OUT, pin, models)
        save(OUT/'summary.json', report)
        signal.alarm(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument('mode', choices=('check','run','verify'))
    ap.add_argument('--pin')
    args = ap.parse_args()
    spec, plan = freeze()
    pin = checksum(spec)
    if args.mode == 'check':
        print(pin)
        return
    require(pin == args.pin, 'wrong trial pin')
    prereq = dependencies()
    allocation = dict(spec=spec, pin=pin, upstream=prereq)
    if args.mode == 'verify':
        require((p.D/'plan.json').read_bytes() == canonical(allocation), 'plan mismatch')
        report = p.results('gate', OUT, pin, identities(plan))
        require((OUT/'summary.json').read_bytes() == canonical(report), 'summary mismatch')
        print(canonical(report).decode(), end='')
        return
    def stop(signum, frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM, stop)
    rsp.preflight()
    require(not rsp.OUT.exists(), 'existing response output')
    p.D.mkdir()
    save(p.D/'plan.json', allocation)
    for seed in rsp.SEEDS:
        require(freeze() == (spec,plan), 'input drift between seeds')
        print('Starting response', seed, flush=True)
        rsp.launch(plan, seed, spec['responses'])
    require(dependencies() == prereq and (p.D/'plan.json').read_bytes() == canonical(allocation), 'plan drift')
    run_gate(spec, plan, pin)
    print(OUT/'summary.json')


if __name__ == '__main__':
    main()
