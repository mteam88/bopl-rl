"""One explicit exact-layout evaluation; preserve both historical designs."""
import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import signal
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from device_yield import idle
from layout_gate import gate as lg
from mirror_debug import run as repair
from mirror_panel import run as mx
from scratch_bridge import run as b
from response.run import A, ROOT, canonical, digest, read, require

B01 = '956b7aafe73c643cd491423b3b0030dcb07a84ad2f94c603f1454f2084303771'
TRAIN = 'c1346258da6f5c80c06a0eb6b252c94cce66c79dd78667e73f990444ca7c404c'
REPAIRED = 'cb1b266d74c32435266d5b9e6476234fbab53f47b22fad7d77b247e1ec615af2'
B, M = 'B02', 'Mx01-exact'
checksum = b.gate.checksum


@contextmanager
def bindings(name):
    require(b.h is mx.h and mx.train is b.train is repair.mx and b.h.gpu is mx.f.gpu, 'module identity')
    if name == B:
        yield
    else:
        require(name == M, 'unknown protocol')
        with patch.object(mx.train, 'plan', repair.plan), patch.object(mx.train, 'probe', repair.probe):
            yield


def folder(name):
    return A/'bridge02' if name == B else mx.OUT


def freeze(name):
    prior = (b if name == B else mx).freeze()
    if name == M:
        require(prior['trainer'] == TRAIN and checksum(dict(prior, trainer=repair.TRAIN)) == repair.PANEL,
                'original Mx01 drift')
    old = checksum(prior)
    require(old == (B01 if name == B else REPAIRED), 'pre-amendment drift')
    files = [HERE/'run.py', HERE/'README.md', idle.SOURCE, *lg.SOURCES]
    env = dict(prior['environment'], BOPL_RL_LOG_DIR=str(folder(name)/'logs'))
    return dict(prior, protocol=name, environment=env, previous=old,
                amendment={str(f.relative_to(ROOT)):digest(f) for f in files})


def upstream(spec):
    return dict(proof=b.provenance()) if spec['protocol'] == B else dict(models=mx.identities(spec))


def participants(name, evidence):
    if name == B:
        ids = {Path(k):v for k,v in evidence['proof']['models'].items()}
        flags = {path:flag for path,flag,_ in b.candidates()}
        flags[b.m.BASE] = 0
        require(ids.keys() == flags.keys() and len(ids) == 17, 'bridge roster')
        return {path:(path, ids[path], flags[path]) for path in ids}
    models = evidence['models']
    require(len(models) == 8, 'mirror roster')
    return {key:(ROOT/v['path'], [v['sha256'],v['metadata_sha256']], 0) for key,v in models.items()}


def pilots(name, roster):
    if name == B:
        return [(path,b.m.BASE,seed) for path,_,seed in b.candidates()]
    return list(mx.pilots(roster))


def validate(name, roster, parity):
    pairs = pilots(name, roster)
    require({str(k) for k,_,_ in pairs} == set(parity) and len(parity) == len(pairs)
            and {k for a,r,_ in pairs for k in (a,r)} == set(roster), 'incomplete pilots')
    for a,r,seed in pairs:
        lg.validate(parity[str(a)], roster[a][1], roster[r][1], seed)


def reconstruct(out, plan):
    name = plan['spec']['protocol']
    validate(name, participants(name, plan), plan['parity'])
    result = (b.reconstruct if name == B else mx.m.reconstruct)(out, plan)
    require(result['protocol'] == ('B01' if name == B else 'Mx01')
            and result['games'] == plan['spec']['panel']['games'], 'report identity')
    return dict(result, protocol=name)


def ready(out, *, allow_self=False):
    b.train.guard()
    for where in (A/'horizon01/panel', A/'defense01/gate', b.OUT, mx.OUT, out):
        require(not (where/'PAUSE').exists(), f'paused: {where}')
    b.rsp.preflight(allow_self=allow_self)


def load(item):
    path, identity, flags = item
    require(b.h.identify(path) == identity, 'actor drift: '+str(path))
    part = lg.load(b.h.gpu, path)
    actor = part['actor']
    require(part['path'] == str(path.resolve()) and part['ablate'] == 112 and part['actflags'] == flags
            and not actor.use_bf16 and actor.aim_ar == 1 and actor.layout_gate == lg.VERSION
            and b.h.identify(path) == identity, 'wrong actor: '+str(path))
    return part


def launch(spec, pin):
    name = spec['protocol']
    out = folder(name)
    env = spec['environment']
    gpu = b.h.gpu
    with (A/'research-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = time.monotonic()+3600

        def guard(start=False):
            left = int(deadline-time.monotonic())
            require(left > 0, 'panel timeout')
            signal.alarm(min(left, 600))
            idle.check(lambda **kw: ready(out, **kw), allow_self=not start)
            if not start:
                require(all(os.environ.get(k) == v for k,v in env.items()), 'environment drift')
                lg._precision('cuda')

        guard(True)
        require(not out.exists() and gpu._LIB is None and freeze(name) == spec and checksum(spec) == pin,
                'existing output, evaluator or input drift')
        evidence = upstream(spec)
        roster = participants(name, evidence)
        require(gpu._LIB is None, 'evaluator initialized before dispatch')
        guard(True)
        out.mkdir()
        for k in list(os.environ):
            if k.startswith('BOPL'):
                del os.environ[k]
        os.environ.update(env)
        gpu.torch.set_float32_matmul_precision('highest')
        require(gpu.torch.cuda.device_count() == 1, 'expected one device')
        actors = {key:load(item) for key,item in roster.items()}
        parity = {}
        for a,r,seed in pilots(name, roster):
            guard()
            parity[str(a)] = lg.preflight(b.h, actors[a], actors[r], seed)
        validate(name, roster, parity)
        plan = dict(spec=spec, pin=pin, parity=parity, **evidence)
        guard()
        b.gate.save(out/'plan.json', plan)
        records = {}
        total = 64 if name == B else 96
        for key, _, a, r, kw in (b if name == B else mx).m.batches():
            guard()
            path = out/f'{key}.jsonl'
            require(key not in records and not path.exists(), 'duplicate block')
            left, right = roster[a][0], roster[r][0]
            result = gpu.evaluate_matchup(str(left), str(right), pa_loaded=actors[a], pb_loaded=actors[r],
                                          games_out=path, **kw)
            records[key] = b.gate.check_batch(key, left, right, kw, result, path)
            print(len(records), '/', total, 'blocks complete', flush=True)
        guard()
        require(len(records) == total and freeze(name) == spec and upstream(spec) == evidence, 'input drift')
        guard()
        b.gate.save(out/'receipt.json', dict(allocation=checksum(plan), blocks=records))
        report = reconstruct(out, plan)
        guard()
        b.gate.save(out/'summary.json', report)
        signal.alarm(0)


def verify(spec, pin):
    out = folder(spec['protocol'])
    require((out/'summary.json').is_file(), 'panel not closed')
    plan = dict(spec=spec, pin=pin, parity=read(out/'plan.json')['parity'], **upstream(spec))
    report = reconstruct(out, plan)
    require((out/'summary.json').read_bytes() == canonical(report), 'summary drift')


def main():
    require(__debug__, 'optimized Python not supported')
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('name', choices=(B, M))
    parser.add_argument('mode', choices=('check','run','verify'))
    parser.add_argument('--pin')
    args = parser.parse_args()
    with bindings(args.name):
        spec = freeze(args.name)
        pin = checksum(spec)
        if args.mode == 'check':
            fields = dict(trainer=spec['trainer']) if args.name == M else {}
            print(canonical(dict(pin=pin, **fields, **spec['panel'])).decode(), end='')
            return
        require(pin == args.pin, 'wrong panel pin')
        if args.mode == 'run':
            launch(spec, pin)
        else:
            verify(spec, pin)
        print(folder(args.name)/'summary.json')


if __name__ == '__main__':
    main()
