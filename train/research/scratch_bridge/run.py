"""B01: fixed paired test of every H01 trajectory. Only run can play games."""
import argparse
import fcntl
from hashlib import sha256
from itertools import product
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from defense import trial as gate
from deshape import trial as j
from horizon import panel as h
from horizon_audit import audit
from mirror_train import trial as train
from response import run as rsp
from response.run import A, ROOT, canonical, digest, read, require
from scratch_bridge import fixture as m, score as s
from teacher_screen import screen as t
from transfer_panel import fixture as f

OUT, SOURCE = A/'bridge01', A/'horizon01'
ENV = dict(t.ENV, BOPL_RL_LOG_DIR=str(OUT/'logs'))
RECONCILE = h.HERE/'reconcile.py'


def candidates():
    for i, (arm, seed, rung) in enumerate(product(s.ARMS, s.SEEDS, s.RUNGS)):
        yield m.candidate(arm, seed, rung), m.FLAGS[arm], 193_000_000 + 1000*i


def freeze():
    require(s.SEEDS == h.SEEDS and s.ARMS == h.ARMS and s.RUNGS == (h.STEPS//2, h.STEPS), 'design')
    require(h.identify(m.BASE) == list(m.BASE_ID) and h.freeze() == read(h.HERE/'frozen.json'), 'anchor')
    files = [HERE/'README.md', Path(__file__).resolve(), RECONCILE, m.p.MIX, ROOT/'eval/gpu_eval.c',
             ROOT/'native/data/map-set.json', *(h.HERE/x for x in audit.PINS)]
    files += [Path(x.__file__) for x in (m, s, m.p, gate, j, rsp, train, audit, f, t)]
    return dict(protocol='B01', environment=ENV, teacher=t.check_pins(), defense=train.D01,
                panel=m.fingerprint(), inputs={str(x.relative_to(ROOT)):digest(x) for x in files})


def provenance():
    # No reading a partial campaign or choosing models from its scores.
    audit.closed(SOURCE)
    defense = train.upstream()
    logs = [SOURCE/f'{arm}_{seed}.log' for arm, seed in product(s.ARMS, s.SEEDS)] + sorted(rsp.OUT.glob('*/train.log'))
    require(len(logs) == 10, 'training log count')
    hashes = {str(path.relative_to(A)):train.check_log(path) for path in logs}
    subprocess.run([rsp.PYTHON, '-B', RECONCILE], env=train.cpu(), check=True, cwd=ROOT,
                   timeout=300, stdout=subprocess.DEVNULL)
    report = audit.audit(SOURCE)
    endpoints, _ = h.checkpoints(SOURCE)
    ids = {str(m.BASE):h.identify(m.BASE)}
    require(ids[str(m.BASE)] == list(m.BASE_ID), 'incumbent')
    for arm, seed, rung in product(s.ARMS, s.SEEDS, s.RUNGS):
        path = m.candidate(arm, seed, rung)
        require(m.candidate(arm, seed, h.STEPS) == endpoints[seed, arm], 'endpoint')
        identity, meta = audit.identity(path)
        cfg = meta['config']
        require(meta['precision'] == 'float32' and meta['learner_steps'] == rung and meta['step'] == rung*4//3
                and cfg['weights'] == 'ema' and h.gpu.layout.action_flags(cfg) == m.FLAGS[arm]
                and h.recipe(cfg, seed, arm) == h.recipe(read(path.parents[1]/'config.json'), seed, arm),
                'wrong EMA: '+str(path))
        if rung == h.STEPS:
            state = read(path.parents[1]/'pool/state.json')
            j.check_ema(state['ema'], path)
        ids[str(path)] = identity
    require(len({x[0] for x in ids.values()}) == 17, 'duplicate actor')
    return dict(models=ids, horizon=gate.checksum(report), defense=defense, logs=hashes)


def validate_parity(models, parity):
    require(set(parity) == {str(path) for path, _, _ in candidates()}, 'missing preflight')
    for path, _, base in candidates():
        row = parity[str(path)]
        require(row['a'] == models[str(path)] and row['b'] == models[str(m.BASE)] and row['device'] == 'cuda'
                and row['seed'] == base and row['rows'] >= 992 and math.isfinite(row['max_abs'])
                and row['max_abs'] >= 0, 'preflight identity')


def reconstruct(folder, plan):
    validate_parity(plan['proof']['models'], plan['parity'])
    require((folder/'plan.json').read_bytes() == canonical(plan), 'allocation drift')
    blocks, stream = {}, sha256()
    def rows():
        for name, label, a, b, kw in m.batches():
            data = (folder/f'{name}.jsonl').read_bytes()
            batch = m.validated(data, a, b, kw)
            blocks[name] = t.receipt(data, batch)
            for row in batch:
                item = m.compact(label, row)
                stream.update(canonical(item))
                yield item
        require({x.stem for x in folder.glob('*.jsonl')} == set(blocks), 'extra batch')
        require((folder/'receipt.json').read_bytes() == canonical(dict(allocation=gate.checksum(plan), blocks=blocks)),
                'receipt drift')
    report = s.score(rows())
    return dict(report, pin=plan['pin'], scored_sha256=stream.hexdigest(), receipt=digest(folder/'receipt.json'))


def launch(spec, pin, proof):
    with (A/'research-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = time.monotonic()+3600
        def guard(start=False):
            left = int(deadline-time.monotonic())
            require(left > 0 and not (OUT/'PAUSE').exists(), 'B01 timeout or pause')
            signal.alarm(min(left, 600))
            train.guard()
            rsp.preflight(allow_self=not start)
        guard(True)
        require(not OUT.exists() and h.gpu._LIB is None, 'existing output or evaluator')
        OUT.mkdir()
        for key in list(os.environ):
            if key.startswith('BOPL'):
                del os.environ[key]
        os.environ.update(ENV)
        torch = h.gpu.torch
        torch.set_float32_matmul_precision('highest')
        require(torch.cuda.device_count() == 1 and not torch.backends.cuda.matmul.allow_tf32, 'device or precision')
        parity = {}
        for path, _, base in candidates():
            guard()
            parity[str(path)] = h.preflight(path, m.BASE, base, pairs=124)
        validate_parity(proof['models'], parity)
        plan = dict(spec=spec, pin=pin, proof=proof, parity=parity)
        gate.save(OUT/'plan.json', plan)
        actors, blocks = {}, {}
        for path, flags, _ in [(m.BASE, 0, None), *candidates()]:
            actor = h.gpu.parse_participant(str(path), device='cuda', use_bf16=False)
            require(actor['path'] == str(path.resolve()) and actor['ablate'] == 112 and actor['actflags'] == flags
                    and not actor['actor'].use_bf16 and actor['actor'].aim_ar == 1, 'actor: '+str(path))
            actors[path] = actor
        for name, _, a, b, kw in m.batches():
            guard()
            path = OUT/f'{name}.jsonl'
            require(not path.exists() and all(os.environ.get(k) == v for k,v in ENV.items()), 'output/env drift')
            result = h.gpu.evaluate_matchup(str(a), str(b), pa_loaded=actors[a], pb_loaded=actors[b], games_out=path, **kw)
            blocks[name] = gate.check_batch(name, a, b, kw, result, path)
            print(len(blocks), '/ 64 blocks complete', flush=True)
        guard()
        require(freeze() == spec and provenance() == proof, 'input drift')
        gate.save(OUT/'receipt.json', dict(allocation=gate.checksum(plan), blocks=blocks))
        report = reconstruct(OUT, plan)
        guard()
        gate.save(OUT/'summary.json', report)
        signal.alarm(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument('mode', choices=('check','run','verify'))
    ap.add_argument('--pin')
    args = ap.parse_args()
    spec = freeze()
    pin = gate.checksum(spec)
    if args.mode == 'check':
        print(canonical(dict(pin=pin, **spec['panel'])).decode(), end='')
        return
    require(pin == args.pin, 'B01 pin mismatch')
    if args.mode == 'verify':
        require((OUT/'summary.json').is_file(), 'panel not closed')
    proof = provenance()
    if args.mode == 'run':
        launch(spec, pin, proof)
    else:
        plan = dict(spec=spec, pin=pin, proof=proof, parity=read(OUT/'plan.json')['parity'])
        report = reconstruct(OUT, plan)
        require((OUT/'summary.json').read_bytes() == canonical(report), 'summary drift')
    print(OUT/'summary.json')


if __name__ == '__main__':
    main()
