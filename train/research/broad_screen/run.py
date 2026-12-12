"""Conditional BR01 screen. One reservation; no retry, promotion, or training entry point."""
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
from broad_screen import fixture as f
from dc_eval import run as ev
from dc_run import run as parent
from response.run import A, ROOT, canonical, digest, read, require

DC = '4b14178b59b984a84c7e7dc200f06f3b1ef3261a70ed8357683a3ca3f75ce6a1'
SCHEDULE = '2bd592aa80b4a2d4ebb940be8eda2809690373ce18e8c219bca45baec9375898'
OUT = A/'br01-screen'
ENV = dict(ev.ENV, BOPL_RL_LOG_DIR=str(OUT/'logs'))


def rivals():
    pins = read(f.h.HERE/'frozen.json')['opponents']
    for key in f.RIVALS:
        path = f.PATHS[key]
        meta = read(path.with_suffix('.bin.json'))
        shape = meta['v4_shape']
        require(f.h.identify(path) == pins[key] and meta['architecture'] == ev.gpu.layout.V4_ARCHITECTURE
                and meta['precision'] == 'float32' and meta['action_sizes'] == ev.gpu.layout.ACTION_SIZES
                and (meta['hidden'], meta['num_layers'], meta['aim_ar'], meta['aim_fourier']) == (256,1,0,4)
                and (shape['critic_dim'], shape['ffn_dim'], shape['ablate']) == (384,0,f.WRITERS[key])
                and ev.gpu.layout.action_flags(meta['config']) == 0, 'foreign actor drift: '+key)
    return {key: pins[key] for key in f.RIVALS}


def freeze():
    src = ev.OUT/'summary.json'
    require(src.is_file(), 'DC01 not closed')
    report = ev.verify(parent.panel(parent.s.freeze()), DC, parent.verify_train)
    require(report['decisions']['replicate_g'] is True, 'no DC01 G nomination')
    models = {key: ev._pair(report['models'][key]) for key in f.PILOTS} | rivals()
    require(f.h is ev.horizon and f.dc is ev.panel and f.h.gpu is ev.gpu and len(models) == 5
            and len({p[0] for p in models.values()}) == 5, 'wrong roster or evaluator')
    design = f.fingerprint()
    require(design['schedule_sha256'] == SCHEDULE, 'schedule drift')
    sources = [HERE/x for x in ('run.py','fixture.py','README.md','test_run.py','test_fixture.py')]
    sources += [HERE.parent/'proposals/BROAD_REPLICATION.md', f.h.HERE/'frozen.json',
                Path(parent.__file__).resolve(), Path(ev.__file__).resolve()]
    return dict(protocol='BR01-screen', upstream=DC, summary_sha256=digest(src),
                receipt_sha256=report['receipt_sha256'], models=models, environment=ENV,
                paths={k: str(path.relative_to(ROOT)) for k,path in f.PATHS.items()}, panel=design,
                inputs={str(p.relative_to(ROOT)): digest(p) for p in sources})


def load(key, pair, device='cuda'):
    path = f.PATHS[key]
    require(f.h.identify(path) == pair, 'changed weights')
    part = ev.layout.load(ev.gpu, path, device=device)
    actor = part['actor']
    require(part['path'] == str(path.resolve()) and part['ablate'] == actor.ablate == f.WRITERS[key]
            and part['actflags'] == actor.actflags == 0 and not actor.use_bf16
            and (actor.hidden, actor.aim_ar) == ((512,1) if key in f.PILOTS else (256,0))
            and actor.layout_gate == ev.layout.VERSION and f.h.identify(path) == pair, 'routing: '+key)
    return part


def validate(spec, parity):
    pilots = list(f.pilots())
    require(len(pilots) == len(parity) == 6 and {(a,b) for a,b,_ in pilots} == set(f.matchups()),
            'incomplete parity')
    for a,b,seed in pilots:
        ev.layout.validate(parity[a+'/'+b], spec['models'][a], spec['models'][b], seed)


def reconstruct(plan, folder):
    validate(plan['spec'], plan['parity'])
    require((folder/'plan.json').read_bytes() == canonical(plan), 'plan drift')
    names = {x[0] for x in f.batches()}
    require(len(names) == 72 and names == {x.stem for x in folder.glob('*.jsonl')}, 'batch drift')
    stream, blocks, rows = sha256(), {}, []
    for name,i,a,b,kw in f.batches():
        data = (folder/(name+'.jsonl')).read_bytes()
        raw = f.dc.p.validated(data, f.PATHS[a], f.PATHS[b], kw)
        blocks[name] = ev.teacher.receipt(data, raw)
        for game in raw:
            r = f.dc.p.compact(dict(block=i, pilot=a, rival=b), game)
            stream.update(canonical(r))
            rows.append(r)
    receipt = folder/'receipt.json'
    require(receipt.read_bytes() == canonical(dict(allocation=ev.checksum(plan), blocks=blocks)),
            'receipt drift')
    return dict(f.score(rows), pin=plan['pin'], scored_sha256=stream.hexdigest(), receipt_sha256=digest(receipt))


def dispatch(spec, pin, guard):
    actors = {key: load(key,pair) for key,pair in spec['models'].items()}
    parity = {}
    for a,b,seed in f.pilots():
        guard()
        parity[a+'/'+b] = ev.layout.preflight(f.h, actors[a], actors[b], seed)
    validate(spec, parity)
    plan = dict(spec=spec, pin=pin, parity=parity)
    guard()
    ev.trial.save(OUT/'plan.json', plan)
    blocks = {}
    for name,_,a,b,kw in f.batches():
        guard()
        path = OUT/(name+'.jsonl')
        require(name not in blocks and not path.exists(), 'repeated batch')
        left, right = f.PATHS[a], f.PATHS[b]
        result = ev.gpu.evaluate_matchup(str(left),str(right),pa_loaded=actors[a],pb_loaded=actors[b],
                                         games_out=path, **kw)
        blocks[name] = ev.trial.check_batch(name,left,right,kw,result,path)
        print(len(blocks), '/ 72 blocks complete', flush=True)
    require(len(blocks) == 72, 'missing batch')
    return plan, blocks


def launch(spec,pin):
    require(ev.checksum(spec) == pin, 'wrong pin')
    with (A/'research-gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline = time.monotonic()+2700

        def guard(start=False):
            left = int(deadline-time.monotonic())
            require(left > 0 and not (OUT/'PAUSE').exists(), 'paused or timed out')
            signal.alarm(min(left,600))
            if start:
                ev.ready()
                require(not OUT.exists() and ev.gpu._LIB is None, 'existing output or evaluator')
            else:
                ev._boundary(deadline)
                require(not (OUT/'PAUSE').exists() and
                        {k:v for k,v in os.environ.items() if k.startswith('BOPL')} == ENV, 'pause or env drift')
                ev.layout._precision('cuda')

        try:
            guard(True)
            require(ev.checksum(freeze()) == pin, 'input drift')
            guard(True)
            OUT.mkdir(mode=0o700)
            os.environ.update(ENV)
            ev.gpu.torch.set_float32_matmul_precision('highest')
            require(ev.gpu.torch.cuda.device_count() == 1, 'need one visible device')
            guard()
            plan, blocks = dispatch(spec,pin,guard)
            guard()
            require(ev.checksum(freeze()) == pin, 'changed upstream or inputs')
            guard()
            ev.trial.save(OUT/'receipt.json', dict(allocation=ev.checksum(plan), blocks=blocks))
            report = reconstruct(plan, OUT)
            guard()
            ev.trial.save(OUT/'summary.json', report)
        finally:
            signal.alarm(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('mode', choices=('check','run','verify'))
    parser.add_argument('--pin')
    args = parser.parse_args()
    require(not any(k.startswith('BOPL') for k in os.environ) and os.getenv('NVIDIA_TF32_OVERRIDE')=='0',
            'clean environment with TF32 off required')
    summary = OUT/'summary.json'
    if args.mode == 'verify':
        require(summary.is_file(), 'screen not closed')
    spec = freeze()
    pin = ev.checksum(spec)
    if args.mode == 'check':
        print(pin)
        return
    require(pin == args.pin, 'wrong screen pin')
    if args.mode == 'run':
        launch(spec,pin)
    else:
        plan = dict(spec=spec, pin=pin, parity=read(OUT/'plan.json')['parity'])
        require(summary.read_bytes() == canonical(reconstruct(plan,OUT)), 'summary drift')
    print(summary)


if __name__ == '__main__':
    main()
