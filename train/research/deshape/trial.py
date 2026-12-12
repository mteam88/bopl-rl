"""J01: one fresh, matched, single-factor trial. Only `run` can touch the GPU."""
import argparse
import fcntl
from functools import cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path[:0] = [str(R), str(R/'horizon')]
import reconcile as rc
from anchor_panel import fixture as f
from horizon_audit import audit
from paired_score import score
from response import run as rsp
from response.run import canonical, digest, read, require, expect

p = rc.p
ROOT, A = p.ROOT, p.A
OUT = A/'single01'  # one reservation across all three possible contrasts
TEMPLATE = rc.D/'legacy_12631/config.json'
D01 = '9eb47b28ea869d55d18961ae81c08de4ef3515f27954ad220827469222b1289c'
ENV = dict(rsp.TRAIN_ENV, BOPL_GPU_EVAL_LIB=str(A/'libbopl_gpu_eval.so'), BOPL_RL_LOG_DIR=str(OUT/'logs'))
FINAL = 'checkpoints/policy-1310720000-ema.bin'
PHYSICAL = p.STEPS*4//3
ALERT = re.compile(rb'pufferl_load_frozen_bank:|cuda(?: runtime)? (?:failure|error)|illegal memory access|'
                   rb'CUDA_ERROR_|CUBLAS_STATUS_(?!SUCCESS)|CUDNN_STATUS_(?!SUCCESS)|non[- ]?finite|\b(?:nan|inf|infinity)\b|Traceback \(most recent call last\)', re.I)


def checksum(obj):
    return sha256(canonical(obj)).hexdigest()


def order():
    orders = ['AB']*3 + ['BA']*3
    random.Random(0x5301).shuffle(orders)
    for seed, pair in zip(f.SEEDS, orders, strict=True):
        for arm in pair:
            yield arm, seed


def recipe(arm, factor):
    require(arm in score.ARMS and factor in ('direct', 'long', 'outcome'), 'invalid factor')
    return 'legacy' if arm == 'A' else factor


@cache
def common():
    # Use the frozen shell function as the source of truth. A dummy executable
    # captures argv *after* Bash expansion. No CUDA, game, or trainer invocation.
    require(digest(R/'renewable.sh') == '196e7086ee3bd748d5e0e0278d8074075150f276bcea7115daa580de51cb78e4', 'launcher')
    with tempfile.TemporaryDirectory() as tmp:
        stub = Path(tmp)/'venv/bin/python'
        stub.parent.mkdir(parents=True)
        stub.write_text('#!/bin/bash\nprintf \'%s\\0\' "$@"\n')
        stub.chmod(0o700)
        script = '''source train/research/renewable.sh "$1"; A=$1
STEPS=983040000 CHECKPOINT_EVERY=245760000
run legacy 1 --gamma .995 --ema-decay .9999 --prio-beta-fix 1 --anneal-lr-fix 1 --metrics-every 2457600'''
        subprocess.run(['/bin/bash','-c',script,'_',tmp], cwd=ROOT, check=True, stdout=subprocess.DEVNULL,
                       env={'PATH':'/usr/bin:/bin', 'PUFFDIR':str(rsp.fp32.PRIVATE)})
        args = (Path(tmp)/'legacy_1.log').read_bytes().decode().split('\0')
        require(args[:4] == ['-u','train/train.py','--output',tmp+'/legacy_1'] and args.pop() == '', 'capture')
        return tuple(args)


def command(kind, seed, dest):
    args = [str(rsp.PYTHON), '-B', *common()]
    args[args.index('--output')+1] = str(dest)
    args[args.index('--seed')+1] = str(seed)
    if kind == 'direct':
        i = args.index('--ema-decay')
        args[i:i] = ['--single-slot-only','1','--renewable-hold']
    elif kind == 'long':
        args[args.index('--gamma')+1] = '.9995'
    elif kind == 'outcome':
        for flag in ('--style', '--style-fade-steps'):
            i = args.index(flag)
            del args[i:i+2]
        args[args.index('--reward-kill')+1] = '0'
        args += ['--reward-self-death','0']
    else:
        require(kind == 'legacy', 'unknown recipe')
    return args


def config(kind, seed, initial=None, ema=False):
    cfg = read(TEMPLATE)
    native = cfg['native']
    for obj in (cfg, cfg['selfplay'], native, native['env'], native['train']):
        obj['seed'] = seed
    cfg.update(evaluation_baseline=None, evaluation_baseline_identity=None,
               native_binding_sha256=digest(rsp.BINDING))
    if initial:
        h, meta = p.identify(initial)
        cfg.update(evaluation_baseline=str(initial), evaluation_baseline_identity=dict(sha256=h,metadata_sha256=meta))
    if ema:
        cfg['weights'] = 'ema'
    if kind == 'outcome':
        cfg['reward'].update(kill=0., death=-0., self_death=-0.)
        cfg['style'] = None
        native['env']['reward_kill_milli'] = 0
    elif kind == 'direct':
        for obj in (cfg, native['env']):
            obj.update(single_slot_only=1, renewable_hold=1)
    elif kind == 'long':
        native['train']['gamma'] = .9995
    else:
        require(kind == 'legacy', 'unknown recipe')
    return cfg


def plan(factor):
    require(Path.cwd() == ROOT and __debug__ and Path(sys.prefix) == rsp.PYTHON.parent.parent, 'cwd/venv')
    require(digest(rc.D/'train.sha256') == '4b37742a3c21ad80e853945314d53786b005fab6e185bc00a1c0c1d877d00ee8', 'H01 inputs')
    subprocess.run(['sha256sum','--quiet','-c',rc.D/'train.sha256'], check=True)
    require(digest(TEMPLATE) == 'bba3ea004482632c633261db1bd4698e03661b622f216e278dd1263b7882d435', 'H01 config')
    require(digest(f.HERE/'frozen.json') == '0b87f4ac89f47a7de141fdd76e49e88b7cb8bf3c245671afff1fba5a03ab90cd', 'panel')
    anchors = f.verify()
    files = [HERE/'trial.py', HERE/'PROTOCOL.md', R/'paired_score/score.py', R/'paired_score/README.md',
             R/'horizon/reconcile.py', R/'horizon/panel.py', R/'horizon_audit/audit.py', R/'response/run.py',
             rc.D/'train.sha256', TEMPLATE, f.HERE/'frozen.json', R/'defense/trial.py']
    inputs = rsp.manifest(rsp.FAMILIES[0])['inputs']
    inputs.update({str(x.relative_to(ROOT)):digest(x) for x in files})
    train = rsp.trainer_module()
    trials = []
    streams = {((s ^ w)*747796405+2891336453) & 0xffffffff for s in f.SEEDS for w in range(128)}
    sides = {s ^ ((w*2654435761) & 0xffffffff) ^ 0x9e3779b9 for s in f.SEEDS for w in range(128)}
    require(len(streams | sides) == 2*6*128 and 0 not in streams | sides, 'worker stream collision')
    for arm, seed in order():
        kind = recipe(arm, factor)
        name = f'{arm}_{seed}'
        cmd = command(kind, seed, OUT/name)
        cfg = config(kind, seed)
        with patch.object(sys, 'argv', cmd[3:]):
            a = train.arguments()
        require(a.seed == seed and a.output == OUT/name and a.no_eval and a.no_in_run_rating and
                not a.init_weights and not a.resume and a.learner_delay == 0 and a.steps == p.STEPS and
                a.checkpoint_every == rc.RUNG and a.metrics_every == rsp.METRICS and
                a.single_slot_only == a.renewable_hold == (kind == 'direct') and not a.no_idle_hold and
                a.gamma == cfg['native']['train']['gamma'] and a.reward_timeout == -1 and not a.reward_self_death and
                a.reward_kill == cfg['reward']['kill'] and a.style_sha256 == (cfg['style'] or {}).get('sha256') and
                a.training_maps == cfg['training_maps'] and a.loadouts['kits'] == cfg['loadouts']['kits'], name)
        trials.append(dict(arm=arm, seed=seed, name=name, kind=kind, argv=cmd, initial_config=checksum(cfg)))
    return dict(protocol='J01', factor=factor, inputs=inputs, python=sys.version, environment=ENV,
                anchors=checksum(anchors), prerequisite=D01, trials=trials)


def check_log(log):
    data = log.read_bytes()
    require(data and not ALERT.search(data), f'training log alert: {log}')
    return sha256(data).hexdigest()


def check_init(dest, kind, seed):
    initial = dest/rsp.INITIAL
    cfg = config(kind, seed, initial)
    require(read(dest/'config.json') == cfg, f'config drift: {dest}')
    style = dest/'style.bin'
    require((not style.exists()) if not cfg['style'] else digest(style) == cfg['style']['sha256'], 'style mismatch')
    require(read(initial.with_suffix('.bin.json'))['config'] == config(kind, seed), 'initial config')
    return cfg['evaluation_baseline_identity']['sha256']


def check_metric(row, i, kind):
    step = i*rsp.METRICS or rc.BATCH
    expect(row, learner_steps=step, opponent_game_decisions=step//3, overlap=True)
    rc.clocks(row['update'], step, row['step'], row['native_agent_steps'])
    require(('style/early_kill' in row) == (kind != 'outcome'), 'style telemetry')
    require(all(math.isfinite(row[k]) for k in ('policy_loss','value_loss','kl','entropy','gradient_norm',
            'clip_fraction','mean_reward','learning_rate','learner_sps','advantage_std')), 'training nonfinite')


def check_ema(state_path, policy_path):
    # The checkpoint is fp32; resume state keeps the unrounded fp64 average.
    average = np.fromfile(state_path, dtype='<f8')
    with np.errstate(over='raise', invalid='raise'):
        require(np.isfinite(average).all() and average.astype('<f4').tobytes() == policy_path.read_bytes(),
                'stale or corrupt final EMA')


def check_progress(records):
    # Paired replicas intentionally share initialization only. Include both raw
    # and EMA, so recording raw twice or evaluating a frozen copy is detectable.
    seen = {r['initial'] for r in records.values()}
    for name, r in records.items():
        for path, (h, _) in r['checkpoints'].items():
            if path in ('policy-000000000.bin', 'policy-000000000-ema.bin'):
                require(h == r['initial'], f'{name}: inconsistent initial EMA')
            else:
                require(h not in seen, f'{name}: repeated weights: {path}')
                seen.add(h)


def check_pay(kind, telemetry, style_rows):
    # Learner sums, BOPL_REWARD_KILLS and BOPL_REWARD_DEATHS. The asynchronous
    # style stream is offset from these counters. Check exposure, not alignment.
    require(len(telemetry) == 16 and all(map(math.isfinite, telemetry)), 'telemetry counters')
    kills, deaths = telemetry[10:12]
    if kind == 'outcome':
        require(kills == deaths == 0 and not style_rows, 'unexpected shaping')
    else:
        require(kills > 0 > deaths and style_rows and min(style_rows) >= 0 and
                all(map(math.isfinite, style_rows)) and max(style_rows) > 0, 'missing shaping')


def receipt(dest, kind, seed):
    init = check_init(dest, kind, seed)
    state = read(dest/'pool/state.json')
    counts = state['counts']
    expect(counts, learner_steps=p.STEPS, game_steps=PHYSICAL, opponent_game_decisions=p.STEPS//3)
    rc.clocks(state['update_index'], p.STEPS, PHYSICAL, state['global_step'])
    raw = dest/'checkpoints'/f'policy-{PHYSICAL:09d}.bin'
    expect(state, checkpoint=str(raw))
    status = read(dest/'status.json')
    expect(status, status='complete', step=PHYSICAL, target_steps=PHYSICAL, learner_steps=p.STEPS,
           target_learner_steps=p.STEPS, checkpoint=str(raw), matches=counts['matches'])
    require(status == read(dest/'result.json') and 0 < status['elapsed'] < 7200, 'incomplete status')
    rc.pool_check(dest, state)
    ids = {}
    for at in range(0, PHYSICAL+1, rc.RUNG*4//3):
        for ema in (False, True):
            path = raw.parent/f"policy-{at:09d}{'-ema' if ema else ''}.bin"
            rc.path_check(path, rc.SIZE)
            meta = read(path.with_suffix('.bin.json'))
            expect(meta, step=at, learner_steps=at*3//4, step_unit='physical_player_decisions',
                   config=config(kind, seed, dest/rsp.INITIAL if at else None, ema))
            ids[path.name] = p.identify(path)
    require({x.name for x in raw.parent.iterdir()} == set(ids) | {n+'.json' for n in ids}, 'checkpoint debris')
    check_ema(state['ema'], dest/FINAL)
    style_rows = []
    with (dest/'metrics.jsonl').open('rb') as stream:
        for i in range(1+p.STEPS//rsp.METRICS):
            line = stream.readline()
            require(line.endswith(b'\n'), 'missing metric')
            row = json.loads(line)
            check_metric(row, i, kind)
            if kind != 'outcome':
                style_rows.append(row['style/early_kill'])
        require(not stream.read(1), 'extra metric')
    check_pay(kind, counts['telemetry'], style_rows)
    rc.roster_check(read(dest/'pool/roster.json'), read(dest/'config.json')['scripted_roster'], row)
    return dict(kind=kind, seed=seed, initial=init, checkpoints=ids, ema_state=digest(Path(state['ema'])),
                positive_style_rows=sum(x > 0 for x in style_rows), elapsed=status['elapsed'],
                sps=p.STEPS/status['elapsed'], overflow_last_forward_totals=row['set_overflow_total'],
                overflow_updates=row['set_overflow_updates'], log=check_log(dest.with_suffix('.log')),
                files={x:digest(dest/x) for x in ('metrics.jsonl','config.json','status.json','pool.jsonl',
                                                'pool/state.json','pool/roster.json')})


def select(report):
    # Fixed priority, not a ranking by observed effect size. Reversals need a new design.
    passed = [k for k in ('direct','long') if report['contrasts'][k]['replicate']]
    for k in passed:
        d = report['descriptive_only'][k]
        require(not any(d['reversal_within_seed'] + d['seed_reversal_by_stratum']), f'{k}: H01 reversal')
    return passed[0] if passed else 'outcome'


def base_env():
    return {k:os.environ[k] for k in ('HOME','PATH','LANG','TMPDIR','LD_LIBRARY_PATH') if k in os.environ}


def cpu_env():
    return dict(base_env(), CUDA_VISIBLE_DEVICES='', PYTHONNOUSERSITE='1', OPENBLAS_NUM_THREADS='1',
                OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')


def upstream(factor):
    require((A/'defense01/gate/summary.json').is_file(), 'D01 has not closed')
    env = cpu_env()
    for module, args in [(R/'defense/trial.py', ['verify','--pin',D01]), (R/'horizon/reconcile.py', [])]:
        subprocess.run([rsp.PYTHON,'-B',module,*args], env=env, check=True, stdout=subprocess.DEVNULL, timeout=300)
    logs = [rc.D/f'{k}_{s}.log' for k in p.ARMS for s in p.SEEDS] + sorted(rsp.OUT.glob('*/train.log'))
    require(len(logs) == 10, 'missing training logs')
    evidence = {str(x.relative_to(ROOT)):check_log(x) for x in logs}
    report = audit.audit(rc.D)
    require(select(report) == factor, 'wrong factor for closed H01')
    return dict(horizon=checksum(report), defense=digest(A/'defense01/gate/summary.json'), logs=evidence)


def guard():
    rsp.guard()
    require(not (OUT/'PAUSE').exists(), 'J01 paused')


def match(starts, seed, initial):
    require(starts.setdefault(seed, initial) == initial, 'different paired initializations')
    require(len(set(starts.values())) == len(starts), 'duplicate initialization')


def monitor(proc, dest, trial, starts):
    start = last = time.monotonic()
    previous = i = offset = 0
    while proc.poll() is None:
        guard()
        now = time.monotonic()
        require(now-start < 7200 and now-last < 600, 'wall or progress timeout')
        if (dest/'status.json').exists():
            status = read(dest/'status.json')
            step = status['learner_steps']
            expect(status, pid=proc.pid, target_learner_steps=p.STEPS, target_steps=PHYSICAL, step=step*4//3)
            require(previous <= step <= p.STEPS and step % rc.BATCH == 0, 'bad progress')
            if step > previous:
                if not previous:
                    match(starts, trial['seed'], check_init(dest, trial['kind'], trial['seed']))
                last, previous = now, step
                check_log(dest.with_suffix('.log'))
        if (dest/'metrics.jsonl').exists():
            with (dest/'metrics.jsonl').open('rb') as stream:
                stream.seek(offset)
                while (line := stream.readline()).endswith(b'\n'):
                    check_metric(json.loads(line), i, trial['kind'])
                    i, offset = i+1, stream.tell()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    require(proc.returncode == 0, f'{dest}: exit {proc.returncode}')


def train_one(trial, starts, lock):
    dest = OUT/trial['name']
    require(not dest.exists(), 'existing training output')
    env = dict(base_env(), **ENV)
    with dest.with_suffix('.log').open('xb') as log:
        proc = subprocess.Popen(trial['argv'], env=env, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
        try:
            monitor(proc, dest, trial, starts)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    result = receipt(dest, trial['kind'], trial['seed'])
    match(starts, trial['seed'], result['initial'])
    check_progress({**{x.parent.name:read(x) for x in OUT.glob('*/receipt.json')}, dest.name:result})
    p.save(dest/'receipt.json', result)


def verify_training(spec):
    starts, records = {}, {}
    for t in spec['trials']:
        dest = OUT/t['name']
        result = receipt(dest, t['kind'], t['seed'])
        require(result == read(dest/'receipt.json'), f'training changed: {dest}')
        match(starts, t['seed'], result['initial'])
        records[t['name']] = result
    check_progress(records)
    return records


def verify_cell(stem, paths, kw, direct, pin):
    path = stem.with_suffix('.jsonl')
    rec = read(stem.with_suffix('.json'))
    specs = [str(x.resolve()) for x in paths]
    expect(rec, key=dict(specs=specs, ids=[p.identify(x) for x in paths], settings=kw, panel=pin), sha256=digest(path))
    games = [json.loads(line) for line in path.read_bytes().splitlines()]
    p.validate(games, kw, specs, direct)
    result = rec['result']
    expect(result, delay_a=0, delay_b=0, games=2*f.N, pairs=f.N)
    # gpu_eval rounds elapsed separately; throughput cannot be exactly reconstructed.
    require(result['elapsed_s'] > 0 and result['games_per_min'] > 0, 'invalid eval clock')
    rebuilt = p.gpu.summarize_rows(games, label=' vs '.join(x.parent.name for x in paths))
    for k in ('elapsed_s','games_per_min'):
        rebuilt.pop(k)
    expect(result, **rebuilt)
    return games


def evaluate(spec, pin, training, *, play):
    folder = OUT/'panel'
    if play:
        folder.mkdir()
        for k in list(os.environ):
            if k.startswith('BOPL'):
                del os.environ[k]
        os.environ.update(ENV)
        torch = p.gpu.torch
        torch.set_float32_matmul_precision('highest')
        require(torch.cuda.device_count() == 1 and not torch.backends.cuda.matmul.allow_tf32, 'eval precision')
    files, matrix = set(), {}
    for j, t in enumerate(spec['trials']):
        candidate = OUT/t['name']/FINAL
        require(p.identify(candidate) == training[t['name']]['checkpoints'][candidate.name], 'changed EMA')
        for i, (name, opponent, kw) in enumerate(f.cells(t['seed'])):
            stem = folder/(t['name']+'_'+name)
            paths = (candidate, opponent)
            direct = t['kind'] == 'direct'
            if play:
                guard()
                torch.cuda.empty_cache()
                rsp.preflight(allow_self=True)
                signal.alarm(600)
            if name.endswith('_iid'):
                base = 96_000_000 + 1000*(j*len(f.OPP)+i//len(f.TRACKS))
                pf = folder/(stem.name+'_preflight.json')
                files.add(pf)
                if play:
                    require(not pf.exists(), 'existing preflight')
                    p.save(pf, p.preflight(*paths, base, pairs=f.N))
                stats = read(pf)
                expect(stats, a=p.identify(candidate), b=p.identify(opponent), seed=base, device='cuda')
                require(stats['rows'] >= 8*f.N and 0 <= stats['max_abs'] < .01, 'bad preflight')
            pair = {stem.with_suffix(ext) for ext in ('.json','.jsonl')}
            require(not pair & files, 'duplicate cell')
            files.update(pair)
            if play:
                require(not any(x.exists() for x in (*pair,stem.with_suffix('.partial'))), 'existing block')
                p.play(stem, paths, kw, direct, pin)
                require(all(os.environ[k] == v for k,v in ENV.items()), 'eval environment changed')
                signal.alarm(0)
            matrix[t['arm'], t['seed'], name] = verify_cell(stem, paths, kw, direct, pin)
    require(set(folder.iterdir()) == files, 'unexpected panel contents')
    return dict(evidence=checksum({x.name:digest(x) for x in sorted(files)}), **score.analyze(matrix))


def finish(spec, pin, proof, *, play):
    training = verify_training(spec)
    analysis = evaluate(spec, pin, training, play=play)
    if play:
        guard()
        require(verify_training(spec) == training, 'training drift')
    require(plan(spec['factor']) == spec and upstream(spec['factor']) == proof and
            read(OUT/'plan.json') == dict(spec=spec, pin=pin, upstream=proof), 'input drift')
    costs = {arm:[training[f'{arm}_{seed}']['elapsed'] for seed in f.SEEDS] for arm in score.ARMS}
    report = dict(pin=pin, factor=spec['factor'], training=checksum(training), seconds=costs, **analysis)
    if play:
        guard()
        p.save(OUT/'summary.json', report)
    require(read(OUT/'summary.json') == report, 'summary drift')
    print(json.dumps(report, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('mode', choices=('check','run','verify'))
    parser.add_argument('factor', choices=('direct','long','outcome'))
    parser.add_argument('--pin')
    args = parser.parse_args()
    spec = plan(args.factor)
    pin = checksum(spec)
    if args.mode == 'check':
        print(pin)
        return
    require(pin == args.pin, 'wrong J01 pin')
    proof = upstream(args.factor)
    if args.mode == 'verify':
        require((OUT/'summary.json').is_file(), 'not closed')
        finish(spec, pin, proof, play=False)
        return

    def stop(signum, frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGALRM, stop)
    with (A/'research-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard()
        rsp.preflight()
        require(shutil.disk_usage(A).free > 28 * 2**30, 'need 8 GiB beyond disk guard')
        OUT.mkdir()
        (OUT/'logs').mkdir()
        p.save(OUT/'plan.json', dict(spec=spec, pin=pin, upstream=proof))
        starts = {}
        for t in spec['trials']:
            guard()
            rsp.preflight()
            require(plan(args.factor) == spec, 'input drift between runs')
            print('Starting',t['name'],t['kind'],flush=True)
            train_one(t, starts, lock)
        require(plan(args.factor) == spec, 'input drift before eval')
        finish(spec, pin, proof, play=True)


if __name__ == '__main__':
    main()
