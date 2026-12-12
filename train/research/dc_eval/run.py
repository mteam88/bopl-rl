"""Prospective DC01 evaluation. Only the outer study CLI may dispatch this module."""

import fcntl
from hashlib import sha256
import os
from pathlib import Path
import re
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
R = HERE.parent
# Keep research and evaluator names out of the caller's import search path. In
# particular, do not import a bare run, trial, score or trainer CLI.
_saved = sys.path[:]
try:
    sys.path.insert(0, str(R))
    import gpu_guard
    from dc_panel import fixture as panel, score
    from dc_run import study
    from defense import trial
    from defense_audit import audit as independent
    from device_yield import idle
    from horizon import panel as horizon
    from layout_gate import gate as layout
    from response import run as rsp
    from response.run import A, ROOT, canonical, digest, read, require
    from teacher_screen import screen as teacher
    from transfer_panel import fixture as fixture
finally:
    sys.path[:] = _saved

OUT = A / 'dc01/panel'
ENV = dict(teacher.ENV, BOPL_RL_LOG_DIR=str(OUT / 'logs'))
checksum = trial.checksum
gpu = fixture.gpu
BATCHES = 124
WAIT_SECONDS, POLL_SECONDS, CLEAN_POLLS = 120, 2, 2


def _model(key, identity):
    return dict(path=str(panel.PATHS[key].relative_to(ROOT)), sha256=identity[0], metadata_sha256=identity[1])


def _pair(model):
    return [model['sha256'], model['metadata_sha256']]


def _endpoint(key, seed, rows, parent):
    path = panel.PATHS[key]
    weight, side = horizon.identify(path)
    meta = read(Path(str(path) + '.json'))
    cfg, shape = meta['config'], meta['v4_shape']
    env, kits = cfg['native']['env'], cfg['loadouts']
    require(
        meta['architecture'] == gpu.layout.V4_ARCHITECTURE
        and meta['precision'] == 'float32'
        and meta['weights_sha256'] == weight
        and meta['action_sizes'] == gpu.layout.ACTION_SIZES
        and (meta['hidden'], meta['num_layers'], meta['aim_fourier'], meta['aim_ar']) == (512, 1, 4, 1)
        and meta['learner_steps'] == rsp.STEPS
        and meta['step'] == 2 * rsp.STEPS
        and cfg.get('weights', 'raw') == 'raw'
        and cfg['seed'] == env['seed'] == seed
        and cfg['init_weights'] == parent
        and cfg['v4_shape'] == shape
        and gpu.layout.check_writer_bits(shape['ablate']) == 112
        and gpu.layout.action_flags(cfg) == gpu.layout.action_flags(env) == 0
        and cfg['learner_delay_ticks'] == cfg['observation_delay_ticks'] == env['learner_delay'] == 0
        and env['observation_delay'] == 9  # historical ring capacity, not the applied delay
        and (
            env['players'],
            env['slots'],
            env['stocks'],
            env['warmup_ticks'],
            env['action_repeat'],
            env['max_episode_ticks'],
        )
        == (2, 3, 0, 240, 4, 10800)
        and kits['mode'] == 'set'
        and kits['learner_first'] is True
        and kits['lineups'] == rows,
        'endpoint controls: ' + key,
    )
    return _model(key, [weight, side])


def _historical():
    actors = {k: fixture.identify(panel.PATHS[k], 9)[0] for k in ('base', *score.BROAD)}
    require(actors['base'] == rsp.pins()['models']['142b'], 'parent drift')
    parent = {k: actors['base'][k] for k in ('sha256', 'metadata_sha256')}
    for seed, key in zip(score.SEEDS, score.R, strict=True):
        actors[key] = _endpoint(key, seed, rsp.lineups(panel.p.FAMILY, seed), parent)
    require(len({m['sha256'] for m in actors.values()}) == 5, 'duplicate historical actor')
    return actors


def _pilot_hash():
    h = sha256()
    for a, b, seed in panel.pilots():
        kw = dict(horizon.settings('random', seed), pairs=layout.PAIRS, n_slots=layout.SLOTS, max_ticks=256)
        rows, tasks = fixture.schedule(kw)
        h.update(canonical([a, b, kw, rows]))
        h.update(bytes(tasks))
    return h.hexdigest()


def freeze(training_pin):
    """Source, fixtures and existing checkpoints only; no study outcomes or future G files."""
    require(__debug__ and Path.cwd() == ROOT and Path(sys.prefix) == A / 'venv', 'wrong interpreter or cwd')
    require(
        isinstance(training_pin, str) and re.fullmatch('[0-9a-f]{64}', training_pin), 'invalid training pin'
    )
    require(
        gpu is horizon.gpu is panel.f.gpu is teacher.gpu
        and panel.audit is trial
        and panel.rsp is study.rsp is rsp
        and gpu.torch is layout.torch
        and Path(gpu.__file__).resolve() == ROOT / 'eval/gpu_eval.py'
        and Path(gpu_guard.__file__).resolve() == R / 'gpu_guard.py',
        'module identity',
    )
    require(
        independent.PIN == study.mx.D01
        and independent.RESPONSE == panel.training.RESPONSE_PIN
        and independent.SEEDS == score.SEEDS == rsp.SEEDS
        and layout.PAIRS == panel.N == 124
        and layout.SLOTS == 248
        and study.folder(False) / 'panel' == OUT,
        'design drift',
    )
    design = panel.fingerprint()
    require(
        design['schedule_sha256'] == '2a47e624c5b6b3f6d83e8e891473b507db0095447a52ab9d5dc1b458a46e5d9d'
        and design['batch_sha256'] == '91ad53b568f5501b82602891b9c1cab8ca60c6523aeb4fb98637732e1d3e7cc3',
        'schedule drift',
    )
    sources = [HERE / x for x in ('run.py', 'test_run.py', 'README.md')]
    sources += [
        panel.HERE / 'README.md',
        R / 'proposals/D0_CONTROL.md',
        R / 'resource_review/README.md',
        idle.SOURCE,
        *layout.SOURCES,
        panel.p.MIX,
        ROOT / 'native/data/map-set.json',
        ROOT / 'eval/gpu_eval.c',
    ]
    sources += [
        Path(m.__file__).resolve()
        for m in (
            panel,
            score,
            panel.training,
            study,
            study.mx,
            trial,
            panel.p,
            panel.p.score,
            independent,
            horizon,
            rsp,
            teacher,
            fixture,
            gpu_guard,
        )
    ]
    return dict(
        protocol='DC01',
        trainer=training_pin,
        defense_pin=independent.PIN,
        defense=study.D01_SUMMARY,
        teacher=teacher.check_pins(),
        champions=_historical(),
        environment=dict(ENV),
        yield_policy=dict(
            limit_seconds=WAIT_SECONDS,
            poll_seconds=POLL_SECONDS,
            recovery_checks=CLEAN_POLLS,
            fresh_preflight=True,
        ),
        gate=layout.VERSION,
        pilot_sha256=_pilot_hash(),
        panel=design,
        inputs={str(p.relative_to(ROOT)): digest(p) for p in sources},
    )


def _pin(spec, pin):
    require(
        checksum(spec) == pin and canonical(spec) == canonical(freeze(spec['trainer'])), 'panel pin drift'
    )


def identities(spec, verify_train):
    """Recheck closed D01 independently and bind G using the outer training verifier."""
    proof = independent.audit(A)
    require(
        proof['advance'] is True
        and proof['pin'] == spec['defense_pin']
        and proof['summary_sha256'] == spec['defense'],
        'not the approved D01 gate',
    )
    champions = read(trial.OUT / 'receipt.json')['models']
    models = _historical()
    require(
        models == spec['champions']
        and set(champions) == {'base', *score.R}
        and all(
            _pair(m) == _pair(models[k]) and ROOT / m['path'] == panel.PATHS[k] for k, m in champions.items()
        )
        and digest(trial.OUT / 'receipt.json') == proof['receipt_sha256'],
        'D01 champions drift',
    )
    verified = verify_train(spec['trainer'])
    require(
        isinstance(verified, dict)
        and set(verified) == set(score.SEEDS)
        and all(type(k) is int for k in verified),
        'wrong training roster',
    )
    parent = {k: models['base'][k] for k in ('sha256', 'metadata_sha256')}
    for seed, key in zip(score.SEEDS, score.G, strict=True):
        candidate = _endpoint(key, seed, panel.training.lineups(seed), parent)
        require(_pair(candidate) == verified[seed], 'G endpoint drift: ' + key)
        models[key] = candidate
    require(
        set(models) == set(panel.PATHS) and len({m['sha256'] for m in models.values()}) == 7,
        'duplicate or missing participant',
    )
    return models


def ready(*, allow_self=False):
    study.guard()
    for path in (A / 'bridge01', A / 'bridge02', A / 'mirror01/panel', OUT):
        require(not (path / 'PAUSE').exists(), 'paused: ' + str(path))
    rsp.preflight(allow_self=allow_self)


def _boundary(deadline):
    """Between blocks only. A veto holds the lock, not the right to play a game."""
    until = min(deadline, time.monotonic() + WAIT_SECONDS)
    recovering, clean = False, 0
    while True:
        if time.monotonic() >= until:
            raise TimeoutError('GPU boundary deadline')
        try:
            ready(allow_self=True)  # includes PAUSE, disk, device, headroom and occupancy
        except ValueError as error:
            if str(error) != 'low GPU memory' and not idle._BUSY.fullmatch(str(error)):
                raise
            if not recovering:
                print('GPU veto; waiting at boundary', flush=True)
            recovering, clean = True, 0
        else:
            if time.monotonic() >= until:
                raise TimeoutError('GPU boundary deadline')
            if not recovering or clean == CLEAN_POLLS:
                return
            clean += 1
            if clean == CLEAN_POLLS:
                continue  # Two clean polls; now run a fresh full release preflight.
        if time.monotonic() + POLL_SECONDS >= until:
            raise TimeoutError('GPU did not clear within boundary budget')
        time.sleep(POLL_SECONDS)


def _load(key, model):
    path = panel.PATHS[key]
    require(horizon.identify(path) == _pair(model), 'actor drift: ' + key)
    part = layout.load(gpu, path)
    actor = part['actor']
    require(
        part['path'] == str(path.resolve())
        and part['ablate'] == 112
        and part['actflags'] == 0
        and not actor.use_bf16
        and actor.aim_ar == 1
        and actor.layout_gate == layout.VERSION
        and horizon.identify(path) == _pair(model),
        'wrong actor: ' + key,
    )
    return part


def _validate(models, parity):
    pilots = list(panel.pilots())
    require(
        {a for a, _, _ in pilots} == {b for _, b, _ in pilots} == set(parity) == set(models)
        and len(pilots) == len(parity) == 7,
        'incomplete pilots',
    )
    for a, b, seed in pilots:
        layout.validate(parity[a], _pair(models[a]), _pair(models[b]), seed)


def _reconstruct(plan):
    _validate(plan['models'], plan['parity'])
    report = panel.reconstruct(OUT, plan)
    require(
        report['protocol'] == plan['spec']['protocol'] and report['games'] == plan['spec']['panel']['games'],
        'report identity',
    )
    return report


def _play(spec, pin, models, guard):
    actors = {k: _load(k, model) for k, model in models.items()}
    parity = {}
    for a, b, seed in panel.pilots():
        guard()
        parity[a] = layout.preflight(horizon, actors[a], actors[b], seed)
    _validate(models, parity)
    plan = dict(spec=spec, pin=pin, models=models, parity=parity)
    guard()
    trial.save(OUT / 'plan.json', plan)
    records = {}
    for name, _, a, b, kw in panel.batches():
        guard()
        path = OUT / f'{name}.jsonl'
        require(name not in records and not path.exists(), 'duplicate block')
        left, right = panel.PATHS[a], panel.PATHS[b]
        result = gpu.evaluate_matchup(
            str(left), str(right), pa_loaded=actors[a], pb_loaded=actors[b], games_out=path, **kw
        )
        records[name] = trial.check_batch(name, left, right, kw, result, path)
        print(len(records), '/', BATCHES, 'blocks complete', flush=True)
    require(len(records) == BATCHES, 'missing block')
    return plan, records


def launch(spec, pin, verify_train):
    _pin(spec, pin)
    env = spec['environment']
    with (A / 'research-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = time.monotonic() + 3600

        def guard(start=False):
            left = int(deadline - time.monotonic())
            require(left > 0, 'panel timeout')
            signal.alarm(min(left, 600))
            if start:
                ready()
            else:
                _boundary(deadline)
                require(
                    {k: v for k, v in os.environ.items() if k.startswith('BOPL')} == env, 'environment drift'
                )
                layout._precision('cuda')

        try:
            guard(True)
            require(not OUT.exists() and gpu._LIB is None, 'existing output or evaluator')
            models = identities(spec, verify_train)
            require(gpu._LIB is None, 'evaluator initialized before dispatch')
            _pin(spec, pin)
            guard(True)
            OUT.mkdir()
            for k in list(os.environ):
                if k.startswith('BOPL'):
                    del os.environ[k]
            os.environ.update(env)
            gpu.torch.set_float32_matmul_precision('highest')
            require(gpu.torch.cuda.device_count() == 1, 'expected one device')
            guard()
            plan, records = _play(spec, pin, models, guard)
            guard()
            _pin(spec, pin)
            require(identities(spec, verify_train) == models, 'participants changed during play')
            guard()
            trial.save(OUT / 'receipt.json', dict(allocation=checksum(plan), blocks=records))
            report = _reconstruct(plan)
            guard()
            trial.save(OUT / 'summary.json', report)
        finally:
            signal.alarm(0)


def verify(spec, pin, verify_train):
    require((OUT / 'summary.json').is_file(), 'panel not closed')
    _pin(spec, pin)
    plan = dict(
        spec=spec, pin=pin, models=identities(spec, verify_train), parity=read(OUT / 'plan.json')['parity']
    )
    report = _reconstruct(plan)
    require((OUT / 'summary.json').read_bytes() == canonical(report), 'summary drift')
    return report
