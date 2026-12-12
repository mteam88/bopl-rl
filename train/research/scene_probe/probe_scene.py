#!/usr/bin/env python3
"""Prospective, isolated Linux first-scene check. Scripted keyboard, no live or strength claim.

prepare: one private build, two development plans, one external pin. No launch.
legs RUN --plan-sha256 HEX: one attempt, control seats 1/2 then treatment seats 1/2.
evaluate RUN --plan-sha256 HEX: recheck a trusted run (loads its q32 library).
Both visits must still be refused by production for batch/capture frames alone.
"""
import contextlib
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PAIRS = {'control': (0, {1: 143101, 2: 143102}), 'treatment': (3, {1: 143201, 2: 143202})}
PINS = {
    'train/research/visit_probe/probe.py': 'fd0e9a71d7a83a5b6d1c1389012905491733f5ba9c224d7438db5ee6cd24fa13',
    'train/research/first_map/overlay.py': '7c17d11d5d40aac107010e48521ff0a01ca00d68a65af0f90a330508c355a7c3',
    'train/research/first_map/FirstMap.cs': 'a2a4d567e2013143997553d6e2399513fadd93bbdba74797a209e8945f4b62b7',
    'game/Assets/Scripts/Assembly-CSharp/CharacterSelectHandler.cs': '6b56b36fed3c514ff43e31a74fb292d89acf4cc00582ea1c4decdae52e098282',
    'game/Assets/Scripts/Assembly-CSharp/Updater.cs': '8f941eb7f18d42dbca4962205bf9d67696145795cc5cc441be0b579f70835ac6',
    'game/ProjectSettings/EditorBuildSettings.asset': '74aa933312448e9d4d2266796d6c38da02dd661d8b558b6f035b25b5debdc9b8',
    'native/data/map-set.json': '2c9c687b256378a3bf0d794dfea1958ce3cd071a6bc84d727834795f169f3b93',
    'game/Assets/Scenes/FFA/Level1.unity': 'db5a5f5abe85a8a71297861be224ed735e2c3f16395ad1f5e49547e2e44bbde4',
    'game/Assets/Scenes/FFA/Level4.unity': '2193733703afd093be783c115aa033ee8565992b03521cd95d550b445e628fa5',
    'train/research/scene_probe/probe_scene.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}


def private(name, path):
    path = ROOT / path
    if hashlib.sha256(path.read_bytes()).hexdigest() != PINS[str(path.relative_to(ROOT))]:
        raise ValueError(f'unreviewed module: {path}')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


visit = private('scene_visit', 'train/research/visit_probe/probe.py')
overlay = private('scene_overlay', 'train/research/first_map/overlay.py')
smoke, require, Refused = visit.smoke, visit.require, visit.Refused
visit.REVIEWED = {**visit.REVIEWED, **PINS}
visit.PAUSES = (*visit.PAUSES, HERE, overlay.HERE)
visit.PREFIX = 'scene-probe-'
visit.__doc__ = __doc__


def compiled(tmp):
    """Check the replacement files, not merely the uncompiled inputs visit.build checks."""
    seat, select = (tmp / ('FirstMap_' + name + '.cs') for name in ('SeatProbe', 'CharacterSelectHandler'))
    for dst, old, new in ((seat, overlay.TICK, overlay.OBSERVE), (select, overlay.SELECT, overlay.LOAD)):
        src = (tmp / dst.name.removeprefix('FirstMap_')).read_text()
        require(src.count(old) == 1 and dst.read_text() == src.replace(old, new), f'wrong overlay: {dst.name}')
    text = seat.read_text()
    require(all(text.count(token) == 1 for token in (overlay.OBSERVE, '++resultFrames >= 3', 'PROBE_ABORT')),
            'missing first-tick, frame-close or abort instrumentation')
    callbacks = {tmp / 'Updater.cs': ['RlAgent.AfterTick(); SeatProbe.Tick();'],
                 tmp / 'PerfHud.cs': ['SeatProbe.Start();', 'SeatProbe.Frame();'],
                 tmp / 'train/bopl_agent.c': [smoke.LATCH_C]}
    for path, tokens in callbacks.items():
        require(all(path.read_text().count(token) == 1 for token in tokens), f'missing callback: {path.name}')
    return {p.name: smoke.sha256(p) for p in (seat, select, *callbacks)}


def build(tmp):
    seat, calls = smoke.seat_probe(), []
    original = seat.build

    def compose(target, sources):
        require(target == tmp and not calls, 'unexpected overlay invocation')
        extras = overlay.adapt_sources(target, sources)
        expected = [tmp / 'FirstMap_SeatProbe.cs', overlay.HERE / 'FirstMap.cs']
        names = [p.name for p in (*sources, *extras)]
        require(extras == expected and sources.count(tmp / 'FirstMap_CharacterSelectHandler.cs') == 1
                and not set(names) & {'CharacterSelectHandler.cs', 'SeatProbe.cs', 'TestHarness.cs'}
                and all(names.count(p) == 1 for p in ('FirstMap_SeatProbe.cs', 'FirstMap_CharacterSelectHandler.cs', 'FirstMap.cs')),
                'unexpected compiler inputs')
        calls.append(True)
        return extras

    def framed(target, *, frames):
        require(target == tmp and frames is True, 'expected frame build')
        return original(tmp, frames=True, adapt_sources=compose)

    with patch.object(seat, 'build', framed):
        visit.build(tmp)  # includes smoke's private latch patch, no Steam API and q32 checks
    require(calls == [True], 'overlay not compiled')
    compiled(tmp)


def at_level(module, function, old, new):
    """Only specialize literal expected levels in SHA-pinned verifier source, never evidence."""
    path = Path(module.__file__)
    require(smoke.sha256(path) == visit.REVIEWED[str(path.relative_to(ROOT))], 'unreviewed verifier')
    source = inspect.getsource(getattr(module, function))
    require(source.count(old) == 1 and source in path.read_text(), 'level guard drift')
    scope = {}
    exec(compile(source.replace(old, new), f'<scene:{function}>', 'exec'), vars(module), scope)
    return scope[function]


@contextlib.contextmanager
def condition(name):
    level, seeds = PAIRS[name]
    original = visit.verify_leg

    def witnessed(tmp, plan, leg):
        log = (visit.leg_dir(tmp, leg) / 'Player.log').read_text()
        overlay.verify_leg(log, treatment=name == 'treatment')
        require(re.findall(r'^BOPL_AGENT: round \d+ level .*$', log, re.M) ==
                [f"BOPL_AGENT: round 0 level {level} seed {leg['seed']}"], 'round start level or seed')
        require(re.findall(r'^BOPL_AGENT_SHADOW: round \d+ level .*?:', log, re.M) ==
                [f'BOPL_AGENT_SHADOW: round 0 level {level} ended:'], 'shadow level or status')
        result = original(tmp, plan, leg)
        return dict(result, level=level, scene=overlay.selection(level)['scene'], authored_spawns_verified=True,
                    first_tick=next(line for line in log.splitlines() if line.startswith('FIRST_MAP ')))

    # Private module instances, one single-threaded visit at a time. Only the expected map varies.
    with contextlib.ExitStack() as stack:
        for module, function, old, new in (
                (visit, 'build_plan', 'map=0,', f'map={level},'),
                (smoke, 'verify', '== (0, 0, 0, WORLD_SEED)', f'== ({level}, 0, 0, WORLD_SEED)'),
                (visit, 'headless_signature', 'log_level=0,', f'log_level={level},')):
            stack.enter_context(patch.object(module, function, at_level(module, function, old, new)))
        stack.enter_context(patch.multiple(visit, SEEDS=seeds, verify_leg=witnessed))
        yield


def launch_spec(tmp, plan, leg):
    """Independent allowlist for visit.launch's explicit environment (no parent env passthrough)."""
    session, d = visit.session_of(plan, leg), visit.leg_dir(tmp, leg)
    env = dict(PATH=os.environ['PATH'], HOME=str(d), XDG_CONFIG_HOME=str(d), XDG_RUNTIME_DIR=str(d), TMPDIR=str(d),
               CUDA_VISIBLE_DEVICES='', LIBGL_ALWAYS_SOFTWARE='1', LD_LIBRARY_PATH=str(smoke.files(tmp)['library'].parent),
               PROBE_DEVICE='keyboard', PROBE_TRACE=str(d / 'trace'), PROBE_LATCH=str(d / 'latch'),
               BOPL_AGENT=str(d / 'policy.bin'), BOPL_AGENT_SEED=str(leg['seed']), BOPL_AGENT_SEAT=str(leg['bot_seat']),
               BOPL_AGENT_KIT=smoke.KIT, BOPL_AGENT_SHADOW='1', BOPL_AGENT_FRAMES='1', BOPL_DEMOLOG='1',
               BOPL_AGENT_RESULTS=str(visit.results_path(tmp, session)), **dict.fromkeys(visit.THREADS, '1'))
    env['BOPL_LEVEL_SET'] = '3'
    if tmp.name == 'treatment':
        env['PROBE_FIRST_MAP'] = '1'
    command = ['timeout', '--foreground', '-k', '3', 'BUDGET', 'unshare', '--user', f'--map-user={os.getuid()}',
               f'--map-group={os.getgid()}', '--net', './BoplBattle.x86_64', '-batchmode', '-nographics', '-noaudio',
               '-job-worker-count', '1', '-logFile', str(d / 'Player.log')]
    return dict(session=session, env=env, cwd=str(tmp / 'Linux'), command=command)


def joint(tmp):
    """Rebuild both contracts from staged files and code; no path, seed or map comes from operator input."""
    require(not visit.source_drift(), 'reviewed source drift')
    pairs, sessions, seeds = {}, set(), set()
    for name in PAIRS:
        d = tmp / name
        require(not d.is_symlink() and d.is_dir() and all((d / p).is_symlink() and (d / p).readlink() == tmp / p
                                                        and not (tmp / p).is_symlink() for p in ('Linux', 'model')),
                'pair directory or private build link drift')
        pin = smoke.sha256(d / 'plan.json')
        with condition(name):
            plan = visit.load_pinned(d, pin)
        launches = [launch_spec(d, plan, leg) for leg in plan['legs']]
        pairs[name] = dict(pin=pin, files=plan['files'], level=PAIRS[name][0], launches=launches)
        sessions.update(x['session'] for x in launches)
        seeds.update(x['env']['BOPL_AGENT_SEED'] for x in launches)
    require(len(sessions) == len(seeds) == 4, 'duplicate sessions or seeds')
    return dict(schema='offline-first-scene-v1', order=list(PAIRS), pairs=pairs, reviewed=visit.REVIEWED,
                staged=compiled(tmp), provenance=smoke.sha256(tmp / 'model/provenance.json'),
                world_seed=smoke.WORLD_SEED, pair_wall=visit.LEGS_WALL, leg_wall=smoke.LEG_WALL,
                expected=dict(exit=1, reconciled=False, failed_checks_per_leg=visit.FRAMES_ONLY))


def freeze(tmp):
    for name in PAIRS:
        d = tmp / name
        d.mkdir(mode=0o700)
        for p in ('Linux', 'model'):
            (d / p).symlink_to(tmp / p, target_is_directory=True)
        with condition(name):
            visit.freeze_plan(d, visit.new_visit())
    data = visit.plan_bytes(joint(tmp))
    with (tmp / 'plan.json').open('xb') as out:
        out.write(data)
    (tmp / 'plan.json').chmod(0o444)
    return visit.digest(data)


def pinned(tmp, pin):
    data = (tmp / 'plan.json').read_bytes()
    if visit.digest(data) != pin:
        raise Refused('wrong joint plan pin')
    plan = joint(tmp)
    if visit.plan_bytes(plan) != data:
        raise Refused('joint plan, files, environment or source changed')
    return plan


def dispatch(d, contract, run, guard, started):
    launches = iter(contract['launches'])

    def checked(command, *, env, cwd, **output):
        expected = next(launches, None)
        require(expected and not {'PROBE_FIRST_MAP', 'BOPL_FORCE_LEVEL', 'BOPL_LEVEL_SET'} & env.keys(),
                'unexpected dispatch or map override')
        env = dict(env, BOPL_LEVEL_SET='3')
        if d.name == 'treatment':
            env['PROBE_FIRST_MAP'] = '1'
        argv = expected['command'].copy()
        argv[4] = command[4]
        require(command == argv and 60 <= int(command[4]) <= smoke.LEG_WALL and str(cwd) == expected['cwd']
                and env == expected['env'], 'launch command, environment or order drift')
        manifest = json.loads((d / 'archive' / f"{expected['session']}-launch.json").read_bytes())
        require({k: f['sha256'] for k, f in manifest['files'].items()} == contract['files']
                and manifest['frames'] is True, 'prelaunch file or frame drift')
        return run(command, env=env, cwd=cwd, **output)

    visit.run_legs(d, contract['pin'], run=checked, guard=guard, started=started)
    require(next(launches, None) is None, 'missing dispatch')


pair_evaluate = visit.evaluate


def receipt(tmp, pin):
    return visit.plan_bytes(dict(pin=pin, started=smoke.sha256(tmp / 'legs.started'),
                                 closed={name: smoke.sha256(tmp / name / 'legs.closed') for name in PAIRS}))


def process(tmp, pin, *, launch=False, run=subprocess.run, guard=lambda: smoke.guard(3), bound=visit.bounded):
    tmp = visit.run_dir(tmp)
    plan = pinned(tmp, pin)
    marker = (pin + '\n').encode()
    if launch:
        if (tmp / 'legs.closed').exists() or (tmp / 'legs.started').exists() or any(
                set(p.name for p in (tmp / name).iterdir()) != {'Linux', 'model', 'plan.json'} for name in PAIRS):
            raise Refused('already attempted or unexpected pair contents; nothing retried')
        visit.check_provenance(tmp)
        with (tmp / 'legs.started').open('xb') as out:
            out.write(marker)
    else:
        require((tmp / 'legs.started').read_bytes() == marker and (tmp / 'legs.closed').read_bytes() == receipt(tmp, pin),
                'joint exit receipt')
    reports = {}
    for name in PAIRS:
        d, contract = tmp / name, plan['pairs'][name]
        if launch:
            started = time.monotonic()
            bound(visit.LEGS_WALL)  # control must finish, including its full evaluation, before treatment
            pinned(tmp, pin)
        with condition(name):
            if launch:
                dispatch(d, contract, run, guard, started)
            # The seat helper sets BOPL_RL_* when imported. Don't leak those into later archiver calls.
            with patch.dict(os.environ, BOPL_RL_BACKEND='rust', BOPL_RL_FORM_BODY='1'):
                reports[name] = pair_evaluate(d, contract['pin'])
    pinned(tmp, pin)
    if launch:
        with (tmp / 'legs.closed').open('xb') as out:
            out.write(receipt(tmp, pin))
    return dict(synthetic=True, plan_sha256=pin, run=str(tmp), pairs=reports,
                claim='offline first-scene and record checks only; neither visit qualifies as live play')


def prepare():
    checked = visit.preflight('prepare')
    visit.bounded(visit.PREPARE_WALL)
    tmp = Path(tempfile.mkdtemp(prefix=visit.PREFIX, dir='/tmp'))
    visit.isolate(tmp)
    print(tmp, file=sys.stderr, flush=True)
    provenance = smoke.stage_model(tmp)
    build(tmp)
    f = smoke.files(tmp)
    fixed = smoke.fixed_launch_static(tmp, f['game'], f['library'], f['shadow'])
    pin = freeze(tmp)
    return dict(synthetic=True, phase='prepare; nothing launched', run=str(tmp), plan_sha256=pin,
                host=checked['host'], provenance=provenance, fixed_launch=fixed,
                next='Record the joint plan digest outside this run before either visit.')


def legs(path, pin):
    tmp = visit.run_dir(path)
    visit.preflight('legs')
    visit.isolate(tmp)
    return process(tmp, pin, launch=True)


def main(argv=None):
    # Reuse argument parsing, preflight for evaluate, exit codes and refusal handling.
    with patch.multiple(visit, prepare=prepare, legs=legs, evaluate=process):
        return visit.main(argv)


if __name__ == '__main__':
    sys.exit(main())
