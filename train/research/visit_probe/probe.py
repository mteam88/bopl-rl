#!/usr/bin/env python3
"""Prospective two-leg headless proof: what does visit_audit/reconcile.py say about a genuine Unity archive?

Synthetic controls only. One scripted keyboard against the legacy 142B EMA at D0 (../legacy_runtime/smoke.py's
derived sidecar, private build, isolation and verifier), bot seat 1 then 2, each leg with its own bot seed and
its own session, archived by production with frame logging into one archive, and reconciled against a plan
that is frozen and pinned before either leg. Three commands, one attempt each, nothing retried:

  probe.py prepare                           private build, freeze RUN/plan.json, print its SHA-256. No launch.
  probe.py legs RUN --plan-sha256 HEX        the two launches under the pinned plan, then evaluate
  probe.py evaluate RUN --plan-sha256 HEX    recheck a trusted run directory (loads its q32 library)

The expected verdict is frozen below and in README.md: reconcile.py exits 1, and each leg fails the frames
check and nothing else, because production refuses batch-mode capture-clock frames. Exit 0 means exactly that
happened; 1 anything else; 2 a preflight refusal. Records only: no strength, physical, latency or
independent-player claim.
"""
import argparse
import contextlib
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True


def load(name, path):
    """By path and under a private name: several smoke.py and reconcile.py exist in this tree."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


smoke = load('visit_probe_smoke', HERE.parent / 'legacy_runtime/smoke.py')
rec = load('visit_probe_reconcile', HERE.parent / 'visit_audit/reconcile.py')
from play_vs_agent_frames import verify_trace  # Tools/, put on sys.path by the two modules above

RECONCILE = HERE.parent / 'visit_audit/reconcile.py'
# SHA-256 of the sources the expected verdict was derived from (checkout 26f1a7a5, 2026-12-12).
# Drift means the derivation in README.md must be redone, not only this table.
REVIEWED = {
    'train/research/visit_audit/reconcile.py': '77d39fea1aaee91fd118d16e4a5109f7cdb6588e43da2c1c369b85a877514da0',
    'train/research/legacy_runtime/smoke.py': 'd2eb03f05593a1939af0c696b027dc8569aaab9c6471824ac4a499de87269295',
    'train/research/seat_runtime/probe.py': 'ee8fb4e6c9acf2278998ee0c7d1afb43a35bdd032f6002312e3c58a411213d78',
    'train/research/seat_runtime/SeatProbe.cs': 'b58666b202d9febc001b407f17c07c68cdf16cd2d48774518ea9a2e875054846',
    'Tools/play_vs_agent_results.py': 'a908365e149241e0c974dc27e492f8cfe2050a8a9dcdcc0fbde89e1906233b18',
    'Tools/play_vs_agent_frames.py': '98045780c99377a60fafeb515b90b57b6ee84231fef98e3c11734d3f5466bda1',
    'bridge/RlAgent.cs': '5dddc3258fb32037c66212a5b0064e006b90c1963eab54447487b22b3645a440',
    'bridge/RlFrameStream.cs': '6d4ae0ddd04345876a706e4551de44015389ebad38f090bc4302868627a18357',
    'bridge/RlFrameLedger.cs': '91905cf01b35d44a700ffb0642e460b6986b460806d1f49c17afbc7462ab4f17',
}
SEEDS = {1: 142101, 2: 142202}  # BOPL_AGENT_SEED per bot seat: the plan's only machine join key
HUMAN_KIT = '4,14,2'            # what ../seat_runtime/SeatProbe.cs gives its scripted player
PREFIX = 'visit-probe-'
VISIT = re.compile(r'synthetic-controls-(\d{8}T\d{6})Z-[0-9a-f]{8}')
THREADS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')
TOOLS = dict(prepare=('cp', 'dotnet', 'make', 'cc', 'timeout', 'unshare'), legs=('timeout', 'unshare'), evaluate=())
PAUSES = tuple(dict.fromkeys((*smoke.PAUSES, HERE, HERE.parent / 'visit_audit')))
PREPARE_WALL, LEGS_WALL, RESERVE = 300, 560, 40
# verify_trace's last clause: it is reached only after every mechanical clause held (test_probe.py shows it).
LIVE_CLAUSE = 'batch, capture or focus'
FRAMES_ONLY = ['round 0: frames']
CLAIM = ('record plumbing only: reconcile.py read one genuine headless Unity archive of two scripted-keyboard '
         'legs and refused it for the frames check alone')
UNSUPPORTED = ('reconciled=true needs focused, non-batch, non-capture frames, so a rendered live launch. This probe '
               'is batch mode on a 60 Hz capture clock; that path was not attempted and no verifier was relaxed')
NOT_CLAIMED = (
    'strength, outcomes or any comparison of players: winner flags are compared for replay integrity only, not scored or reported',
    'a human, physical device, control binding or independent player: the only opponent is a scripted keyboard',
    'latency, display presentation or real-time cadence: frame intervals are a capture clock and are not reported',
    'the frames-verified branch of reconcile.py on genuine data: it has still only seen synthetic live-flagged frames',
    'restarts, aborts, several rounds, other maps or kits, Mac, or an installed build',
    'that the plan predates the legs beyond its SHA-256 being pinned where this tool cannot write',
)


class Refused(ValueError):
    """Preflight refusal: nothing was built, launched or overwritten."""


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return hashlib.sha256(data).hexdigest()


# ---- fail-closed preflight ----

def process_state(environ=None):
    environ = os.environ if environ is None else environ
    return dict(affinity=sorted(os.sched_getaffinity(0)), nice=os.nice(0), cuda=environ.get('CUDA_VISIBLE_DEVICES'),
                threads={key: environ.get(key) for key in THREADS}, no_bytecode=bool(sys.flags.dont_write_bytecode),
                asserts=__debug__, inherited=sorted(k for k in environ if k.startswith(('BOPL_', 'PROBE_'))))


def process_blockers(state):
    """What the command line must already have pinned. Nothing is adjusted from inside."""
    found = []
    if state['affinity'] != [smoke.CPU] or state['nice'] != 19:
        found.append(f'requires taskset -c {smoke.CPU} nice -n 19')
    if state['cuda'] != '':
        found.append('requires CUDA_VISIBLE_DEVICES empty')
    found += [f'requires {key}=1' for key, value in state['threads'].items() if value != '1']
    if not state['no_bytecode']:
        found.append('requires python -B')
    if not state['asserts']:
        found.append('requires assertions (no -O)')
    found += ['inherited ' + key for key in state['inherited']]
    return found


def source_drift():
    return [name for name, pin in REVIEWED.items() if not (ROOT / name).is_file() or smoke.sha256(ROOT / name) != pin]


def namespace_blockers():
    probe = ['unshare', '--user', f'--map-user={os.getuid()}', f'--map-group={os.getgid()}', '--net', 'true']
    try:
        ok = subprocess.run(probe, capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        ok = False
    return [] if ok else ['cannot create a private user and network namespace (unshare)']


def launch_blockers():
    found = ['paused: ' + str(p) for p in PAUSES if (p / 'PAUSE').exists()]
    if shutil.disk_usage(ROOT / 'native/artifacts/rl').free <= 32 * 2**30:
        found.append('artifact disk free <= 32 GiB')
    return found


def preflight(phase, idle=10):
    """Every reason at once. evaluate only reads, so it skips the idle, disk, RAM and namespace checks."""
    state = process_state()
    found = process_blockers(state)
    found += ['reviewed source drifted: ' + name for name in source_drift()]
    found += ['missing tool: ' + tool for tool in TOOLS[phase] if not shutil.which(tool)]
    found += ['paused: ' + str(p) for p in PAUSES if (p / 'PAUSE').exists()]
    host = None
    if phase != 'evaluate':
        host = smoke.host_state(idle)
        found += smoke.blockers(host) + launch_blockers()
        if not found:
            found += namespace_blockers()
    found = list(dict.fromkeys(found))
    if found:
        raise Refused(f'{phase} refused: ' + '; '.join(found))
    return dict(process=state, host=host)


def run_dir(path):
    path = Path(path)
    ok = not path.is_symlink() and path.is_dir()
    tmp = path.resolve()
    if ok:
        info = tmp.stat()
        ok = (tmp.parent == Path('/tmp').resolve() and tmp.name.startswith(PREFIX) and info.st_uid == os.getuid()
              and stat.S_IMODE(info.st_mode) == 0o700)
    if not ok:
        raise Refused(f'not a private /tmp/{PREFIX}* run directory: {path}')
    return tmp


# ---- the plan: frozen by prepare, pinned by the operator, required by legs ----

def session_of(plan, leg):
    return f"{plan['visit']}-{leg['leg']}"


def session_safe(name):
    """reconcile.py splits archived replay names at the first -r<digits>-; a session may not contain one."""
    return bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9-]*', name)) and not re.search(r'-r\d+-', name)


def leg_dir(tmp, leg):
    return tmp / f"{leg['bot_seat']}-keyboard"  # the name smoke.verify reads


def results_path(tmp, session):
    """Production's layout: the raw session file lives in the archive directory until it is merged."""
    return tmp / 'archive' / f'.session-{session}.jsonl'


def plan_paths(tmp):
    f = smoke.files(tmp)
    return dict(model=tmp / 'model/policy.bin', sidecar=tmp / 'model/policy.bin.json', game=f['game'],
                assembly=f['assembly'], library=f['library'], shadow_library=f['shadow'])


def build_plan(tmp, visit):
    return dict(schema=rec.SCHEMA, purpose='development', visit=visit, stocks=0,
                files={key: smoke.sha256(path) for key, path in plan_paths(tmp).items()},
                legs=[dict(leg=f'A{seat}', pair='A', bot_seat=seat, seed=SEEDS[seat], map=0, bot_kit=smoke.KIT,
                           human_kit=HUMAN_KIT, human_keyboard=True, rounds=1) for seat in (1, 2)])


def plan_bytes(plan):
    return (json.dumps(plan, indent=2, sort_keys=True) + '\n').encode()


def new_visit():
    return time.strftime('synthetic-controls-%Y%m%dT%H%M%SZ-', time.gmtime()) + os.urandom(4).hex()


def freeze_plan(tmp, visit):
    """Write RUN/plan.json once, read-only, and return its SHA-256: the value to pin outside this run."""
    plan = build_plan(tmp, visit)
    data = plan_bytes(plan)
    require(VISIT.fullmatch(visit) and rec.load_plan(data) == plan, 'reconcile.py does not accept the plan')
    require(all(session_safe(session_of(plan, leg)) for leg in plan['legs']), 'unsafe session name')
    with (tmp / 'plan.json').open('xb') as out:
        out.write(data)
    os.chmod(tmp / 'plan.json', 0o444)
    return digest(data)


def load_pinned(tmp, pin):
    """The frozen plan, only if it is the pinned one and still describes this run's files, seeds and legs."""
    if not (isinstance(pin, str) and re.fullmatch('[0-9a-f]{64}', pin)):
        raise Refused('--plan-sha256 must be the 64 lowercase hex digits printed by prepare')
    data = (tmp / 'plan.json').read_bytes()
    if digest(data) != pin:
        raise Refused('plan.json is not the pinned plan')
    plan = rec.load_plan(data)
    if not (VISIT.fullmatch(plan['visit']) and data == plan_bytes(plan) and plan == build_plan(tmp, plan['visit'])
            and all(session_safe(session_of(plan, leg)) for leg in plan['legs'])):
        raise Refused('the pinned plan does not describe this run: files, seeds, legs or bytes differ')
    return plan


# ---- private build: the legacy smoke's, with the frame probe's deferred quit ----

def build(tmp):
    """smoke.build unmodified, except that the seat probe is asked for its frames variant.

    Without it SeatProbe quits in the frame that wrote the result, before the Update that closes the
    terminal interval, and the stream ends in an abort row (../frame_ledger/README.md).
    """
    seat = smoke.seat_probe()
    original, calls = seat.build, []

    def framed(target, *args, **kwargs):
        require(not args and not kwargs, 'smoke.build no longer calls the seat probe as build(tmp)')
        calls.append(target)
        return original(target, frames=True)

    seat.build = framed
    try:
        smoke.build(tmp)
    finally:
        seat.build = original
    patched = tmp / 'SeatProbe.cs'
    require(calls == [tmp] and patched.is_file() and '++resultFrames >= 3' in patched.read_text(),
            'frame-close quit delay not compiled in')


def check_provenance(tmp):
    """As smoke's --verify: the staged sidecar is the two-byte derivation of the untouched original."""
    side = Path(str(smoke.LEGACY) + '.json')
    provenance = json.loads((tmp / 'model/provenance.json').read_text())
    require(provenance['derived_sidecar_sha256'] == smoke.sha256(tmp / 'model/policy.bin.json')
            == digest(smoke.derive_sidecar(side.read_bytes())), 'staged sidecar')
    require(smoke.sha256(smoke.LEGACY) == smoke.WEIGHTS_SHA and smoke.sha256(side) == smoke.SIDECAR_SHA, 'originals changed')
    return provenance


# ---- the legs ----

def archive(tmp, d, leg, session, mode):
    """Production's archiver itself, with --frames: --freeze-launch before the launch, --verify-launch after."""
    f = smoke.files(tmp)
    with (d / f'archiver{mode}.log').open('w') as log:  # its stdout prints outcomes: kept out of ours
        subprocess.run([sys.executable, '-B', smoke.ARCHIVER, results_path(tmp, session), '--out', tmp / 'archive',
                        '--game', f['game'], '--library', f['library'], '--shadow-library', f['shadow'],
                        '--agent', d / 'policy.bin', '--seat', str(leg['bot_seat']), '--kit', leg['bot_kit'], '--frames',
                        '--player-log', d / 'Player.log', mode], check=True, stdout=log, stderr=subprocess.STDOUT, cwd=d)


def launch(tmp, plan, leg, budget, run=subprocess.run):
    """smoke.launch plus three things: the leg's own seed, its own session in the shared archive, frame logging."""
    seat, session, d = leg['bot_seat'], session_of(plan, leg), leg_dir(tmp, leg)
    d.mkdir(mode=0o700)
    for suffix in ('', '.json'):
        shutil.copyfile(tmp / 'model' / f'policy.bin{suffix}', d / f'policy.bin{suffix}')
    archive(tmp, d, leg, session, '--freeze-launch')
    results = results_path(tmp, session)
    plugins = smoke.files(tmp)['library'].parent
    env = dict(PATH=os.environ['PATH'], HOME=str(d), XDG_CONFIG_HOME=str(d), XDG_RUNTIME_DIR=str(d), TMPDIR=str(d),
               CUDA_VISIBLE_DEVICES='', LIBGL_ALWAYS_SOFTWARE='1', LD_LIBRARY_PATH=str(plugins), PROBE_DEVICE='keyboard',
               BOPL_AGENT=str(d / 'policy.bin'), BOPL_AGENT_SEED=str(leg['seed']), BOPL_AGENT_SEAT=str(seat),
               BOPL_AGENT_KIT=leg['bot_kit'], BOPL_AGENT_SHADOW='1', BOPL_AGENT_FRAMES='1',
               BOPL_AGENT_RESULTS=str(results), BOPL_DEMOLOG='1', PROBE_TRACE=str(d / 'trace'), PROBE_LATCH=str(d / 'latch'),
               **dict.fromkeys(THREADS, '1'))
    # As smoke.launch: own network namespace, loopback down; private HOME and runtime dir, so no Steam pipe.
    command = ['timeout', '--foreground', '-k', '3', str(budget), 'unshare', '--user', f'--map-user={os.getuid()}',
               f'--map-group={os.getgid()}', '--net', './BoplBattle.x86_64', '-batchmode', '-nographics', '-noaudio',
               '-job-worker-count', '1', '-logFile', str(d / 'Player.log')]
    with (d / 'stdout').open('w') as out:
        code = run(command, env=env, cwd=tmp / 'Linux', stdout=out, stderr=subprocess.STDOUT).returncode
    if results.exists():
        shutil.copyfile(results, d / 'results.raw.jsonl')  # the archiver consumes its input
    archive(tmp, d, leg, session, '--verify-launch')       # even after an abort: the attempt stays on record
    require(code == 0, f"leg {leg['leg']}: player exit {code} within {budget} s; nothing retried")


def exit_receipt(tmp, plan, pin):
    return plan_bytes(dict(plan_sha256=pin, start_sha256=smoke.sha256(tmp / 'legs.started'),
                           sessions=[dict(session=session_of(plan, leg), player_exit=0, archived=True)
                                     for leg in plan['legs']]))


def run_legs(tmp, pin, run=subprocess.run, guard=lambda: smoke.guard(3), started=None):
    """Both launches, once. Any earlier attempt in this run directory refuses the whole phase."""
    started = time.monotonic() if started is None else started
    plan = load_pinned(tmp, pin)
    used = [p.name for p in (tmp / 'legs.started', tmp / 'legs.closed', tmp / 'archive', *(leg_dir(tmp, leg) for leg in plan['legs'])) if p.exists()]
    if used:
        raise Refused('legs were already attempted in this run; nothing is retried: ' + ', '.join(used))
    f = smoke.files(tmp)
    require(smoke.sha256(f['shadow']) == smoke.Q32_SHA, 'unexpected q32 shadow build')
    fixed = smoke.fixed_launch_static(tmp, f['game'], f['library'], f['shadow'])
    with (tmp / 'legs.started').open('x') as out:
        json.dump(dict(plan_sha256=pin, utc=time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())), out)
    for i, leg in enumerate(plan['legs']):
        guard()
        blockers = launch_blockers()
        require(not blockers, '; '.join(blockers))
        left = LEGS_WALL - RESERVE - (time.monotonic() - started)
        budget = int(min(smoke.LEG_WALL, left / (len(plan['legs']) - i) - 20))
        require(budget >= 60, 'wall cap exhausted before the leg; nothing retried')
        launch(tmp, plan, leg, budget, run)
    # Only reachable after two zero exits AND both production archive verifications.
    with (tmp / 'legs.closed').open('xb') as out:
        out.write(exit_receipt(tmp, plan, pin))
    return fixed


# ---- evaluation ----

@contextlib.contextmanager
def adapted(seed):
    """The two constants smoke.py fixes for its own launches: one sampler seed for both legs, and frames off.

    Its record and log checks read SEED when called. Its production check requires a manifest without frames;
    here the manifest must have them, and every other assertion of that check runs unmodified.
    """
    original, old = smoke.check_production, smoke.SEED

    def framed(row, record, manifest, *rest):
        require(manifest['frames'] is True, 'launch manifest did not request frames')
        return original(row, record, dict(manifest, frames=False), *rest)

    smoke.check_production, smoke.SEED = framed, seed
    try:
        yield
    finally:
        smoke.check_production, smoke.SEED = original, old


def stage_view(tmp, session, d):
    """smoke.verify reads a one-row private archive at fixed names. Hand it byte copies from the shared one."""
    out, view = tmp / 'archive', d / 'archive'
    lines = [line for line in (out / 'games.jsonl').read_bytes().splitlines()
             if line.strip() and json.loads(line).get('session') == session]
    require(len(lines) == 1, f'{len(lines)} journal rows for session {session}')
    view.mkdir(exist_ok=True)
    (view / 'games.jsonl').write_bytes(lines[0] + b'\n')
    shutil.copyfile(out / f'{session}-launch.json', view / 'results-launch.json')
    return json.loads(lines[0])


def frames_evidence(tmp, session, row, record):
    """Production's own verdict on the frame stream, recomputed: refused, and for the live clause alone."""
    out = tmp / 'archive'
    data = (out / f'{session}-frames.jsonl').read_bytes()
    require(data == (out / f'.session-{session}.jsonl.frames.jsonl').read_bytes(), 'archived frame stream differs from the raw one')
    events = [json.loads(line) for line in data.splitlines()]
    require(data.endswith(b'\n') and [e.get('kind') for e in events] == ['start', 'frames']
            and all(e['session'] == session for e in events), 'frame stream is not one start and one frames row of this session')
    require(all(e['batch'] is True and e['capture'] is True for e in events),
            'frames are not marked batch and capture: this was not the headless probe')
    try:
        verify_trace(record, events)
    except ValueError as error:
        refusal = str(error)
    else:
        raise ValueError('production verify_trace accepted batch-mode frames')
    require(refusal == LIVE_CLAUSE, f'frames are mechanically invalid: {refusal}')
    require(row['active_frames'] == dict(path=str(out / f'{session}-frames.jsonl'), sha256=digest(data), verified=False,
                                         error=LIVE_CLAUSE), f"archived frame status {row['active_frames']}")
    ledger = events[1]['ledger']
    # Interval counts only. Durations are a capture clock, not time, and are deliberately left out.
    return dict(production_verified=False, refused_only_by=LIVE_CLAUSE, batch=True, capture=True,
                focused=[e['focused'] for e in events], sha256=digest(data),
                **{key: ledger[key] for key in ('Frames', 'ZeroTickFrames', 'MultiTickFrames', 'MultiDecisionFrames')})


def check_journal(row, raw):
    """Check the fixed-policy projection even when batch mode precludes a live frame verdict."""
    copied = ('seed agent seat_request duel_seat duel_match base_seed ability_spawns observed_sudden_death '
              'game_ended hitstop_clock timing shadow shadow_compared shadow_report search kit_choice '
              'agent_index agent_player bots agents winner_team allied players warmup_ticks level_ticks '
              'decisions stocks game_mode source_hash catalog_hash failed round time').split()
    expected = {key: raw[key] for key in copied}
    human, = (i for i, player in enumerate(raw['players']) if not player['agent'])
    agent, = (player for player in raw['players'] if player['agent'])
    player = raw['players'][human]
    expected.update(a='human', b=raw['agent_id'], side=human, ticks=raw['episode_ticks'], map=raw['level'],
                    agent_kit=raw['kit'], replay_source=raw['replay'], human_keyboard=[player['keyboard']],
                    human_abilities=[player['abilities']], agent_abilities=agent['abilities'], roster=None,
                    outcome='draw' if raw['draw'] or raw['winner'] is None else ('a' if raw['human_won'] else 'b'))
    for key in ('bot', 'bot_kind', 'bot_rating'):
        expected[key] = raw.get(key)
    for key, value in expected.items():
        require(key in row and rec.same(row[key], value), f'journal mismatch: {key}')


def verify_leg(tmp, plan, leg):
    """One leg to the legacy smoke's standard, by its own verify, then the shared archive and the frame stream."""
    seat, session, d, out = leg['bot_seat'], session_of(plan, leg), leg_dir(tmp, leg), tmp / 'archive'
    row = stage_view(tmp, session, d)
    with adapted(leg['seed']):
        checked = smoke.verify(tmp, seat)  # record, production verdict, log, every packet, latch, q32 replay
    g, = [json.loads(line) for line in (d / 'results.raw.jsonl').read_text().splitlines() if line.strip()]
    check_journal(row, g)
    hashes = {key: smoke.sha256(path) for key, path in dict(plan_paths(tmp), model=d / 'policy.bin',
                                                           sidecar=d / 'policy.bin.json').items()}
    require(hashes == plan['files'], 'staged inputs differ from the plan')
    require((g['round'], g['level'], g['stocks']) == (0, leg['map'], plan['stocks']), 'round, map or stocks')
    require((out / f'{session}-Player.log').read_bytes() == (d / 'Player.log').read_bytes(), 'archived Player.log differs')
    frames = frames_evidence(tmp, session, row, g)
    played = re.sub('[-:]', '', str(g['time'])[:19])
    require(re.fullmatch(r'\d{8}T\d{6}', played) and played >= VISIT.fullmatch(plan['visit'])[1],
            'round is stamped before the plan was frozen (self-reported clocks)')
    return dict(checked, leg=leg['leg'], session=session, bot_seed=leg['seed'], frames=frames)


def headless_signature(report, code, plan, pin):
    """Exactly what the unweakened reconcile.py must say about two clean headless legs. Anything else fails."""
    if code == 0 or report.get('reconciled') is not False:
        raise ValueError('reconcile.py accepted a batch-mode capture-clock archive: stop and review, do not use the result')
    legs = [dict(leg=leg['leg'], pair=leg['pair'], bot_seat=leg['bot_seat'], session=session_of(plan, leg),
                 machine_consistent=False, problems=FRAMES_ONLY, attempts=1) for leg in plan['legs']]
    evidence = dict(journal_rows=1, launch_manifest=True, player_log=True, log_start=True, log_level=0, log_first_row=True,
                    log_terminal_row=True, frames=['start', 'frames'], frames_archived=True, archived_replays=1,
                    raw_results_unmerged=False, raw_frames=True)
    attempts = [dict(session=session_of(plan, leg), round=0, leg=leg['leg'], attribution='machine', base_seed=leg['seed'],
                     state='terminal_row', evidence=evidence) for leg in plan['legs']]
    expected = dict(tool=rec.SCHEMA, visit=plan['visit'], plan_sha256=pin, problems=[], manual=[], legs=legs,
                    pairs=[dict(pair='A', balanced=False, problems=['a leg is not machine-consistent'])], attempts=attempts,
                    summary=dict(legs=2, legs_machine_consistent=0, pairs_balanced=0, attempts=2, extra_attempts=0,
                                 unaccounted_attempts=0, manually_accounted_attempts=0))
    wrong = {key: report.get(key) for key, value in expected.items() if not rec.same(report.get(key), value)}
    require(code == 1 and not wrong, 'reconcile.py said something other than frames-only refusal: ' + json.dumps(wrong))


def variants(plan):
    """Counterfactual plans, each wrong about one thing the genuine records state.

    (name, plan, legs that must object, reasons each must give, sessions left unaccounted)
    """
    def both(**change):
        other = copy.deepcopy(plan)
        for leg in other['legs']:
            leg.update(change)
        return other

    swapped, reseeded = copy.deepcopy(plan), copy.deepcopy(plan)
    swapped['legs'][0]['bot_seat'], swapped['legs'][1]['bot_seat'] = 2, 1
    reseeded['legs'][1]['seed'] += 7
    names = [leg['leg'] for leg in plan['legs']]
    cases = [('seats swapped', swapped, names, ['launch seat', 'round 0: bot seat'], 0),
             ('other map', both(map=1), names, ['round 0: map'], 0),
             ('other bot kit', both(bot_kit='2,4,14'), names, ['launch kit', 'round 0: bot kit'], 0),
             ('other human kit', both(human_kit='2,4,14'), names, ['round 0: human kit'], 0),
             ('gamepad human', both(human_keyboard=False), names, ['round 0: human device'], 0),
             ('two rounds', both(rounds=2), names, ['1 terminal rows for 2 planned rounds'], 0),
             ('other stocks', dict(copy.deepcopy(plan), stocks=2), names, ['round 0: rules'], 0),
             ('other seed', reseeded, names[1:], ['no terminal rows attributed by seed'], 1)]
    for key in rec.FILES:
        other = copy.deepcopy(plan)
        other['files'][key] = digest(b'another ' + plan['files'][key].encode())
        cases.append((f'other {key}', other, names, ['launch files differ', 'round 0: policy, sidecar or build hash'], 0))
    return cases


def plan_controls(tmp, plan):
    """Are the passing checks live on this archive? Each wrong plan must draw its own named refusal."""
    scratch = Path(tempfile.mkdtemp(prefix='controls-', dir=tmp))
    fired = {}
    try:
        for name, other, legs, reasons, loose in variants(plan):
            path = scratch / 'plan.json'
            path.write_bytes(plan_bytes(other))
            report = rec.reconcile(path, [tmp / 'archive'])
            problems = {x['leg']: x['problems'] for x in report['legs']}
            missed = [f'{leg}: {reason}' for leg in legs for reason in reasons if not any(reason in p for p in problems[leg])]
            require(report['reconciled'] is False and not missed and report['summary']['unaccounted_attempts'] == loose,
                    f'control "{name}" did not fire: ' + ('; '.join(missed) or 'unaccounted attempts'))
            fired[name] = reasons
    finally:
        shutil.rmtree(scratch)
    return fired


def evaluate(tmp, pin):
    plan = load_pinned(tmp, pin)
    marker = json.loads((tmp / 'legs.started').read_text())
    require(marker['plan_sha256'] == pin, 'the legs were launched under another plan')
    require((tmp / 'legs.closed').read_bytes() == exit_receipt(tmp, plan, pin), 'wrong launch exit receipt')
    provenance = check_provenance(tmp)
    legs = [verify_leg(tmp, plan, leg) for leg in plan['legs']]
    require(len({leg['session'] for leg in legs}) == len({leg['bot_seed'] for leg in legs}) == len(legs), 'sessions or seeds repeat')
    done = subprocess.run([sys.executable, '-B', str(RECONCILE), str(tmp / 'plan.json'), str(tmp / 'archive'),
                           '--plan-sha256', pin], capture_output=True, text=True)
    require(done.returncode in (0, 1) and done.stdout, f'reconcile.py could not read the archive: {done.stderr.strip()}')
    report = json.loads(done.stdout)
    headless_signature(report, done.returncode, plan, pin)
    f = smoke.files(tmp)
    return dict(synthetic=True, claim=CLAIM, run=str(tmp), visit=plan['visit'], plan_sha256=pin, legs_started_utc=marker['utc'],
                reconcile=dict(exit=done.returncode, reconciled=False, failed_checks_per_leg=FRAMES_ONLY, report=report),
                plan_controls=plan_controls(tmp, plan), legs=legs, provenance=provenance, world_seed=smoke.WORLD_SEED,
                sim_sha256=smoke.sha256(f['shadow']), player_sha256=smoke.sha256(f['game']),
                instrumented_shim_sha256=smoke.sha256(f['library']), instrumented_assembly_sha256=smoke.sha256(f['assembly']),
                reviewed_sources=REVIEWED, unsupported=UNSUPPORTED, not_claimed=NOT_CLAIMED)


# ---- commands ----

def bounded(seconds):
    """One bounded attempt. The alarm ends the whole process group, compilers and player included."""
    if os.getpgrp() != os.getpid():
        os.setpgrp()
    signal.signal(signal.SIGALRM, lambda *_: os.killpg(0, signal.SIGKILL))
    signal.alarm(seconds)


def isolate(tmp):
    for key in [k for k in os.environ if k not in ('PATH', 'CUDA_VISIBLE_DEVICES', 'LANG', *THREADS)]:
        del os.environ[key]
    os.environ.update(HOME=str(tmp), TMPDIR=str(tmp), DOTNET_CLI_HOME=str(tmp), DOTNET_CLI_TELEMETRY_OPTOUT='1',
                      DOTNET_NOLOGO='1')


def prepare():
    checked = preflight('prepare')
    bounded(PREPARE_WALL)
    tmp = Path(tempfile.mkdtemp(prefix=PREFIX, dir='/tmp'))
    isolate(tmp)
    print(tmp, file=sys.stderr, flush=True)
    provenance = smoke.stage_model(tmp)
    build(tmp)
    f = smoke.files(tmp)
    fixed = smoke.fixed_launch_static(tmp, f['game'], f['library'], f['shadow'])
    pin = freeze_plan(tmp, new_visit())
    plan = json.loads((tmp / 'plan.json').read_bytes())
    receipt = dict(synthetic=True, phase='prepare; nothing launched', run=str(tmp), plan=str(tmp / 'plan.json'), plan_sha256=pin,
                   visit=plan['visit'], sessions=[session_of(plan, leg) for leg in plan['legs']], bot_seeds=SEEDS,
                   provenance=provenance, fixed_launch=fixed, reviewed_sources=REVIEWED, host=checked['host'],
                   next=f'pin plan_sha256 where this tool cannot write, then: probe.py legs {tmp} --plan-sha256 {pin}')
    (tmp / 'prepare.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    return receipt


def legs(path, pin):
    tmp = run_dir(path)
    checked = preflight('legs')
    load_pinned(tmp, pin)  # refuse a wrong pin before anything is touched
    started = time.monotonic()
    bounded(LEGS_WALL)
    isolate(tmp)
    fixed = run_legs(tmp, pin, started=started)
    return dict(evaluate(tmp, pin), fixed_launch=fixed, host=checked['host'], wall_seconds=round(time.monotonic() - started))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('prepare', help='private build and frozen plan; launches nothing')
    for name, text in (('legs', 'both launches under the pinned plan, then evaluate'),
                       ('evaluate', 'recheck a trusted run; loads its q32 library')):
        command = commands.add_parser(name, help=text)
        command.add_argument('run', type=Path, help=f'/tmp/{PREFIX}* directory printed by prepare')
        command.add_argument('--plan-sha256', required=True, help='the externally pinned SHA-256 of RUN/plan.json')
    args = parser.parse_args(argv)
    try:
        if args.command == 'prepare':
            report = prepare()
        elif args.command == 'legs':
            report = legs(args.run, args.plan_sha256)
        else:
            tmp = run_dir(args.run)
            preflight('evaluate')
            report = evaluate(tmp, args.plan_sha256)
    except Refused as error:
        print(f'visit_probe: {error}', file=sys.stderr)
        return 2
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, subprocess.CalledProcessError) as error:
        print(f'visit_probe: FAILED, nothing retried: {error!r}', file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
