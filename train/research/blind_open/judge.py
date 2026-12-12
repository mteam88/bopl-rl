"""One private, paired, open-loop challenge against a frozen, sampled q32 policy."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import secrets
import shutil
import signal
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT / 'native/artifacts/rl'
LIB = ART / 'menu00/x01.so'
Q32 = ROOT / 'native/target-q32/release/libbopl_sim.so'
MODEL = ART / 'v5_h512_142b/v5-142b-ema.bin'
PINS = {
    LIB: 'fac43bf7487d92d36bd8d15397ed3198b1d5d1b30c9c7a14432e7c837040ce23',
    Q32: '4a955ebe9fa1cf50a8dbc12112f7c4b82e35dcf65cad092246c4ed89094f34da',
    ROOT / 'native/fixtures/movement.rep': '813fda56cec79199cb3930c12c081352c7f80d8f15483983d9ff8f1e7595e7eb',
    MODEL: 'b6b0a6a1cec4583362f06882bb050e659df44fb906c8c564279be111e09c2e1e',
    Path(str(MODEL) + '.json'): 'e91f1a1152d2cdce13b6c0950aeaf4fc1465be657d8cffef100521318ac5009f',
}
CAP, REPEAT, MAX_BYTES = 10800, 4, 128 * 1024
N = CAP // REPEAT
RENEWABLE = 4
THREADS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'RAYON_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
PAUSE_DIRS = (HERE, HERE.parent, HERE.parent / 'tactical', HERE.parent / 'rank_transfer',
              ROOT / 'train', ROOT, ART, *(ART / name for name in (
                  'blind_open', 'menu00', 'horizon01', 'teacher_screen01', 'defense01',
                  'response01', 'single01', 'mirror01', 'mirror01/panel', 'mature_duel01',
                  'tactical01', 'tactical02')))


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def parse(raw):
    """Return two immutable streams, one (angle, buttons) byte pair per decision."""
    if len(raw) > MAX_BYTES:
        raise ValueError('submission too large')
    try:
        seats = json.loads(raw.decode('utf-8'))
    except (ValueError, RecursionError) as exc:
        raise ValueError('invalid JSON') from exc
    if type(seats) is not list or len(seats) != 2:
        raise ValueError('expected P1 and P2 programs')
    streams = []
    for runs in seats:
        if type(runs) is not list or not 1 <= len(runs) <= N:
            raise ValueError('invalid run list')
        buf = bytearray()
        for run in runs:
            if type(run) is not list or len(run) != 3 or not all(type(x) is int for x in run):
                raise ValueError('expected integer [count, angle, buttons]')
            count, angle, buttons = run
            if not (1 <= count <= N - len(buf)//2 and 0 <= angle <= 255 and 0 <= buttons <= 15):
                raise ValueError('invalid duration, angle or buttons')
            buf.extend(bytes((angle, buttons)) * count)
        if len(buf) != 2*N:
            raise ValueError('incomplete horizon')
        streams.append(bytes(buf))
    return tuple(streams)


def state(env):
    s = env.state
    h = s.header
    t, flags = h.episode_ticks, h.flags
    require(h.player_count == 2 and h.warmup_ticks == 240 and h.tick == 240+t and
            flags & 4 and not flags & 8 and 0 <= t <= CAP and bool(flags & 2) == (t == CAP)
            and (t < CAP or flags & 1), 'bad clock or flags')
    require(not any(s.entities[i].flags & (3 << 24) for i in range(h.entity_count)),
            'unexpected FORM export')
    return t, flags


def play(env, rival, side, program, stream, guard):
    """env has just reset. No challenger callback, RNG, or access to either row."""
    require(side in (0, 1) and type(program) is bytes and len(program) == 2*N, 'invalid leg')
    ticks, flags = state(env)
    require(ticks == 0 and not flags & 1 and not env.state.header.sudden_death, 'not a fresh start')
    require([p.id for p in env.state.players[:2]] == [1, 2] and
            env.state.players[0].team != env.state.players[1].team, 'not a duel')
    for p in range(2):
        # Only the program has raw controls. Legacy bot must retain its learned mask.
        env.set_actflags(p, RENEWABLE if p == side else 0)
        env.set_layout(p, 4, ablate=112)
        require((env.layout_of(p), env.ablation_of(p)) == (4, 112), 'writer mismatch')
    rival.configure(k=1, n=1, depth=6)
    rival.reset(stream)
    decisions, packets = [sha256(), sha256()], [sha256(), sha256()]
    n = 0
    while not flags & 1:
        if n % 64 == 0:
            guard()
        require(ticks == REPEAT*n < CAP, 'decision clock mismatch')
        m = env.mask[side]
        require(all(m[:272]) and list(m[272:]) == [1, 0, 0, 0, 0], 'program controls restricted')
        actions = [None, None]
        actions[side] = (*program[2*n:2*n+2], 0)
        actions[1-side] = tuple(map(int, rival.act(1-side)))
        for p, (a, b, h) in enumerate(actions):
            mask = env.mask[p]
            require(0 <= a < 256 and 0 <= b < 16 and 0 <= h < 5 and
                    mask[a] and mask[256+b] and mask[272+h], 'invalid or masked action')
            decisions[p].update(bytes((a, b, h)))
        env.step(actions)
        prev = ticks
        ticks, flags = state(env)
        dt = ticks - prev
        require(1 <= dt <= REPEAT and (dt == REPEAT or flags & 1), 'bad step length')
        for p, action in enumerate(actions):
            packets[p].update(bytes(action[:2])*dt)
        n += 1
    env.check()
    c = rival.counters()
    counts = {k: c[k] for k in ('decisions', 'searched', 'rollouts', 'steps', 'forward_rows')}
    require(env.ended and counts == dict(decisions=n, searched=0, rollouts=0, steps=0,
                                        forward_rows=2*n), 'sampler budget or terminal mismatch')
    winners = [bool(p.flags & 2) for p in env.state.players[:2]]
    score = None if flags & 2 else int(winners[side]) - int(winners[1-side])
    return dict(program_seat=side+1, policy_stream=stream, ticks=ticks, counters=counts,
                flags=flags, winners=winners, observation_overflow=env.observation_overflow,
                score=score, outcome={None: 'censored', 1: 'win', -1: 'loss', 0: 'draw'}[score],
                decisions_sha256=[h.hexdigest() for h in decisions],
                packets_sha256=[h.hexdigest() for h in packets])


def pair(programs, level, kit, model, world, handle, guard):
    reset_seed, policy_seed = secrets.randbits(31) | (1 << 31), secrets.randbits(32)
    lineup = dict(fixed=[2, 4, 14], pool=[], lineups=[kit*2], no_dup=False, mirror_share=0.)
    legs = []
    for side, program in enumerate(programs):
        guard()
        with world(seed=reset_seed, map_id=level, delay=0,
                   limit=CAP, loadouts=lineup) as env:
            require(env.loadouts == [kit, kit], 'loadout mismatch')
            with closing(handle(env, model, rollouts=1)) as rival:
                stream = (policy_seed << 32) | (side << 6) | 33
                legs.append(play(env, rival, side, program, stream, guard))
    return reset_seed, policy_seed, legs


def audit_files():
    sources = [Path(__file__).resolve(), *(ROOT / 'eval' / file for file in
               ('environment.py', 'native_policy.py', 'search_policy.py'))]
    result = {}
    for path in [*PINS, *sources]:
        digest = sha256(path.read_bytes()).hexdigest()
        require(path not in PINS or digest == PINS[path], f'pin mismatch: {path}')
        result[str(path.relative_to(ROOT))] = digest
    return result


def guard():
    require(__debug__ and sys.dont_write_bytecode and os.sched_getaffinity(0) == {8}
            and os.nice(0) == 19 and len(os.listdir('/proc/self/task')) == 1
            and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
            and all(os.environ.get(k) == '1' for k in THREADS), 'use documented CPU-only launcher')
    for directory in PAUSE_DIRS:
        require(not (directory / 'PAUSE').exists(), f'paused: {directory}')
    require(shutil.disk_usage(ART).free > 28 * 2**30 and
            int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0]) > 4*2**20,
            'low disk or memory')


def judge(raw, level, kit):
    programs = parse(raw)
    guard()
    files = audit_files()
    for key in list(os.environ):
        if key.startswith('BOPL'):
            del os.environ[key]
    os.environ.update(BOPL_RESEARCH_LIBRARY=str(LIB), BOPL_RL_BACKEND='rust',
                      BOPL_RL_INPROC_SPARE='0', BOPL_RL_WORLDS_PER_RUNTIME=str(1 << 20),
                      BOPL_QUIET_OVERFLOW='1', BOPL_RL_FORM_BODY='0', BOPL_RL_NO_RECORD='1',
                      BOPL_RL_ABILITY_SPAWNS='0')
    sys.path[:0] = [str(ROOT / d) for d in ('eval', 'league', 'native/tools')]
    import environment
    from native_policy import load, writer_ablation
    from search_policy import Handle
    import torch

    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        environment.configure(Path(tmp), Q32)
        require(environment.selected_game().resolve() == Q32.resolve(), 'wrong simulator')
        model, _ = load(MODEL, library=str(LIB))
        require(writer_ablation(model) == 112 and model.aim_ar and model.aim_fourier == 4
                and not model.actflags and (model.hidden, model.width, model.obs_size) == (512, 165, 4836),
                'unexpected policy')
        os.environ['BOPL_RL_FORM_BODY'] = '0'  # writer_ablation enables it; reset BEFORE opening a world
        require(not torch.cuda.is_initialized() and torch.get_num_threads() == 1, 'unexpected torch mode')
        reset_seed, policy_seed, legs = pair(programs, level, kit, model, environment.Environment, Handle, guard)
        guard()
        require(files == audit_files(), 'files changed during trial')
    return dict(protocol='blind_open/q32/v1', python=sys.version, files_sha256=files,
                submission_sha256=sha256(raw).hexdigest(), programs_sha256=[sha256(p).hexdigest() for p in programs],
                map_id=level, mirrored_kit=kit, reset_seed=reset_seed, policy_seed=policy_seed,
                cap=CAP, repeat=REPEAT, delay=0, form_body=False, ability_spawns=False, legs=legs)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--map', type=int, default=0, choices=range(124), metavar='LEVEL')
    ap.add_argument('--kit', type=int, nargs=3, default=[16, 28, 14])
    args = ap.parse_args()
    if len(set(args.kit)) != 3 or not set(args.kit) <= set(range(2, 39)) - {12, 15}:
        ap.error('need three distinct concrete ability IDs')
    budget = min([40] + [x for x in resource.getrlimit(resource.RLIMIT_CPU) if x >= 0])
    resource.setrlimit(resource.RLIMIT_CPU, (budget, budget))
    signal.alarm(90)
    print(json.dumps(judge(sys.stdin.buffer.read(MAX_BYTES+1), args.map, args.kit),
                     allow_nan=False, sort_keys=True))
