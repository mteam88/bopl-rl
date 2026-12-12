"""OS01: the trusted side. Raw, immutable tapes only; full responsive games."""
from contextlib import closing, contextmanager
from hashlib import sha256
import os
from pathlib import Path
import resource
import shutil
import signal
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'blind_open'))
import judge as j

require = j.require
OUT = j.ART / 'open_search01'
CAT = j.ROOT / 'native/data/map-sets.json'
KIT = (16, 28, 14)


def guard():
    require(__debug__ and sys.dont_write_bytecode and os.sched_getaffinity(0) == {7}
            and os.nice(0) == 19 and len(os.listdir('/proc/self/task')) == 1
            and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
            and os.environ.get('PYTHONNOUSERSITE') == '1'
            and all(os.environ.get(k) == '1' for k in j.THREADS), 'use documented CPU launcher')
    for d in (*j.PAUSE_DIRS, HERE, OUT, j.ART / 'dc01'):
        require(not os.path.lexists(d / 'PAUSE'), f'paused: {d}')
    require(shutil.disk_usage(j.ART).free > 28*2**30 and
            int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0]) > 4*2**20,
            'low disk or memory')


def limit(cpu):
    cap = min([cpu] + [n for n in resource.getrlimit(resource.RLIMIT_CPU) if n >= 0])
    resource.setrlimit(resource.RLIMIT_CPU, (cap, cap))
    signal.alarm(3*cap)


def files():
    paths = [CAT, HERE/'arena.py', HERE/'study.py', HERE/'PLAN.md',
             *(j.ROOT / 'eval' / f for f in ('replay_data.py', 'evaluation_protocol.py', 'layout.py', 'telemetry.py',
                                            'map_catalogue.py', 'map_set.py', 'kill_credit.py', 'elo_ladder.py')),
             j.ROOT/'native/tools/reference.py']
    return {**j.audit_files(), **{str(p.relative_to(j.ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths}}


def world_seed(seed):
    # bopl_random, first draw after research_reset. Zero is excluded.
    seed ^= seed << 13 & 0xffffffff
    seed ^= seed >> 17
    return seed ^ (seed << 5 & 0xffffffff)


def verify_wire(env, path, decode, start, kit, leg):
    import numpy as np
    env.replay(path)
    meta, inputs = decode(path)
    path.unlink()
    require((meta['level'], meta['seed'], meta['mode'], meta['stocks'], meta['ticks']) ==
            (start['map'], world_seed(start['reset']), 0, 0, 240+leg['ticks']) and
            [p['team'] for p in meta['players']] == [0, 1] and all(not p['keyboard'] and p['abilities'] == kit for p in meta['players']),
            'native lineup or setup differs')
    require(not inputs['delay'].any() and not inputs['angle'][:240].any() and not inputs['buttons'][:240].any()
            and (inputs['seq'] == np.arange(1, meta['ticks']+1)[:, None]).all()
            and (inputs['buttons'] <= 15).all(), 'native replay framing')
    for p in (0, 1):
        a = inputs[240:, p]
        b = np.column_stack((a['angle'], a['buttons'])).astype('u1').tobytes()
        require(sha256(b).hexdigest() == leg['packets_sha256'][p], 'native packet mismatch')
    leg.update(replay=meta['sha256'], seed=meta['seed'], sudden=bool(env.state.header.sudden_death))


@contextmanager
def engine():
    guard()
    for key in list(os.environ):
        if key.startswith('BOPL'):
            del os.environ[key]
    os.environ.update(BOPL_RESEARCH_LIBRARY=str(j.LIB), BOPL_RL_BACKEND='rust',
                      BOPL_RL_INPROC_SPARE='0', BOPL_RL_WORLDS_PER_RUNTIME=str(1 << 20),
                      BOPL_QUIET_OVERFLOW='1', BOPL_RL_FORM_BODY='0', BOPL_RL_NO_RECORD='0',
                      BOPL_RL_ABILITY_SPAWNS='0')
    sys.path[:0] = [str(j.ROOT/d) for d in ('eval', 'league', 'native/tools')]
    from environment import Environment, configure, selected_game
    from native_policy import load, writer_ablation
    from search_policy import Handle
    from replay_data import decode
    import torch
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        configure(Path(tmp), j.Q32)
        require(selected_game().resolve() == j.Q32.resolve(), 'wrong simulator')
        model, _ = load(j.MODEL, library=str(j.LIB))
        require(writer_ablation(model) == 112 and model.aim_ar and model.aim_fourier == 4
                and not model.actflags and (model.hidden, model.width, model.obs_size) == (512, 165, 4836),
                'unexpected policy')
        os.environ['BOPL_RL_FORM_BODY'] = '0'
        require(not torch.cuda.is_initialized() and torch.get_num_threads() == 1, 'unexpected torch mode')

        def run(start, programs):
            kit = start['kit']
            lineup = dict(fixed=[2, 4, 14], pool=[], lineups=[kit*2], no_dup=False, mirror_share=0.)
            legs = []
            for side, program in enumerate(programs):
                guard()
                with Environment(seed=start['reset'], map_id=start['map'], delay=0,
                                 limit=j.CAP, loadouts=lineup) as env:
                    require(env.loadouts == [kit, kit], 'loadout mismatch')
                    with closing(Handle(env, model, rollouts=1)) as rival:
                        stream = (start['policy'] << 32) | (side << 6) | 33
                        # init() joins a short-lived world-open helper. Linux can
                        # still list its task just after pthread_join returns.
                        until = time.monotonic() + .05
                        while len(os.listdir('/proc/self/task')) != 1 and time.monotonic() < until:
                            time.sleep(.001)
                        guard()
                        leg = j.play(env, rival, side, program, stream, guard)
                        verify_wire(env, Path(tmp)/'check.rep', decode, start, kit, leg)
                        legs.append(leg)
            return legs
        yield run
        guard()


def smoke():
    limit(45)
    guard()
    before = j.audit_files()
    # Map zero and low seeds are outside all study starts. No score output.
    start = dict(map=0, kit=list(KIT), reset=73, policy=74)
    tape = bytes((255, 15, 64, 15, 0, 0, 128, 4, 128, 4, 1, 0))*450
    with engine() as play:
        then = time.process_time()
        a = play(start, (tape, tape))
        b = play(start, (tape, tape))
        require(a == b and min(l['ticks'] for l in a) >= 24, 'nonreproducible or short probe')
        require(before == j.audit_files(), 'judge drift')
        print('replay packets and deterministic repeat verified; 4 games, CPU seconds:',
              round(time.process_time()-then, 3))


if __name__ == '__main__':
    if sys.argv[1:] != ['smoke']:
        raise SystemExit('arena.py smoke')
    smoke()
