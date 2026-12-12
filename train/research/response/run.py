"""Response01: two fresh D0 specialist responses to frozen D0 142B. No automatic launches."""
import argparse
from collections import Counter
import fcntl
from functools import lru_cache
import importlib.util
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from types import ModuleType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
A = ROOT / 'native/artifacts/rl'
OUT = A / 'response01'
PYTHON = A / 'venv/bin/python'
PUFF, = (A / 'dependencies').glob('PufferLib-*')
INSTALLED, = (PUFF / 'pufferlib').glob('_C*.so')
GAME = A / 'libbopl_sim.so'
sys.path.insert(0, str(HERE.parent))
from response_debug import build_private as fp32
BUILD_SHA = 'ff69c8f60790ef21eec624a15d362926a42b28076da4250b4804ad9ea6ac7a60'
RECORD = fp32.BUILD/'receipt.json'
BINDING = fp32.PRIVATE/'pufferlib'/INSTALLED.name
PINS = HERE.parent / 'teacher_screen/pins.json'
PINS_SHA = 'accf0c40c7f1444adaa565a32eb71b06c7ce6b76b4a69c771f126663ad6e76fe'
STYLE = ROOT / 'styles/offense_kill_12_fast.toml'
SEEDS = (12881, 13137)
FAMILIES = ('close-brawl', 'magnet-pull')
IDS = [a for a in range(2, 39) if a not in (12, 15)]
STEPS, BATCH, METRICS = 245_760_000, 24_576, 2_457_600
WORKERS, BANKS, BUFFERS = 192, 2, 4
INITIAL = 'checkpoints/policy-000000000.bin'
FINAL = f'checkpoints/policy-{2*STEPS:09d}.bin'
ENV = dict(CUDA_VISIBLE_DEVICES='0', NVIDIA_TF32_OVERRIDE='0', PYTHONPATH=str(PUFF),
           PYTHONNOUSERSITE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
           BOPL_ENV_THREADS='10', BOPL_OMP_THREADS='1', BOPL_ASYNC='1', BOPL_TF32='0',
           BOPL_ROLLOUT_BF16='0', BOPL_TRAIN_BF16='0', BOPL_RL_BACKEND='rust',
           BOPL_RL_FORM_BODY='1', BOPL_RL_ABILITY_SPAWNS='0', BOPL_RL_NO_RECORD='1',
           BOPL_QUIET_OVERFLOW='1', BOPL_RL_GAME=str(GAME),
           BOPL_RL_BOOTSTRAP=str(ROOT/'native/fixtures/movement.rep'))


# The parser uses the installed Python sources; fp32.receipt checks the private
# copies for byte equality. Training must never load the old CUDA extension.
TRAIN_ENV = dict(ENV, PYTHONPATH=str(fp32.PRIVATE), BOPL_GPU_SPLIT='0')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode() + b'\n'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def pins():
    require(digest(PINS) == PINS_SHA, 'teacher pins drift')
    return read(PINS)


def lineups(family, seed):
    """Six IDs per row, learner first. Reject unordered overlaps, not repeat abilities."""
    require(family in FAMILIES and seed in SEEDS, 'unknown family or seed')
    kits = pins()['kits'][family]
    used = set()
    for s in SEEDS:
        rng = random.Random(f'response01-{s}')
        rows = []
        for kit in kits * 64:
            while True:
                other = rng.choices(IDS, k=3)
                key = tuple(sorted(other))
                if key not in used:
                    used.add(key)
                    rows.append(kit + other)
                    break
        rng.shuffle(rows)
        if s == seed:
            return rows


def table(rows):
    return ''.join(','.join(map(str, row)) + '\n' for row in rows).encode()


def directory(family, seed):
    return OUT / f'{family}_{seed}'


def command(seed, dest, parent):
    # 'self' supplies no league members. Both native banks hold the initial snapshot;
    # every path to sampling a replacement is disabled beyond the training horizon.
    return [str(PYTHON), '-B', '-u', str(ROOT/'train/train.py'), '--output', str(dest/'train'),
            '--game', str(GAME), '--init-weights', str(parent), '--loadout-set', str(dest/'lineups.txt'),
            '--loadout-learner-first', '--seed', str(seed), '--steps', str(STEPS),
            '--schedule-steps', str(STEPS), '--checkpoint-every', str(STEPS), '--metrics-every', str(METRICS),
            '--workers', str(WORKERS), '--banks', str(BANKS), '--buffers', str(BUFFERS),
            '--snapshot-interval', str(STEPS+1), '--opponent-timeout', str(STEPS+1), '--min-games', str(STEPS+1),
            '--learner-delay', '0', '--historical-every', '1', '--opponents', 'self', '--pool-size', '1',
            *common_args()]


def common_args():
    return ['--style', str(STYLE), *'''--training-maps training-111 --episode-ticks 10800 --stocks 0 --no-eval --no-in-run-rating
            --encoder v4 --hidden 512 --layers 1 --aim-fourier 4 --aim-ar 1 --v4-set-dim 128
            --v4-set-inner 64 --v4-flat-dim 256 --v4-ffn-dim 512 --v4-critic-dim 512 --v4-critic-privileged 1
            --v4-mean-pool 1 --v4-ablate 112 --v4-ent-attn 4 --v4-pre-ffn-dim 512 --v4-critic-bins 21
            --v4-belief-aux 1 --v4-geo-ext 1 --v4-full-rows 0 --v4-row-budget 6,12,18,8
            --optimizer muon-adamw --learning-rate 2e-5 --adam-lr 1e-5 --weight-decay .00015
            --ema-decay 0 --anneal-lr 0 --anneal-lr-fix 1 --prio-beta-fix 1 --vf-coef .5
            --horizon 128 --learner-passes 1 --minibatch-div 2 --gamma .995 --gae-lambda .9
            --reward-kill .2883693237829292 --reward-timeout -1 --style-fade-steps 1000000000000000000
            --entropy .0005 --entropy-floor .0002 --entropy-half-life 30000000
            --entropy-head-scale .015,1.2,.2 --entropy-free-rows 1'''.split()]


@lru_cache(maxsize=1)
def trainer_module():
    # This script is also importable as train.research.response.run. In that
    # case 'import train' would resolve to a namespace, not the CLI module.
    sys.path[:0] = [str(ROOT/'train'), str(PUFF)]
    spec = importlib.util.spec_from_file_location('response_trainer', ROOT/'train/train.py')
    train = importlib.util.module_from_spec(spec)
    # native_selfplay uses only the Python evict() function, but upstream
    # pufferlib.selfplay eagerly imports _C. Keep checks CUDA-free and never
    # leave the temporary module attached to a subsequent real backend.
    import pufferlib
    shadow = 'pufferlib._C' not in sys.modules and 'pufferlib.selfplay' not in sys.modules
    if shadow:
        sys.modules['pufferlib._C'] = ModuleType('pufferlib._C')
    try:
        spec.loader.exec_module(train)
    finally:
        if shadow:
            sys.modules.pop('pufferlib._C')
            if sys.modules.pop('pufferlib.selfplay', None) is not None:
                del pufferlib.selfplay
    return train


def parsed(cmd, rows):
    """Exercise the actual parser and style compiler without importing the CUDA binding."""
    train = trainer_module()
    old = sys.argv
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'lineups.txt'
            path.write_bytes(table(rows))
            sys.argv = cmd[3:]
            sys.argv[sys.argv.index('--loadout-set')+1] = str(path)
            a = train.arguments()
    finally:
        sys.argv = old
    require(a.loadouts['lineups'] == rows and a.loadouts['learner_first'] and a.loadouts['mode'] == 'set'
            and not a.loadouts['mirror_share'] and not a.bank_kits and not a.n_scripted, 'kit routing')
    require(a.opponents == 'self' and not a.bank_groups and a.historical_every == 1 and not a.team_every
            and min(a.min_games, a.snapshot_interval, a.opponent_timeout) > a.steps, 'bank replacement')
    require(a.no_eval and a.no_in_run_rating and not a.resume and not a.learner_delay
            and not a.single_slot_only and not a.renewable_hold and not a.no_idle_hold, 'action semantics')
    require(a.steps == STEPS and a.workers * a.horizon == BATCH and STEPS % BATCH == 0
            and a.workers % (a.banks*a.buffers) == 0 and BATCH // a.minibatch_div == 12288, 'geometry')
    shape = {key: getattr(a, 'v4_' + name) for name, (_, key) in train.V4_SHAPE.items()}
    spec = dict(architecture=train.layout.V4_ARCHITECTURE, hidden=a.hidden, num_layers=a.layers,
                aim_fourier=a.aim_fourier, aim_ar=a.aim_ar, v4_shape=shape,
                obs_size=train.layout.obs_size_of(train.layout.V4_LAYOUT_VERSION, shape))
    require(train.registry.policy_shape(a.init_weights) == spec, 'architecture mismatch')
    require(len(set(a.training_maps)) == 111, 'wrong training maps')
    return dict(shape=spec, maps=a.training_maps, style_sha256=a.style_sha256)


def manifest(family):
    require(Path.cwd() == ROOT and __debug__ and Path(sys.prefix) == PYTHON.parent.parent,
            'run unoptimized in repo root with native/artifacts/rl/venv/bin/python -B')
    train = trainer_module()
    require(digest(RECORD) == BUILD_SHA and fp32.receipt() == read(RECORD)
            and digest(BINDING) == read(RECORD)['binary'], 'private FP32 binding drift')
    pin = pins()
    model = pin['models']['142b']
    parent = ROOT / model['path']
    identity = train.checkpoint_identity(parent)
    require(identity == {k: model[k] for k in identity}, 'parent drift')
    inputs = [HERE/'run.py', HERE.parent/'gpu_guard.py', HERE/'README.md', PINS, GAME, INSTALLED, BINDING, RECORD, STYLE, Path(ENV['BOPL_RL_BOOTSTRAP']),
              ROOT/'native/data/map-sets.json', ROOT/'native/data/ability-coverage.json',
              PUFF/'config/default.ini', PUFF/'config/bopl.ini', PUFF/'pufferlib/__init__.py',
              PUFF/'pufferlib/selfplay.py', PUFF/'pufferlib/pufferl.py', ROOT/'native/tools/reference.py']
    for folder, modules in [('train', 'train counters native_selfplay native_vector bank_kits scripted_roster style_compile'),
                            ('eval', 'common evaluation_protocol layout map_catalogue map_set native_checkpoint native_metrics telemetry'),
                            ('league', 'registry pfsp')]:
        inputs += [ROOT/folder/(name+'.py') for name in modules.split()]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in inputs}
    require(all(pin['inputs'].get(k, v) == v for k, v in hashes.items()), 'teacher sim or fixture drift')
    starts = {s ^ i for s in SEEDS for i in range(WORKERS)}
    sides = {s ^ ((i*2654435761) & 0xffffffff) ^ 0x9e3779b9 for s in SEEDS for i in range(WORKERS)}
    require(len(starts) == len(sides) == WORKERS*len(SEEDS) and 0 not in starts|sides, 'seed collision')
    trials = {}
    for s in SEEDS:
        rows = lineups(family, s)
        cmd = command(s, directory(family, s), parent)
        require(Counter(tuple(r[:3]) for r in rows) == {tuple(k):64 for k in pin['kits'][family]}
                and set(a for r in rows for a in r[3:]) == set(IDS), 'unbalanced kit table')
        trials[str(s)] = dict(argv=cmd, lineups_sha256=sha256(table(rows)).hexdigest(), **parsed(cmd, rows))
    return dict(protocol='response01', family=family, parent=identity, inputs=hashes, environment=TRAIN_ENV,
                python=sys.version, numpy=train.native_selfplay.np.__version__, trials=trials)


def expect(record, **fields):
    for key, value in fields.items():
        require(record[key] == value, f'{key}: unexpected value')


def check_init(plan, seed, dest):
    train = trainer_module()
    trial = plan['trials'][str(seed)]
    root = dest/'train'
    init = root/INITIAL
    require(digest(dest/'lineups.txt') == trial['lineups_sha256'], 'lineup drift')
    identity = train.checkpoint_identity(init)
    require(identity['sha256'] == plan['parent']['sha256'] and train.registry.trained_delay(init) == 0
            and train.registry.action_flags(init) == 0, 'bootstrap weights, delay or flags')
    cfg = read(root/'config.json')
    expect(cfg, seed=seed, steps=2*STEPS, learner_steps=STEPS, init_weights=plan['parent'],
           evaluation_baseline=str(init), evaluation_baseline_identity=identity, workers=WORKERS,
           banks=BANKS, historical_every=1, team_every=0, scripted_banks=0, training_maps=trial['maps'],
           learner_delay_ticks=0, observation_delay_ticks=0, episode_ticks=10800, stocks=0,
           optimizer='muon-adamw', adam_lr=1e-5, learning_rate_schedule='constant',
           entropy=.0005, entropy_floor=.0002, entropy_half_life=30000000, entropy_head_scale=[.015,1.2,.2],
           game=str(GAME), native_binding_sha256=plan['inputs'][str(BINDING.relative_to(ROOT))])
    require(not any(cfg.get(k) for k in ('ema_decay','bank_kits','resumed','shared_actor','kl_reference')), 'mode')
    expect(cfg['style'], sha256=trial['style_sha256'], fade_steps=10**18)
    require(digest(root/'style.bin') == trial['style_sha256'], 'style drift')
    expect(cfg['runtime'], player_binary_sha256=plan['inputs'][str(GAME.relative_to(ROOT))])
    expect(cfg['fixes'], schedule_steps=STEPS, prio_beta_fix=1, v4_full_rows='0')
    expect(cfg['loadouts'], mode='set', learner_first=True, mirror_share=0,
           lineups=lineups(plan['family'], seed), set_file=str(dest/'lineups.txt'))
    expect(cfg['native']['env'], learner_delay=0, observation_delay=9, seed=seed, historical_every=1,
           loadout_learner_first=1, scripted_kinds=0, action_repeat=4, warmup_ticks=240, banks=BANKS,
           mirror_share_ppm=0, max_episode_ticks=10800, reward_kill_milli=288, reward_timeout_milli=-1000)
    expect(cfg['native']['train'], seed=seed, learning_rate=2e-5, gamma=.995, gae_lambda=.9, adam=2,
           adam_lr_scale=.5, horizon=128, minibatch_size=12288, total_timesteps=3*STEPS)
    expect(cfg['native']['vec'], primary_rows=48, total_agents=576, num_buffers=4, num_frozen_banks=2)
    expect(cfg['selfplay'], bank_groups=['all','all'], min_games=STEPS+1, snapshot_interval=STEPS+1,
           opponent_timeout=STEPS+1, native_steps_per_learner_decision=3, historical_games_per_bank=96)
    expect(read(Path(str(init)+'.json')), **trial['shape'], step=0, learner_steps=0,
           config=dict(cfg, evaluation_baseline=None, evaluation_baseline_identity=None))
    return cfg


def check_row(row, step):
    expect(row, learner_steps=step, step=2*step, update=step//BATCH, native_agent_steps=3*step,
           opponent_game_decisions=step, pool_opponents=['self@0']*BANKS)
    expect(row['pool']['pfsp'], candidates=1, draws=0, serving=1)
    require(len(row['pool']['banks']) == BANKS, 'bank count')
    for bank in row['pool']['banks']:
        expect(bank, opponent='self@0', group='all', pending=None)
    require(all(math.isfinite(row[k]) for k in ('policy_loss','value_loss','kl','entropy','gradient_norm',
                                                'clip_fraction','mean_reward','learning_rate','learner_sps'))
            and math.isclose(row['learning_rate'], 2e-5, rel_tol=1e-6), 'bad training diagnostics')


def receipt(plan, seed, dest):
    train = trainer_module()
    cfg = check_init(plan, seed, dest)
    root = dest/'train'
    status = read(root/'status.json')
    require(status == read(root/'result.json') and status['matches'] > 0, 'missing or inconsistent result')
    expect(status, status='complete', step=2*STEPS, learner_steps=STEPS, target_steps=2*STEPS,
           target_learner_steps=STEPS, checkpoint=str(root/FINAL))
    state = read(root/'pool/state.json')
    expect(state, global_step=3*STEPS, update_index=STEPS//BATCH, checkpoint=str(root/FINAL))
    expect(state['counts'], learner_steps=STEPS, game_steps=2*STEPS, opponent_game_decisions=STEPS,
           matches=status['matches'])
    maps = state['counts']['map_matches']
    require(set(maps) == set(map(str, cfg['training_maps'])) and sum(maps.values()) == status['matches'], 'maps')
    pool = state['pool']
    initial = str(root/INITIAL)
    expect(pool, picks=[], num_banks=BANKS, pool=[dict(path=initial, name='self@0', permanent=False)])
    require(not (root/'pool.jsonl').read_bytes() and list(state['ledger']) == [initial]
            and len(pool['banks']) == BANKS, 'pool drift')
    for bank in pool['banks']:
        expect(bank, cur_opp_path=initial, pending_opp_path=None, group='all', num_hist_envs=96)
        require(bank['hist_n'] > 0, 'inactive bank')
    games = sum(b['hist_n'] for b in pool['banks'])
    require(games == state['ledger'][initial]['games'] == status['matches'], 'bank exposure')
    data = (root/'metrics.jsonl').read_bytes().splitlines()
    require(len(data) == 1 + STEPS//METRICS, 'metric count')
    for i, line in enumerate(data):
        step = i*METRICS or BATCH
        row = json.loads(line)
        check_row(row, step)
    expect(row, matches=games, map_matches=maps)
    expect(row['pool']['pfsp'], games=games)
    final = root/FINAL
    endpoint = train.checkpoint_identity(final)
    require(endpoint['sha256'] != plan['parent']['sha256'] and final.stat().st_size == (root/INITIAL).stat().st_size,
            'invalid endpoint')
    expect(read(Path(str(final)+'.json')), **plan['trials'][str(seed)]['shape'], step=2*STEPS,
           learner_steps=STEPS, config=cfg, precision='float32')
    files = ('status.json','result.json','config.json','pool/state.json','metrics.jsonl','pool.jsonl','style.bin')
    return dict(pin=sha256(canonical(plan)).hexdigest(), seed=seed, family=plan['family'], matches=games,
                initial=train.checkpoint_identity(root/INITIAL), endpoint=endpoint, path=str(final),
                outputs={f:digest(root/f) for f in files}, learner_steps=STEPS, physical_steps=2*STEPS,
                overflow=row.get('set_overflow_total'))


def guard():
    for folder in (OUT, A, A/'horizon01', A/'teacher_screen01', A/'defense01'):
        require(not (folder/'PAUSE').exists(), f'paused: {folder}')
    require(shutil.disk_usage(A).free > 20 * 2**30, 'low disk')


def preflight(*, allow_self=False):
    guard()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '0' and os.environ.get('NVIDIA_TF32_OVERRIDE') == '0',
            'launch with CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0')

    from gpu_guard import available
    available(allow_self=allow_self)


def reserve(plan, seed):
    dest = directory(plan['family'], seed)
    require(not dest.exists(), 'refusing to overwrite or resume a seed')
    path = OUT/'plan.json'
    if not path.exists():
        OUT.mkdir()  # no adoption of a preexisting directory without a plan
        with path.open('xb') as stream:
            stream.write(canonical(plan))
    require(path.read_bytes() == canonical(plan), 'different family or input drift')
    dest.mkdir()
    (dest/'lineups.txt').write_bytes(table(lineups(plan['family'], seed)))
    return dest


def monitor(proc, plan, seed, dest):
    root = dest/'train'
    start = changed = time.monotonic()
    previous = 0
    initialized = False
    while proc.poll() is None:
        guard()
        now = time.monotonic()
        require(now-start < 7200 and now-changed < 600, 'wall or no-progress timeout')
        if (root/'status.json').exists():
            status = read(root/'status.json')  # trainer replaces this file atomically
            step = status['learner_steps']
            expect(status, pid=proc.pid, target_learner_steps=STEPS, target_steps=2*STEPS, step=step*2)
            require(previous <= step <= STEPS and step % BATCH == 0, 'progress mismatch')
            if step > previous:
                previous, changed = step, now
                if not initialized:
                    check_init(plan, seed, dest)
                    initialized = True
                require(not (root/'pool.jsonl').stat().st_size, 'unexpected bank event')
                # Only examine complete metric lines, including the last fully flushed one.
                data = (root/'metrics.jsonl').read_bytes().split(b'\n')[:-1]
                require(0 < len(data) <= 1 + STEPS//METRICS, 'metric count')
                check_row(json.loads(data[-1]), (len(data)-1)*METRICS or BATCH)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    require(proc.returncode == 0, f'trainer exit {proc.returncode}; see {dest}/train.log')


def launch(plan, seed, pin):
    require(sha256(canonical(plan)).hexdigest() == pin, 'pin mismatch')
    with (A/'research-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight()
        dest = reserve(plan, seed)
        args = plan['trials'][str(seed)]['argv']
        env = {k:os.environ[k] for k in ('HOME','PATH','LD_LIBRARY_PATH','TMPDIR','LANG') if k in os.environ}
        env.update(plan['environment'])
        with (dest/'train.log').open('xb') as log:
            # Inherit the exclusive lock even if the launcher is forcibly killed.
            proc = subprocess.Popen(args, cwd=ROOT, env=env, pass_fds=(lock.fileno(),),
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            try:
                monitor(proc, plan, seed, dest)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
        guard()
        require(manifest(plan['family']) == plan and (OUT/'plan.json').read_bytes() == canonical(plan), 'input drift')
        result = receipt(plan, seed, dest)
        tmp = dest/'receipt.tmp'
        tmp.write_bytes(canonical(result))
        tmp.rename(dest/'receipt.json')
        return result


def verify(plan, seed):
    dest = directory(plan['family'], seed)
    require((OUT/'plan.json').read_bytes() == canonical(plan), 'plan drift')
    result = receipt(plan, seed, dest)
    require((dest/'receipt.json').read_bytes() == canonical(result), 'receipt drift')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest='mode', required=True)
    for mode in ('check', 'run', 'verify'):
        p = commands.add_parser(mode, allow_abbrev=False)
        p.add_argument('--family', required=True, choices=FAMILIES)
        if mode != 'check':
            p.add_argument('--seed', required=True, type=int, choices=SEEDS)
        if mode == 'run':
            p.add_argument('--pin', required=True)
    a = parser.parse_args()
    plan = manifest(a.family)
    if a.mode == 'check':
        print(sha256(canonical(plan)).hexdigest())
        return
    if a.mode == 'run':
        def stop(signum, frame):
            raise SystemExit(128+signum)
        signal.signal(signal.SIGTERM, stop)
        result = launch(plan, a.seed, a.pin)
    else:
        result = verify(plan, a.seed)
    print(canonical(result).decode(), end='')


if __name__ == '__main__':
    main()
