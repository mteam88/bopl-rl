"""Read-only FM01 training closure oracle. No project imports, native code or panels."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
A = ROOT / 'native/artifacts/rl'
WATCH = [ROOT, ROOT/'train', ROOT/'train/research', ROOT/'train/research/mix_run',
         ROOT/'train/research/mix_oracle', A] + [A/p for p in '''fm01 fm01-canary fm01/panel br01
         br01-canary br01/panel br01-screen dc01 dc01/panel dc01-canary bridge01 bridge02 response01
         teacher_screen01 horizon01 defense01 mirror01 mirror01-canary bank-route-01 single01
         defense01/gate horizon01/panel mirror01/panel'''.split()]


def guard():
    for folder in WATCH:
        if os.path.lexists(folder/'PAUSE'):
            sys.exit('PAUSE: '+str(folder))


if (not __debug__ or not sys.dont_write_bytecode or os.sched_getaffinity(0) != {5}
        or os.getpriority(os.PRIO_PROCESS, 0) != 19 or os.getenv('CUDA_VISIBLE_DEVICES') != ''
        or os.getenv('NVIDIA_TF32_OVERRIDE') != '0' or any(k.startswith('BOPL') for k in os.environ)
        or any(os.getenv(k) != '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                                            'NUMEXPR_NUM_THREADS', 'RAYON_NUM_THREADS', 'PYTHONNOUSERSITE'))):
    sys.exit('requires clean CPU5 nice19 single-thread CUDA-hidden python -B without -O; see README')
guard()
import numpy as np

BASE = 'b6b0a6a1cec4583362f06882bb050e659df44fb906c8c564279be111e09c2e1e'
BR_TRAIN = '4aaac81fea8735c45cddc4225aa5a4e1f1f00272a10dddb3d0bcba6218fc5bee'
BR_PANEL = 'd9d1b2126cf5cd27312e05b4fedee9cdd0defa75a7a6993ec28808d3e08c9864'
IDS = [i for i in range(2, 39) if i not in (12, 15)]
N = 3775744
BATCH = 24576
FILES = '''train.log packing.bin deals.bin counts.jsonl witness.json train/status.json train/result.json
           train/config.json train/pool/state.json train/metrics.jsonl train/pool.jsonl train/style.bin'''.split()


def check(ok, why):
    if not ok:
        raise ValueError(why)


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def seal(h):
    check(isinstance(h, str) and re.fullmatch('[0-9a-f]{64}', h), 'invalid SHA-256')
    return h


def regular(path):
    check(path.resolve() == path and path.is_file(), f'not a regular unlinked path: {path}')
    return path


def digest(path):
    h = hashlib.sha256()
    with regular(path).open('rb') as file:
        for chunk in iter(lambda: file.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def decode(blob):
    def obj(pairs):
        d = dict(pairs)
        check(len(d) == len(pairs), 'duplicate key')
        return d
    data = json.loads(blob, object_pairs_hook=obj)
    canonical(data)  # rejects even nested NaN and infinity
    return data


def read(path, pin=None):
    blob = regular(path).read_bytes()
    data = decode(blob)
    if pin is not None:
        check(sha(blob) == seal(pin) and blob == canonical(data), f'seal: {path}')
    return data


def match(obj, **fields):
    for k, v in fields.items():
        check(k in obj and canonical(obj[k]) == canonical(v), f'mismatch: {k}')


def order(short):
    seeds = random.Random('FM01:paired:units:1').sample(range(40000, 72000), 12)[:7]
    first = random.Random('FM01:order:1').sample(range(6), 3)
    check(seeds == [66883,48118,48985,51512,54837,50977,57135] and first == [5,4,2], 'assignment draw')
    return [(a, s) for i, s in enumerate(seeds[-1:] if short else seeds[:6]) for a in ('MF' if i in first else 'FM')]


def routes(arm):
    # Label workers by which opponent is active. Assign rows by sorting tagged
    # physical slots: learner, bank 0 live, bank 1 live, unused. Stable per buffer.
    blocks = {'F': [0, 1]*24, 'M': [-1, 0, -1, 1]*8}
    bank = blocks[arm]*4
    fixed = np.full((len(bank), 22), -1, dtype=np.int32)
    offset = 0
    for buf in range(4):
        slots = []
        for i in range(buf*len(bank)//4, (buf+1)*len(bank)//4):
            b = bank[i]
            labels = [0, 0] if b < 0 else [0, 1 if b == 0 else 3, 2 if b == 1 else 3]
            fixed[i, :6] = [len(labels), 2, 2 if b >= 0 else 0, b+1, 0, b]
            slots.extend((label, i, j) for j, label in enumerate(labels))
        for _, i, j in sorted(slots):
            fixed[i, 8+j] = offset
            offset += 1
    return fixed


def clocks(arm, n):
    # Per 4-buffer rollout: 48 learner rows per buffer plus one live
    # and one idle row per historical game. Derived independently of slots.
    historical = {'F': 192, 'M': 64}[arm]
    h = 128*n
    return dict(learner_steps=192*h, opponent_game_decisions=historical*h,
                game_steps=(192+historical)*h, padded=(192+2*historical)*h,
                self_play_learner=(192-historical)*h)


def advance(x):
    x ^= x << 13
    x ^= x >> 17
    x ^= x << 5
    return x


def draws(seed, count, maps, banks):
    """Vectorized over workers, ordinal 1 is the discarded identity reset."""
    w = np.arange(len(banks), dtype=np.uint32)
    main = (w ^ seed)*747796405 + 2891336453
    side = (w*2654435761) ^ (seed ^ 0x9e3779b9)
    check(main.all() and side.all(), 'degenerate RNG')
    raw = np.empty((count+1, len(w), 8), dtype=np.uint8)
    ids, arenas = np.asarray(IDS), np.asarray(sorted(maps))
    for i in range(1, count+1):
        if not i % 512:
            guard()
        advance(main)  # world seed is not returned by the native witness
        raw[i, :, 0] = arenas[advance(main) % 111]
        raw[i, :, 1] = (advance(side) & 1) * (banks >= 0)
        for slot in range(6):
            raw[i, :, 2+slot] = ids[advance(main) % 35]
    return raw


def replay(path, arm, seed, maps, n):
    guard()
    fixed = routes(arm)
    banks = fixed[:, 5]
    workers = len(banks)
    w = np.arange(workers)
    trace = regular(path/'deals.bin')
    check(trace.stat().st_size == (n+1)*workers*128, 'deal length')
    raw = np.memmap(trace, dtype='<i4', mode='r', shape=(n+1, workers, 32))
    ordinal = raw[:, :, 6].astype(np.int64)
    delta = np.diff(ordinal, axis=0)
    check(np.all(ordinal[0] == 2) and delta.min() >= 0 and delta.max() <= 128, 'ordinal jump')
    # For any boundaries a <= b: age at b is at least 128*(b-a)
    # minus 2700 decisions per completed game, and must remain <2700.
    residual = 128*np.arange(n+1)[:, None] - 2700*(ordinal-2)
    check((residual - np.minimum.accumulate(residual, axis=0)).max() < 2700, 'reset gap')
    del residual
    check(ordinal.max() <= 65536, 'ordinal memory guard; manual review required')
    table = draws(seed, int(ordinal.max()), maps, banks)
    by_route = {k: {} for k in ('self', 'bank0', 'bank1')}
    slots = {k: np.zeros(39, dtype=np.int64) for k in ('self', 'historical_learner', 'frozen')}
    hist = np.zeros((n+1, 124), dtype=np.int64)
    for a in range(0, n+1, 128):
        guard()
        section = slice(a, a+128)
        z = raw[section]
        check(np.all(z[:, :, :4] == fixed[:, :4]) and np.all(z[:, :, 5] == banks)
              and np.all(z[:, :, 8:22] == fixed[:, 8:]) and not z[:, :, 29:].any(), 'routing or pins')
        current = table[ordinal[section], w]
        check(np.all(z[:, :, 7] == np.arange(a, a+len(z))[:, None]*128)
              and np.all(z[:, :, 28] == current[:, :, 0]) and np.all(z[:, :, 4] == current[:, :, 1])
              and np.all(z[:, :, 22:28] == current[:, :, 2:]), 'clock, map, seat or kit')
    # Enumerate each worker's completed ordinals exactly once. Locate the
    # first boundary *after* each completion by a separate binary search.
    for i, b in enumerate(banks):
        completed = np.arange(2, ordinal[-1, i])
        end = np.searchsorted(ordinal[:, i], completed, side='right')
        data = table[completed, i]
        np.add.at(hist, (end, data[:, 0]), 1)
        group = by_route[('self', 'bank0', 'bank1')[b+1]]
        observed = int(np.count_nonzero(delta[:, i]))
        for key, value in [('games', len(end)), ('boundary_witnessed', observed),
                           ('reconstruction_only', len(end)-observed)]:
            if value:
                group[key] = group.get(key, 0)+value
        if b == -1:
            slots['self'] += np.bincount(data[:, 2:].ravel(), minlength=39)
        else:
            for seat in (0, 1):
                mask = data[:, 1] == seat
                key = f'learner_seat_{seat}'
                if mask.any():
                    group[key] = group.get(key, 0)+int(mask.sum())
                kit = data[:, 2+3*seat:5+3*seat]
                for role, sel in [('historical_learner', mask), ('frozen', ~mask)]:
                    slots[role] += np.bincount(kit[sel].ravel(), minlength=39)
    hist.cumsum(axis=0, out=hist)
    totals = np.column_stack([(ordinal[:, banks == b]-2).sum(axis=1) for b in (-1, 0, 1)])
    terminals = totals.sum(axis=1)+totals[:, 0]
    with regular(path/'counts.jsonl').open('rb') as f:
        for u, row in enumerate(hist):
            if u % 256 == 0:
                guard()
            c = clocks(arm, u)
            counts = dict(matches=int(totals[u].sum()), map_matches={str(i): int(row[i]) for i in np.flatnonzero(row)},
                          learner_terminals=int(terminals[u]), delays=[1,1], flags=[1,1], writers=[0,0],
                          **{k: c[k] for k in ('learner_steps','game_steps','opponent_game_decisions')})
            check(f.readline() == canonical(counts), f'boundary counters {u}')
        check(not f.read(1), 'extra counters')
    seen = int(np.count_nonzero(hist[-1]))
    if n == 10000:
        check(seen == 111 and all(by_route[f'bank{b}'].get(f'learner_seat_{s}', 0)
                                 for b in (0,1) for s in (0,1)), 'exposure coverage')
    exposure = dict(matches=counts['matches'], clocks=c, maps_seen=seen, by_route=by_route,
                    slots_by_ability={k: {str(i): int(v[i]) for i in IDS} for k, v in slots.items()})
    return exposure, hist, totals, terminals


def packing(path, n, rows):
    blob = regular(path).read_bytes()
    check([row['update'] for row in rows] == [1, *range(100,n+1,100)], 'packing clocks')
    check(len(blob) == n*52, 'packing length')
    arr = np.frombuffer(blob, '<i4').reshape(n, 13).astype(np.int64)
    samples = 12288
    check(arr.min() >= 0 and np.all(arr[:, 8] == samples) and not arr[:, 9:].any(), 'packing counters')
    lost, used = arr[:, :4], arr[:, 4:8]
    demand = lost+used
    capacity = samples*np.array([6,12,18,8])
    check(np.all(demand <= samples*np.array([6,24,48,32])) and np.all(used <= capacity)
          and np.all((lost == 0) | (used == capacity)), 'packing capacity')
    events = np.any(lost > 0, axis=1).cumsum()
    cumulative = lost.cumsum(axis=0)
    for row in rows:
        i = row['update']-1
        match(row, set_overflow=lost[i].tolist(), set_rows=[round(int(k)/samples, 3) for k in used[i]],
              set_overflow_total=cumulative[i].tolist(), set_overflow_updates=int(events[i]))
        check('set_cut_total' not in row and 'set_cut' not in row, 'cut telemetry')
    e = lost[:, 2]
    return dict(trace_sha256=sha(blob), observed_minibatches=n, unseen_minibatches=n,
                sampled_slots_observed=samples*n, overflow_updates=int(events[-1]),
                by_set_updates=np.count_nonzero(lost, axis=0).tolist(), retained=used.sum(axis=0).tolist(),
                dropped=cumulative[-1].tolist(), demand=demand.sum(axis=0).tolist(), peak_dropped=lost.max(axis=0).tolist(),
                observed_entity_affected_slots_bounds=[int(((e+47)//48).sum()), int(np.minimum(e, 7680).sum())])


def rates(g, w, d):
    return dict(games=g, winrate=w/g if g else None, score=(2*w+d)/(2*g) if g else None)


def credits(pool, expected, previous):
    match(pool, schema=2, size=1)
    check(len(pool['banks']) == 2, 'bank count')
    current = []
    for row, g, prev in zip(pool['banks'], expected, previous, strict=True):
        d = row['draws']
        w = round(g*row['winrate']) if g else 0
        wld = (w, g-w-d, d)
        check(type(d) is int and all(x >= y for x,y in zip(wld,prev)), 'invalid bank WLD')
        match(row, opponent='self@0', group='all', pending=None, score_at_swap=0.0,
              epochs_to_align=0, **rates(g,w,d))
        current.append(wld)
    w,l,d = map(sum, zip(*current))
    total = rates(w+l+d,w,d)
    match(pool, winrate=total['winrate'], entries=[dict(name='self@0', step=0, learner_steps=0, **total)])
    match(pool['pfsp'], games=w+l+d, candidates=1, draws=0, serving=1)
    return current


def metrics(path, arm, n, hist, totals, terminals):
    lines = regular(path).read_bytes().splitlines()
    logged = [1, *range(100,n+1,100)]
    check(len(lines) == len(logged), 'metric count')
    rows = [decode(line) for line in lines]
    previous = [(0,0,0)]*2
    elapsed = 0
    for u, row in zip(logged, rows):
        c = clocks(arm, u)
        match(row, update=u, step=c['game_steps'], native_agent_steps=c['padded'], learner_steps=u*BATCH,
              opponent_game_decisions=c['opponent_game_decisions'], learner_fraction=u*BATCH/c['game_steps'],
              matches=int(totals[u].sum()), map_matches={str(i): int(hist[u,i]) for i in np.flatnonzero(hist[u])},
              overlap=True, pool_opponents=['self@0']*2, script_assignments={})
        check(not {'scripted','scripted_share','bank_kits'} & row.keys(), 'alternate opponents')
        episodes = row['behavior']['totals']['episodes']
        check(type(episodes) in (int,float) and episodes == terminals[u]-terminals[u-1], 'episode clock')
        previous = credits(row['pool'], totals[min(n,u+1),1:].tolist(), previous)
        start = (u-1)*BATCH
        check(math.isclose(row['entropy_coefficient'], max(.0002,.0005*2**(-start/30000000)), rel_tol=2e-7)
              and math.isclose(row['prio_beta'], .2+.8*start/245760000, rel_tol=2e-7)
              and math.isclose(row['learning_rate'], 2e-5, rel_tol=1e-6), 'schedule')
        style = row['style']
        check(all(type(v) in (int,float) for v in (style['scale'],row['style_scale'],style['paid_per_decision'],
                    row['style_paid'],row['style/early_kill'],style['terms']['early_kill']['pay_per_decision']))
              and set(style['terms']) == {'early_kill'} and style['scale'] == row['style_scale'] == 1
              and style['paid_per_decision'] == row['style_paid'] == row['style/early_kill'] ==
              style['terms']['early_kill']['pay_per_decision'], 'reward style')
        free = sum(row['env'].get('hold_'+str(i),0) for i in (1,2,4,8,16))
        all_rows = free+row['env'].get('latched_decisions',0)
        check(all_rows >= free >= 0 and row['free_fraction'] == (max(1/16,free/all_rows) if all_rows else None),
              'free fraction')
        check(all(type(row[k]) in (int,float) for k in ('policy_loss','value_loss','kl','entropy','gradient_norm',
                  'clip_fraction','mean_reward','learner_sps','elapsed','wall_seconds')) and
              row['elapsed'] > elapsed and row['elapsed'] >= row['wall_seconds'] > 0 and
              math.isclose(row['learner_sps']*row['wall_seconds'], BATCH), 'diagnostics')
        elapsed = row['elapsed']
    return rows, previous


def state_check(path, arm, n, initial, endpoint, momentum, exposure, hist, wld):
    state = read(path/'train/pool/state.json')
    c = exposure['clocks']
    match(state, schema=1, checkpoint=endpoint, momentum=str(momentum), global_step=c['padded'], update_index=n)
    check('ema' not in state and not (path/'train/pool.jsonl').stat().st_size, 'EMA or pool activity')
    match(state['counts'], matches=exposure['matches'], game_steps=c['game_steps'], learner_steps=c['learner_steps'],
          opponent_game_decisions=c['opponent_game_decisions'],
          map_matches={str(i): int(hist[i]) for i in np.flatnonzero(hist)})
    w,l,d = map(sum, zip(*wld))
    telemetry = state['counts']['telemetry']
    check(len(telemetry) == 16 and type(telemetry[12]) in (int,float) and telemetry[12] == 2*exposure['matches']-(w+l+d), 'terminal count')
    match(state, ledger={initial: dict(name='self@0', games=w+l+d, wins=w, draws=d, step=0, learner_steps=0)})
    pool = state['pool']
    limit = round(245760001*c['padded']/c['learner_steps'])
    match(pool, pool=[dict(path=initial, name='self@0', permanent=False)], last_snapshot_step=0,
          max_size=1, num_banks=2, picks=[], min_games=245760001, snapshot_interval=limit, opp_timeout_steps=limit)
    for b, (bank, (w,l,d)) in enumerate(zip(pool['banks'], wld, strict=True)):
        check(w+l+d > 0 and w+l+d == exposure['by_route'][f'bank{b}']['games'], 'bank exposure')
        match(bank, hist_n=w+l+d, hist_wins=w, hist_draws=d, group='all', cur_opp_path=initial,
              pending_opp_path=None, opp_started_step=0, num_hist_envs=96 if arm == 'F' else 32,
              epoch_armed=0, last_score_at_swap=0.0, last_epochs_to_align=0)
    check(set(momentum.parent.glob('momentum-*.bin')) == {momentum}
          and momentum.stat().st_size == 4*(3*N+1), 'optimizer size')
    buf = np.memmap(momentum, mode='r', dtype='<f4')
    check(np.isfinite(buf).all() and buf[-1] == 2*n, 'optimizer clock')


def checkpoint(path, c):
    side = Path(str(path)+'.json')
    data = read(side)
    cfg = data['config']
    check(regular(path).stat().st_size == 4*N, 'checkpoint length')
    weights = np.memmap(path, mode='r', dtype='<f4')
    check(np.isfinite(weights).all(), 'nonfinite checkpoint')
    h = digest(path)
    expected = dict(schema=1, backend='pufferlib-native', architecture='bopl-v4-mingru', hidden=512, num_layers=1,
                    aim_fourier=4, aim_ar=1, v4_shape=cfg['v4_shape'], obs_size=4836, action_sizes=[256,16,5],
                    precision='float32', step_unit='physical_player_decisions', weights_sha256=h, config=cfg,
                    step=c['game_steps'], learner_steps=c['learner_steps'])
    check(canonical(data) == canonical(expected), 'sidecar drift')
    return dict(sha256=h, metadata_sha256=digest(side)), cfg, weights


def motion(a,b):
    result = {}
    for k, start, rows in [('aim',2011392,144), ('buttons',2085120,16), ('hold',2093312,5), ('mingru',2989312,1536)]:
        sl = slice(start,start+rows*512)
        diff = np.subtract(b[sl],a[sl],dtype=np.float64).reshape(rows,512)
        touched = np.flatnonzero(np.any(diff,axis=1)).tolist()
        check(touched, 'unchanged '+k)
        result[k] = dict(changed=int(np.count_nonzero(diff)), total=diff.size, rows_changed=len(touched),
                         rms=float(np.mean(diff*diff)**.5))
        if k == 'hold':
            result['changed_hold_indices'] = touched
    return result


def config(cfg, job, maps, outputs):
    arm, seed, n = job['arm'], job['seed'], job['updates']
    c = clocks(arm, n)
    workers, every = (192,1) if arm == 'F' else (128,2)
    padded = c['padded']//(128*n)
    match(cfg, evaluation_baseline=None, evaluation_baseline_identity=None, init_weights=job['parent'],
          steps=c['game_steps'], learner_steps=n*BATCH, workers=workers, seed=seed, banks=2, historical_every=every,
          team_every=0, scripted_banks=0, training_maps=maps, learner_delay_ticks=0, observation_delay_ticks=0,
          episode_ticks=10800, stocks=0, optimizer='muon-adamw', learning_rate_schedule='constant',
          loadouts=dict(mode='pool', pool=IDS, lineups=[], fixed=[2,4,14], set_file=None, no_dup=False, mirror_share=0.0))
    check(not {'ema_decay','bank_kits','resumed','shared_actor','kl_reference','single_slot_only',
               'no_idle_hold','renewable_hold'} & cfg.keys(), 'unexpected mode')
    match(cfg['v4_shape'], ablate=112)
    match(cfg['fixes'], schedule_steps=245760000, prio_beta_fix=1, v4_full_rows='0')
    match(cfg['style'], sha256=outputs['train/style.bin'], fade_steps=10**18)
    match(cfg['selfplay'], banks=2, seed=seed, max_size=1, bank_groups=['all','all'], min_games=245760001,
          snapshot_interval=245760001, opponent_timeout=245760001, native_steps_per_learner_decision=padded/192,
          historical_games_per_bank=workers//(2*every))
    native = cfg['native']
    match(native, seed=seed)
    match(native['vec'], total_agents=padded, num_buffers=4, num_threads=workers, num_frozen_banks=2, primary_rows=48,
          frozen_bank_pct=(workers//(8*every)+.000001)/(padded//4))
    ratio = float(np.nextafter(np.float32(192/padded),np.float32(np.inf)))
    match(native['train'], seed=seed, total_timesteps=c['padded'], replay_ratio=ratio, horizon=128,
          minibatch_size=12288, adam=2, learning_rate=2e-5, gamma=.995, gae_lambda=.9)
    env = native['env']
    mask = sum(1 << i for i in IDS)
    match(env, seed=seed, players=2, action_repeat=4, observation_delay=9, learner_delay=0, stocks=0,
          banks=2, historical_every=every, scripted_kinds=0, warmup_ticks=240, max_episode_ticks=10800,
          mirror_share_ppm=0, loadout_pool=mask & 0x7fffffff, loadout_pool_hi=mask >> 31, loadout_no_dup=0,
          reward_kill_milli=288, reward_timeout_milli=-1000)
    check(not any(env.get(k) for k in ('loadout_learner_first','loadout_kits_share_ppm','bank_kits','team_every')),
          'kit override')
    for chunk, suffix in enumerate(('', '_hi', '_2', '_3')):
        key = 'training_map_mask'+suffix
        match(env, **{key: sum(1 << (i%31) for i in maps if i//31 == chunk)})
    check(sha(canonical(cfg)) == job['config_sha256'], 'initial config pin')
    # Remove only checked assignment/geometry fields. Any *other* variation
    # between jobs (including seeds, styles or native switches elsewhere) fails.
    normal = deepcopy(cfg)
    native = normal['native']
    for group, keys in [(normal, 'seed steps learner_steps workers historical_every'),
                        (normal['selfplay'], 'seed native_steps_per_learner_decision historical_games_per_bank'),
                        (native, 'seed'), (native['env'], 'seed historical_every'),
                        (native['vec'], 'total_agents num_threads frozen_bank_pct'),
                        (native['train'], 'seed total_timesteps replay_ratio')]:
        for k in keys.split():
            del group[k]
    return sha(canonical(normal))


def log_check(path, arm, loadouts):
    text = regular(path).read_text()
    shape = '96 of 144' if arm == 'F' else '64 of 80'
    banner = (f'bopl batched rollout forward: 3 groups, {shape} rows per buffer, '
              'H=512, layers=1, zero_copy=0 (actions 0), tf32=0, bf16=0, sparse_obs=1')
    check([s for s in text.splitlines() if 'rows per buffer' in s] == [banner]
          and all(k in text for k in ('policy v4/v5 chain','packed observation rows','memcpys captured in the graph',
                                     'v4 train graph: slot 0','v4 train graph: slot 1'))
          and not re.search(r'fallback|error|failure|illegal|split|segfault|traceback|out of memory|pufferl_load_frozen_bank:'
                            r'|CU(?:BLAS|DNN)_STATUS_(?!SUCCESS)|non[- ]?finite|\b(?:nan|inf|infinity)\b', text, re.I),
          'native startup or failure')
    effective = [decode(s.split(': ',1)[1]) for s in text.splitlines() if s.startswith('Effective loadouts: ')]
    check(canonical(effective) == canonical([loadouts]), 'loadout banner')


def audit(path, job, allocation, receipt_pin, maps):
    guard()
    arm, seed, n = job['arm'], job['seed'], job['updates']
    c = clocks(arm,n)
    attempt = dict(stage='canary' if n == 100 else 'run', key=path.name, allocation=allocation)
    marker = sha(canonical(attempt))
    read(path/'attempt.json', marker)
    check(not any(os.path.lexists(path/f'{s}.tmp') for s in ('attempt','receipt')), 'unfinished job')
    receipt = read(path/'receipt.json', receipt_pin)
    train = path/'train'
    initial, final = job['initial'], job['endpoint']
    momentum = train/'pool'/f"momentum-{c['game_steps']:09d}.bin"
    outputs = {k: digest(path/k) for k in FILES+[str(momentum.relative_to(path))]}
    match(receipt, outputs=outputs)
    check(set((train/'checkpoints').iterdir()) == {Path(p+s) for p in (initial,final) for s in ('','.json')},
          'checkpoint inventory')
    before, cfg, a = checkpoint(Path(initial), clocks(arm,0))
    after, actual, b = checkpoint(Path(final), c)
    check(before['sha256'] == BASE != after['sha256'], 'bootstrap or unchanged endpoint')
    common_config = config(cfg, job, maps, outputs)
    log_check(path/'train.log', arm, cfg['loadouts'])
    cfg.update(evaluation_baseline=initial, evaluation_baseline_identity=before)
    check(canonical(cfg) == canonical(actual) == canonical(read(train/'config.json')), 'endpoint config')
    exposure, hist, totals, terminals = replay(path, arm, seed, maps, n)
    witness = dict(loads=[initial]*2, updates=n, exposure=exposure)
    check(outputs['witness.json'] == sha(canonical(witness)), 'witness')
    rows, wld = metrics(train/'metrics.jsonl', arm, n, hist, totals, terminals)
    packed = packing(path/'packing.bin', n, rows)
    check(packed['trace_sha256'] == outputs['packing.bin'], 'packing changed')
    state_check(path, arm, n, initial, final, momentum, exposure, hist[-1], wld)
    status = read(train/'status.json')
    match(status, status='complete', checkpoint=final, matches=exposure['matches'], step=c['game_steps'],
          learner_steps=n*BATCH, target_steps=c['game_steps'], target_learner_steps=n*BATCH)
    check(canonical(status) == canonical(read(train/'result.json')) and status['elapsed'] > 0, 'status/result')
    elapsed = rows[-1]['elapsed']
    rebuilt = dict(contract_sha256=sha(canonical(job)), arm=arm, seed=seed, updates=n, path=final,
                   initial=before, endpoint=after, outputs=outputs, clocks=c, optimizer_steps=2*n,
                   matches=exposure['matches'], learner_terminals=int(terminals[-1]), bank_games=totals[-1,1:].tolist(),
                   self_matches=int(totals[-1,0]), elapsed=status['elapsed'], training_elapsed=elapsed,
                   training_learner_sps=BATCH*n/elapsed, motion=motion(a,b), packing=packed,
                   overflow=packed['dropped'], attempt_sha256=marker)
    check(sha(canonical(rebuilt)) == receipt_pin == digest(path/'receipt.json'), 'receipt reconstruction')
    check(all(digest(path/k) == h for k,h in outputs.items()) and digest(path/'attempt.json') == marker,
          'trace changed during replay')
    for filename, key in [(initial,before),(final,after)]:
        check(digest(Path(filename)) == key['sha256'] and digest(Path(filename+'.json')) == key['metadata_sha256'],
              'changed checkpoint')
    fields = ('arm','seed','endpoint','matches','self_matches','learner_terminals','bank_games','clocks','packing')
    return dict({k: rebuilt[k] for k in fields}, by_route=exposure['by_route'], common_config=common_config)


def folder(short):
    return A/('fm01-canary' if short else 'fm01')


def contracts(spec, parent, short):
    n = 100 if short else 10000
    jobs = spec['canary' if short else 'trials']
    for (arm, seed), job in zip(order(short), jobs, strict=True):
        key = f'{arm.lower()}_{seed}'
        train = folder(short)/key/'train'
        c = clocks(arm,n)
        match(job, name=key, arm=arm, seed=seed, parent=parent, clocks=c, updates=n,
              initial=str(train/'checkpoints/policy-000000000.bin'),
              endpoint=str(train/'checkpoints'/f"policy-{c['game_steps']:09d}.bin"))
        seal(job['config_sha256'])
        argv = job['argv']
        check(argv[:4] == [str(A/'venv/bin/python'), '-B', '-u', str(ROOT/'train/train.py')], 'training entry')
        for k, v in {'output': train, 'seed': seed, 'workers': 192 if arm == 'F' else 128,
                     'historical-every': 1 if arm == 'F' else 2, 'learner-delay': 0, 'loadout-pool':'all-1',
                     'banks':2, 'buffers':4, 'horizon':128, 'game': A/'libbopl_sim.so',
                     'style':ROOT/'styles/offense_kill_12_fast.toml', 'optimizer':'muon-adamw', 'learning-rate':'2e-5',
                     'learner-passes':1, 'ema-decay':0, 'gamma':'.995', 'gae-lambda':'.9',
                     'reward-kill':'.2883693237829292', 'reward-timeout':'-1', 'style-fade-steps':10**18,
                     'steps':n*BATCH, 'schedule-steps':245760000,
                     'checkpoint-every':n*BATCH, 'metrics-every':2457600, 'snapshot-interval':245760001,
                     'opponent-timeout':245760001,'min-games':245760001, 'opponents':'self', 'pool-size':1,
                     'training-maps':'training-111', 'episode-ticks':10800, 'stocks':0, 'v4-ablate':112,
                     'v4-full-rows':0, 'v4-row-budget':'6,12,18,8', 'minibatch-div':2}.items():
            flag = '--'+k
            check(argv.count(flag) == 1 and argv[argv.index(flag)+1] == str(v), 'command '+flag)
        check(argv.count('--init-weights') == 1 and Path(argv[argv.index('--init-weights')+1]).is_absolute(),
              'initial weights command')
        check('--no-eval' in argv and '--no-in-run-rating' in argv and not set(argv) &
              {'--loadout-set','--loadout-learner-first','--resume','--bank-kits','--mirror-share'}, 'command mode')
    return jobs


def provenance(spec, proof, short, canary):
    match(spec, protocol='FM01', python=sys.version)
    match(spec['upstream'], training=BR_TRAIN, panel=BR_PANEL)
    for key in ('closure','summary'):
        seal(spec['upstream'][key])
    for key in ('allocation','receipt'):
        seal(proof[key])
    models = proof['models']
    check(set(models) == set('base k2 r2 g27579 g30518 g38969 g30381 g38067 g38683'.split()), 'upstream roster')
    for pair in models.values():
        check(type(pair) is list and len(pair) == 2 and all(seal(h) for h in pair), 'upstream identity')
    check(len({v[0] for v in models.values()}) == 9, 'duplicate upstream weights')
    check(models['base'][0] == BASE, '142B parent')
    seal(spec['panel_design'])
    expected = dict(spec['upstream'], models=models, allocation=proof['allocation'], receipt=proof['receipt'])
    if not short:
        expected['canary'] = seal(canary)
    check(canonical(proof) == canonical(expected), 'upstream proof')
    match(spec['environment'], BOPL_TF32='0', BOPL_TRAIN_BF16='0', BOPL_ROLLOUT_BF16='0',
          BOPL_RL_FORM_BODY='1', BOPL_RL_ABILITY_SPAWNS='0', BOPL_GPU_SPLIT='0', BOPL_ASYNC='1')
    parent = dict(sha256=BASE, metadata_sha256=models['base'][1])
    both = {mode: contracts(spec,parent,mode) for mode in (True,False)}
    commands = set()
    for job in both[True]+both[False]:
        cmd = job['argv'].copy()
        for flag in ('--output','--seed','--steps','--checkpoint-every','--workers','--historical-every'):
            cmd[cmd.index(flag)+1] = '_'
        commands.add(tuple(cmd))
    check(len(commands) == 1, 'unmatched command')
    # Never descend into earlier studies, binaries, libraries or panel data.
    sources = spec['sources']
    required = {'train/research/'+k for k in ('mix_design/design.py','mix_design/deals.py','mix_design/units.py',
                'mix_run/engine.py','mix_run/run.py','mix_run/study.py','mix_run/audit.py','mix_run/packing.py',
                'mix_run/worker.py')} | {'train/train.py','train/native_vector.py','train/native_selfplay.py'}
    check(required <= sources.keys(), 'missing sources')
    checked = 0
    for k,h in sources.items():
        seal(h)
        rel = Path(k)
        check(not rel.is_absolute() and '..' not in rel.parts, 'source path')
        if rel.parts[0] in ('train','league','eval','styles') and rel.suffix in ('.py','.md','.c','.toml'):
            check(digest(ROOT/rel) == h, 'source drift: '+k)
            checked += 1
    return both[short], checked


def group(short, pin, allocation, closure, canary=None):
    guard()
    root = folder(short)
    for h in (pin,allocation,closure):
        seal(h)
    close = read(root/'complete.json', closure)  # require closure before even opening the plan
    plan = read(root/'plan.json', allocation)
    spec = plan['spec']
    check(set(plan) == {'spec','pin','upstream'} and sha(canonical(spec)) == pin == plan['pin'], 'spec pin')
    jobs, checked = provenance(spec,plan['upstream'],short,canary)
    keys = {job['name'] for job in jobs}
    check(set(close) == {'allocation','records'} and close['allocation'] == allocation
          and set(close['records']) == keys, 'closure coverage')
    allowed = keys | {'plan.json','complete.json'} | (set() if short else {'panel'})
    check(all(p.name in allowed for p in root.iterdir()), 'unexpected reservation entries')
    maps = read(ROOT/'native/data/map-sets.json')['training-111']
    check(len(maps) == len(set(maps)) == 111 and all(type(m) is int and 0 <= m < 124 for m in maps), 'map set')
    reports = []
    for job in jobs:
        key = job['name']
        try:
            reports.append(audit(root/key,job,allocation,seal(close['records'][key]),maps))
        except Exception as error:
            raise ValueError(f'{key}: {error}') from error
    check(len({r['common_config'] for r in reports}) == 1, 'unmatched config')
    check(len({r['endpoint']['sha256'] for r in reports}) == len(reports), 'duplicate endpoint')
    guard()
    check(digest(root/'complete.json') == closure and digest(root/'plan.json') == allocation, 'changed seal')
    return dict(allocation=allocation, closure=closure, checked_sources=checked, jobs=reports), plan['upstream']


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('stage', choices=['canary','full'])
    for arg in ('pin','canary-allocation-sha256','canary-sha256','training-allocation-sha256','training-sha256'):
        parser.add_argument('--'+arg, required=not arg.startswith('training'))
    args = parser.parse_args()
    extra = (args.training_allocation_sha256, args.training_sha256)
    if (args.stage == 'full' and not all(extra)) or (args.stage == 'canary' and any(x is not None for x in extra)):
        parser.error('both training digests are required only for full')
    for value in extra if args.stage == 'full' else ():
        seal(value)
    canary, proof = group(True,args.pin,args.canary_allocation_sha256,args.canary_sha256)
    result = dict(protocol='FM01', pin=args.pin, stage=args.stage, canary=canary)
    if args.stage == 'full':
        full, upstream = group(False,args.pin,*extra,args.canary_sha256)
        check(upstream == dict(proof, canary=args.canary_sha256), 'canary dependency')
        check(full['jobs'][0]['common_config'] == canary['jobs'][0]['common_config'], 'changed recipe')
        check(len({j['endpoint']['sha256'] for g in (canary,full) for j in g['jobs']}) == 14, 'endpoint reuse')
        result['training'] = full
    sys.stdout.buffer.write(canonical(result))


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        sys.exit('FM01 refused: '+str(e))
