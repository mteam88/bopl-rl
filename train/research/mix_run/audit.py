"""FM01 CPU receipt. Reconstruct the worker's witness from traces, not its JSON totals."""
import json
import math
from pathlib import Path
import re
import time

import numpy as np

from mirror_train import trial as mx
from mix_design import deals
from mix_run.engine import check_pool
from mix_run import packing
from mx_clear.check import motion
from response import run as r
from response.run import canonical, digest, expect, read, require


def header(path, g):
    sha = mx.check_log(path)
    text = path.read_text()
    expected = (f'bopl batched rollout forward: 3 groups, {g.workers//2} of {g.padded//4} rows per buffer, '
                'H=512, layers=1, zero_copy=0 (actions 0), tf32=0, bf16=0, sparse_obs=1')
    require([l for l in text.splitlines() if 'rows per buffer' in l] == [expected], 'native geometry or precision')
    for s in ('policy v4/v5 chain', 'packed observation rows', 'memcpys captured in the graph',
              'v4 train graph: slot 0', 'v4 train graph: slot 1'):
        require(s in text, 'missing startup header: '+s)
    require(not re.search('fallback|error|failure|illegal|split', text, re.I), 'native failure or fallback')
    return sha


def identity(path, cfg, clocks):
    meta = Path(path+'.json')
    data = read(meta)
    require(Path(path).stat().st_size == 4*3775744, 'checkpoint size')
    sha = digest(Path(path))
    expected = dict(schema=1, backend='pufferlib-native', precision='float32', architecture='bopl-v4-mingru',
           hidden=512, num_layers=1, aim_fourier=4, aim_ar=1, v4_shape=cfg['v4_shape'], obs_size=4836,
           action_sizes=[256,16,5], weights_sha256=sha, step_unit='physical_player_decisions',
           step=clocks['game_steps'], learner_steps=clocks['learner_steps'])
    require(canonical(data) == canonical(dict(expected, config=cfg)), 'checkpoint sidecar drift')
    return dict(sha256=sha, metadata_sha256=digest(meta))


def initial(job, contract):
    require(canonical(contract) == canonical(job.contract()), 'contract drift')
    cfg = job.config()
    base = identity(job.initial, cfg, job.geometry.clocks(0))
    require(base['sha256'] == contract['parent']['sha256'], 'wrong parent')
    cfg.update(evaluation_baseline=job.initial, evaluation_baseline_identity=base)
    root = job.dest/'train'
    require(canonical(read(root/'config.json')) == canonical(cfg) and
            digest(root/'style.bin') == cfg['style']['sha256'], 'config or style drift')
    return base, cfg


def integer(x):
    return type(x) is int and x >= 0


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def schedules(row, n):
    # Native log supplies float32 diagnostics for the just optimized batch.
    start = (n-1)*r.BATCH
    entropy = max(.0002, .0005 * math.exp2(-start/30000000))
    beta = .2 + .8 * start/r.STEPS
    for key, target in [('entropy_coefficient', entropy), ('prio_beta', beta)]:
        require(number(row[key]) and math.isclose(row[key], target, rel_tol=2e-7), 'schedule: '+key)
    style = row['style']
    require(number(row['style_scale']) and number(style['scale']) and row['style_scale'] == style['scale'] == 1
            and set(style['terms']) == {'early_kill'} and number(style['paid_per_decision'])
            and style['paid_per_decision'] == row['style_paid'] == row['style/early_kill'] ==
            style['terms']['early_kill']['pay_per_decision'], 'style drift')
    # Hold and latch statistics refer to completed episodes, possibly none.
    env = row['env']
    free = sum(env.get(f'hold_{h}', 0.) for h in (1,2,4,8,16))
    total = free + env.get('latched_decisions', 0.)
    fraction = row['free_fraction']
    require(0 <= free <= total and (fraction is None if not total else
            number(fraction) and fraction == max(1/16, free/total)), 'free fraction')


def rates(row, games, wins, draws):
    require(all(map(integer, (games,wins,draws))) and wins+draws <= games, 'impossible bank result')
    require(integer(row['games']) and row['games'] == games, 'pool games')
    for key, numerator in [('winrate', wins), ('score', wins+draws/2)]:
        require((number(row[key]) and row[key] == numerator/games) if games else row[key] is None,
                'inconsistent pool '+key)


def credit(pool, banks):
    # Reconstruct integer W/L/D, including zero-game windows. Credits at the
    # metric boundary are cumulative through *collection*, not optimization.
    require([b['games'] for b in pool['banks']] == banks, 'metric credit clock')
    totals = []
    for b, games in zip(pool['banks'], banks, strict=True):
        require(not games or number(b['winrate']) and 0 <= b['winrate'] <= 1, 'bank winrate')
        wins = round(games*b['winrate']) if games else 0
        rates(b, games, wins, b['draws'])
        totals.append((games, wins, b['draws']))
    games, wins, draws = map(sum, zip(*totals))
    require(len(pool['entries']) == 1 and integer(pool['pfsp']['games']) and pool['pfsp']['games'] == games,
            'pool size or total')
    entry = pool['entries'][0]
    expect(entry, name='self@0', step=0, learner_steps=0)
    rates(entry, games, wins, draws)
    require(pool['winrate'] == entry['winrate'], 'overall winrate')
    return totals


def metric(job, row, i):
    canonical(row)  # reject nonfinite values, even in fields not used here
    n = i*100 or 1
    require(n <= job.updates, 'extra metric')
    require(all(integer(row[k]) for k in ('update','step','learner_steps','native_agent_steps','matches',
                'opponent_game_decisions')) and all(map(integer, row['map_matches'].values())), 'metric counts')
    require(row['script_assignments'] == {} and 'scripted' not in row and 'scripted_share' not in row, 'scripts')
    schedules(row, n)
    c = job.geometry.clocks(n)
    expect(row, update=n, step=c['game_steps'], learner_steps=c['learner_steps'], native_agent_steps=c['padded'],
           opponent_game_decisions=c['opponent_game_decisions'], learner_fraction=c['learner_steps']/c['game_steps'],
           pool_opponents=['self@0']*2)
    require(row['overlap'] is True and 'bank_kits' not in row and len(row['pool']['banks']) == 2, 'metric mode')
    expect(row['pool']['pfsp'], candidates=1, draws=0, serving=1)
    for b in row['pool']['banks']:
        expect(b, opponent='self@0', group='all', pending=None)
    require(all(type(row[k]) in (float, int) for k in ('policy_loss','value_loss','kl','entropy','gradient_norm',
                'clip_fraction','mean_reward','learning_rate','learner_sps','wall_seconds','elapsed')) and
            math.isclose(row['learning_rate'], 2e-5, rel_tol=1e-6) and row['elapsed'] >= row['wall_seconds'] > 0 and
            math.isclose(row['learner_sps']*row['wall_seconds'], r.BATCH), 'bad diagnostics or throughput')
    require(len(row['set_overflow_total']) == 4 and all(type(x) is int and x >= 0 for x in row['set_overflow_total']),
            'missing overflow telemetry')


def progress(job, contract):
    """Optional supervisor callback. No scores or partial results returned."""
    root = job.dest/'train'
    last = time.monotonic()
    previous = offset = i = 0

    def check(pid):
        nonlocal last, previous, offset, i
        require(time.monotonic()-last < 600, 'stalled training')
        log = job.dest/'train.log'
        if log.stat().st_size:
            mx.check_log(log)
        if (root/'status.json').is_file():
            status = read(root/'status.json')
            step = status['learner_steps']
            require(type(step) is int and previous <= step <= job.clocks['learner_steps'] and step % r.BATCH == 0
                    and status['status'] in ('starting','running','complete'), 'invalid progress')
            expect(status, pid=pid, target_steps=job.clocks['game_steps'], target_learner_steps=job.clocks['learner_steps'],
                   step=job.geometry.clocks(step//r.BATCH)['game_steps'])
            if step > previous:
                if previous == 0:
                    initial(job, contract)
                previous, last = step, time.monotonic()
        if (root/'metrics.jsonl').is_file():
            with (root/'metrics.jsonl').open('rb') as f:
                f.seek(offset)
                while (line := f.readline()).endswith(b'\n'):
                    metric(job, json.loads(line), i)
                    i, offset = i+1, f.tell()
    return check


def clocks(job, lines):
    """Rollout being optimized vs the most recently collected one, by bank."""
    require(len(lines) == 1+job.updates//100, 'metric count')
    g = job.geometry
    size = 4*32*g.workers
    with (job.dest/'counts.jsonl').open('rb') as counters, (job.dest/'deals.bin').open('rb') as trace:
        index = 0
        counts = None
        previous = [(0,0,0)] * 2
        elapsed = 0
        overflow = [0]*4
        for i,line in enumerate(lines):
            row = json.loads(line)
            metric(job, row, i)
            require(row['elapsed'] > elapsed, 'nonmonotone metrics')
            elapsed = row['elapsed']
            require(all(x >= y for x,y in zip(row['set_overflow_total'], overflow, strict=True)), 'overflow regressed')
            overflow = row['set_overflow_total']
            while index <= row['update']:
                before, counts = counts, json.loads(counters.readline())
                index += 1
            expect(counts, learner_steps=row['learner_steps'], matches=row['matches'], map_matches=row['map_matches'])
            episodes = row['behavior']['totals']['episodes']
            require(number(episodes) and episodes >= 0 and episodes == counts['learner_terminals'] -
                    before['learner_terminals'], 'learner episode delta')
            trace.seek(size*min(index, job.updates))
            frame = np.frombuffer(trace.read(size), '<i4').reshape(g.workers, 32)
            banks = [int((frame[(b+1)*g.every-1::2*g.every,6]-2).sum()) for b in range(2)]
            totals = credit(row['pool'], banks)
            for old, new in zip(previous, totals, strict=True):
                games, wins, draws = (b-a for a,b in zip(old, new, strict=True))
                require(wins >= 0 and draws >= 0 and wins+draws <= games, 'regressing bank totals')
            previous = totals
        require(index == job.updates+1 and not counters.read(1), 'wrong final clock')
    return row, counts


def optimizer(job, state):
    # Muon momentum + AdamW m,v are flat float arrays; final float is adam_t.
    path = job.dest/'train/pool'/f"momentum-{job.clocks['game_steps']:09d}.bin"
    expect(state, momentum=str(path))
    require(set(path.parent.glob('momentum-*.bin')) == {path} and 'ema' not in state and
            path.stat().st_size == 4*(3*3775744+1), 'optimizer path or size')
    data = np.fromfile(path, '<f4')
    require(np.isfinite(data).all() and data[-1] == 2*job.updates, 'optimizer values or minibatch count')
    return path


def receipt(job, contract):
    require(__debug__, 'motion checks require assertions')
    base, cfg = initial(job, contract)
    root = job.dest/'train'
    paths = {Path(p+s) for p in (job.initial,job.final) for s in ('','.json')}
    require(set((root/'checkpoints').iterdir()) == paths, 'checkpoint set')
    c = job.clocks
    endpoint = identity(job.final, cfg, c)
    require(base['sha256'] != endpoint['sha256'], 'unchanged endpoint')
    changed = motion(job.initial, job.final)
    status = read(root/'status.json')
    require(canonical(status) == canonical(read(root/'result.json')) and status['matches'] > 0 and
            status['elapsed'] > 0, 'result mismatch')
    expect(status, status='complete', step=c['game_steps'], learner_steps=c['learner_steps'],
           target_steps=c['game_steps'], target_learner_steps=c['learner_steps'], checkpoint=job.final)
    state = read(root/'pool/state.json')
    canonical(state)  # reject non-finite counters outside the replay projection too
    expect(state, global_step=c['padded'], update_index=job.updates, checkpoint=job.final)
    momentum = optimizer(job, state)
    hist = check_pool(job, state['pool'])
    require(not (root/'pool.jsonl').read_bytes() and list(state['ledger']) == [job.initial] and min(hist) > 0,
            'historical pool drift or no exposure')
    member = state['ledger'][job.initial]
    games = member['games']
    lines = (root/'metrics.jsonl').read_bytes().splitlines()
    row, counts = clocks(job, lines)
    packed = packing.replay(job.dest/'packing.bin', job.updates, [json.loads(line) for line in lines])
    expect(state['counts'], **{k:counts[k] for k in ('learner_steps','game_steps','opponent_game_decisions',
                                                    'matches','map_matches')})
    live = [counts[k] for k in ('delays','flags','writers')]
    require(deals.enriched(state['counts'], live) == counts and status['matches'] == counts['matches']
            and [b['games'] for b in row['pool']['banks']] == hist, 'final counters or bank totals')
    actual = [(b['hist_n'], b['hist_wins'], b['hist_draws']) for b in state['pool']['banks']]
    require(all(all(map(integer, triple)) for triple in actual) and actual == credit(row['pool'], hist),
            'bank outcome totals')
    expected = dict(zip(('games','wins','draws'), map(sum, zip(*actual)), strict=True))
    require(canonical(member) == canonical(dict(expected, name='self@0', step=0, learner_steps=0)),
            'historical ledger')
    with (job.dest/'deals.bin').open('rb') as trace, (job.dest/'counts.jsonl').open('rb') as counters:
        exposure = deals.replay(job.arm, job.seed, cfg['training_maps'], job.updates, trace, counters, hist, games)
    witness = dict(loads=[job.initial]*2, updates=job.updates, exposure=exposure)
    require((job.dest/'witness.json').read_bytes() == canonical(witness), 'witness drift')
    files = ['train.log','packing.bin','deals.bin','counts.jsonl','witness.json','train/status.json','train/result.json',
             'train/config.json','train/pool/state.json','train/metrics.jsonl','train/pool.jsonl','train/style.bin',
             str(momentum.relative_to(job.dest))]
    outputs = {f:digest(job.dest/f) for f in files}
    require(packed['trace_sha256'] == outputs['packing.bin'], 'packing trace changed')
    require(header(job.dest/'train.log', job.geometry) == outputs['train.log'], 'log changed')
    return dict(contract_sha256=mx.checksum(contract), arm=job.arm, seed=job.seed, updates=job.updates,
                path=job.final, initial=base, endpoint=endpoint, outputs=outputs, clocks=c, optimizer_steps=2*job.updates,
                matches=counts['matches'], learner_terminals=counts['learner_terminals'], bank_games=hist,
                self_matches=counts['matches']-games, elapsed=status['elapsed'], training_elapsed=row['elapsed'],
                training_learner_sps=c['learner_steps']/row['elapsed'], motion=changed, packing=packed,
                overflow=row['set_overflow_total'])
