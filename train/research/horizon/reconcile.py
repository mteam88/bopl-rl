"""Read-only H01 structural checks. Never a permission to resume an active job.

Run from repo root via the training venv with CUDA_VISIBLE_DEVICES=''. If a
save overlaps inspection, retry once it finishes. A clean result cannot detect
arbitrary same-size corruption of files that the trainer never checksums.
"""
import hashlib
import json
import math
from pathlib import Path
import subprocess

import panel as p
from panel import read, require, sha

D = p.A/'horizon01'
BATCH = 24576
RUNG = 245760000
SIZE = 15102976
PINS = {'panel.py': '6d8d84fcea420115e2e7fe72fa7b0a103c8bbef0eceb14669d030c677f62f871',
        'PROTOCOL.md': '8cf70dd4da9cb5bf9262c2c678bfd30980993fbf2978dfff2033dd3af5a2a787',
        'frozen.json': 'c18cc304b384697f37384a58d1c1117ed01ae405054fd81677aca3fe4eb0fa50'}


def recipe(cfg, seed, arm):
    d = p.recipe(cfg, seed, arm)
    for obj in (d, d['selfplay'], d['native'], d['native']['env'], d['native']['train']):
        require(obj['seed'] == seed, 'seed drift')
        obj['seed'] = p.SEEDS[0]
    # Normalized config from first legacy arm before H01 scoring.
    require(hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest() ==
            'c2e5aaae135fe1c5a97fa2545cdfa096df8d8f44c49235a9263b8cf4c16bd107', 'recipe drift')


def path_check(path, size):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size == size, f'bad file: {path}')


def clocks(update, learner, step, native):
    require(0 <= learner <= p.STEPS and learner == BATCH*update and
            4*learner == 3*step and 7*learner == 3*native, 'step clocks')


def metric_clocks(stream, step, resumes):
    # native_metrics.update logs the process-local epoch, unlike the three
    # cumulative step counters and pool/state.json's cumulative update_index.
    # Only a validated resume can reset it. The checkpoint row itself still
    # belongs to the previous process; train.py logs each process's first update.
    starts = iter(dict.fromkeys(x['at_learner_steps'] for x in resumes))
    boundary = next(starts, None)
    offset, last, metric = 0, 0, None
    for line in stream:
        require(line.endswith(b'\n'), 'partial metrics row')
        row = json.loads(line)
        learner, local = row['learner_steps'], row['update']
        require(learner > last, 'nonmonotone metrics')
        require(type(local) is int and local > 0, 'invalid metric update')
        if boundary is not None and learner > boundary:
            require(local == 1, 'missing first resumed update')
            offset = boundary // BATCH
            boundary = next(starts, None)
        clocks(offset + local, learner, row['step'], row['native_agent_steps'])
        if learner == step:
            metric = row
        last = learner
    return metric, last


def policies(run, state, seed, arm, resumes):
    folder = run/'checkpoints'
    step = state['counts']['game_steps']
    require(Path(state['checkpoint']) == folder/f'policy-{step:09d}.bin', 'resume target')
    members = set()
    initial = None
    for raw in sorted(folder.glob('policy-*.bin')):
        if raw.stem.endswith('-ema'):
            continue
        at = int(raw.stem.split('-')[1])
        require(at <= step and at % 32768 == 0 and raw.name == f'policy-{at:09d}.bin', f'orphan: {raw}')
        for ema in (False, True):
            path = raw.with_name(raw.stem+'-ema.bin') if ema else raw
            info = path.with_suffix('.bin.json')
            path_check(path, SIZE)
            members.update([path, info])
            meta = read(info)
            cfg = meta['config']
            require(meta['step'] == at and meta['learner_steps'] == at*3//4 and
                    meta['step_unit'] == 'physical_player_decisions' and
                    cfg.get('weights') == ('ema' if ema else None), f'sidecar: {path}')
            recipe(cfg, seed, arm)
            hist = p.resume_history(cfg)
            require(hist == resumes[:len(hist)] and all(x['at_learner_steps'] <= at*3//4 for x in hist)
                    and all(x['at_learner_steps'] >= at*3//4 for x in resumes[len(hist):]), 'resume divergence')
            digest = p.identify(path)[0]
            if at == 0 and not ema:
                initial = digest
    require(members == set(folder.glob('policy-*')), 'orphan sidecar/EMA/temp')
    for n in {step, *range(0, step+1, RUNG*4//3), *(x['at_learner_steps']*4//3 for x in resumes)}:
        require(folder/f'policy-{n:09d}.bin' in members, f'missing rung: {n}')
    return initial


def pool_check(run, state):
    pool = state['pool']
    folder = run/'pool'
    step = state['counts']['game_steps']
    for key, size in [('momentum', 3*SIZE+4), ('ema', 2*SIZE)]:
        path = folder/f'{key}-{step:09d}.bin'
        require(Path(state[key]) == path and list(folder.glob(key+'-*.bin')) == [path], f'{key} generation')
        path_check(path, size)
    require(Path(pool['pool_dir']) == folder and pool['num_banks'] == len(pool['banks']) == 4, 'banks')
    refs = {Path(x['path']) for x in pool['pool']}
    require(0 < len(refs) == len(pool['pool']) <= 16, 'invalid pool')
    for bank in pool['banks']:
        refs.add(Path(bank['cur_opp_path']))
        if bank['pending_opp_path']:
            refs.add(Path(bank['pending_opp_path']))
    for path in refs:
        if path != run/'checkpoints/policy-000000000.bin':
            n = int(path.stem)
            require(path == folder/f'{n:016d}.bin' and 0 < n <= pool['last_snapshot_step'] <= state['global_step']
                    and n % 57344 == 0, f'bad snapshot: {path}')
        path_check(path, SIZE)
    # Unreferenced numeric files accumulate normally between saves. Unlike
    # policy-*.bin they are not adopted by the resume checkpoint scan.
    return sorted(int(x.stem) for x in folder.glob('*.bin') if x.stem.isdigit() and x not in refs)


def roster_check(roster, names, metric):
    require([x['name'] for x in roster['entries']] == names, 'scripted roster changed')
    for entry in roster['entries']:
        require(math.isfinite(entry['elo']) and min(entry['wins'],entry['draws']) >= 0 and
                entry['wins'] + entry['draws'] <= entry['games'], 'scripted totals')
        if metric:
            m = metric['scripted'][entry['name']]
            require(metric['scripted_share'] == roster['share'] and all(entry[k] == m[k] for k in
                    ('games','wins','draws','elo')), 'stale roster')


def inspect(run, seed, arm):
    statefile = run/'pool/state.json'
    stamp = sha(statefile)
    state, cfg = read(statefile), read(run/'config.json')
    recipe(cfg, seed, arm)
    resumes = p.resume_history(cfg)
    counts = state['counts']
    step = counts['learner_steps']
    clocks(state['update_index'], step, counts['game_steps'], state['global_step'])
    initial = policies(run, state, seed, arm, resumes)
    extra = pool_check(run, state)
    metric, last = None, 0
    metrics = run/'metrics.jsonl'
    if metrics.exists():
        with metrics.open('rb') as stream:
            metric, last = metric_clocks(stream, step, resumes)
    require(step % RUNG != 0 or step == 0 or metric is not None, 'missing checkpoint metrics')
    roster_check(read(run/'pool/roster.json'), cfg['scripted_roster'], metric)
    status = read(run/'status.json')
    if status['status'] in ('complete', 'stopped'):
        require(status['learner_steps'] == step and status['checkpoint'] == state['checkpoint'] and
                (status['status'] != 'complete' or step == p.STEPS), 'status/state mismatch')
    require(stamp == sha(statefile), 'save changed during inspection')
    return dict(arm=run.name, status=status['status'], committed=step, last_metric=last, initial=initial,
                roster_metric_checked=metric is not None, resumes=len(resumes), unused_snapshots=len(extra),
                snapshots_ahead=sum(x > state['global_step'] for x in extra))


def main():
    for name, digest in PINS.items():
        require(sha(p.HERE/name) == digest, name)
    require(sha(D/'train.sha256') == '4b37742a3c21ad80e853945314d53786b005fab6e185bc00a1c0c1d877d00ee8', 'manifest')
    subprocess.run(['sha256sum','--quiet','-c',D/'train.sha256'], cwd=p.ROOT, check=True)
    require(p.freeze() == read(p.HERE/'frozen.json'), 'panel drift')
    seen = {}
    for seed in p.SEEDS:
        for arm in p.ARMS:
            run = D/f'{arm}_{seed}'
            if not run.exists() and not run.with_suffix('.log').exists():
                continue
            row = inspect(run, seed, arm)
            require(seen.setdefault(seed, row['initial']) == row['initial'], 'unmatched initialization')
            require(len(set(seen.values())) == len(seen), 'duplicated seed')
            print(json.dumps(row))
    require(seen, 'no arms')
    print('Read-only checks passed. Not a liveness check or restart authorization.')


if __name__ == '__main__':
    main()
