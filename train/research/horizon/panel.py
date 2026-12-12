"""Frozen H01 development screen. No checkpoint selection. See PROTOCOL.md."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import NormalDist
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
A = ROOT / 'native/artifacts/rl'
sys.path.insert(0, str(ROOT / 'eval'))
import gpu_eval as gpu

SEEDS = (12631, 12632)
ARMS = ('legacy', 'direct', 'long', 'directlong')
OPP = {'k2': A / 'benchmarks/k2-s912/policy-1333395456.bin',
       'r2': A / 'benchmarks/R2-s7211/policy-666697728.bin',
       'p1': A / 'v5_h512_p1/run/checkpoints/policy-1333395456-ema.bin'}
TRACKS = ('random', 'mirror')
STEPS = 983040000
PAIRS = 496
KITS = ROOT / 'native/data/lineups-human-mix.txt'
TRAIN = set(gpu.map_catalogue.parse_map_ids('training-111'))
COEFS = {'direct': [-.5, .5, -.5, .5], 'long': [-.5, -.5, .5, .5],
         'interaction': [1, -1, -1, 1]}
Z = NormalDist().inv_cdf(1 - .05 / (2 * len(COEFS)))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def identify(path):
    info = path.with_suffix('.bin.json')
    weights = sha(path)
    require(read(info)['weights_sha256'] == weights, f'wrong weights: {path}')
    return [weights, sha(info)]


def cells():
    for i, seed in enumerate(SEEDS):
        for j, opp in enumerate(OPP):
            for k, track in enumerate(TRACKS):
                yield seed, opp, track, 68100000 + 1000 * (6*i + 2*j + k)


def settings(track, base):
    # All scenarios occupy independent slots: no reassigning random streams
    # based on which game ended first. Both seats are evaluated at zero delay.
    kw = dict(pairs=PAIRS, seed_base=base, n_slots=2*PAIRS, n_threads=10,
              max_ticks=10800, maps=list(range(124)), swap_kits=True,
              use_bf16=False, delay_a=0, delay_b=0, temp_a=[1.]*3, temp_b=[1.]*3)
    if track == 'mirror':
        pool = [list(map(int, kit.split(','))) for line in KITS.read_text().splitlines()
                if (kit := line.partition('#')[0].strip())]
        require(all(len(x) == 3 and set(x) <= set(gpu.POOL_ANY3) for x in pool), 'invalid kits')
        rng = np.random.default_rng(base ^ 0x483031)
        draws = rng.choice(len(pool), PAIRS)
        mirror = [rng.permutation(pool[i]).tolist() for i in draws]
        kw.update(a_kits=mirror, b_kits=mirror)
    return kw


def schedule(kw):
    return gpu.build_schedule(**{k: v for k, v in kw.items() if k not in
                                 ('n_slots', 'n_threads', 'use_bf16', 'temp_a', 'temp_b', 'device')})[0]


def freeze():
    files = [A / 'libbopl_gpu_eval.so', A / 'libbopl_sim.so', KITS, ROOT / 'native/fixtures/movement.rep']
    files += [ROOT / 'eval' / x for x in ('gpu_eval.py', 'layout.py', 'policy_v4.py',
                                          'map_catalogue.py', 'map_set.py', 'evaluation_protocol.py')]
    return dict(inputs={str(p.relative_to(ROOT)): sha(p) for p in files},
                opponents={k: identify(p) for k, p in OPP.items()},
                torch=str(gpu.torch.__version__), numpy=np.__version__, excluded_maps=sorted(set(range(124))-TRAIN),
                schedules={f'{s}_{o}_{t}_{b}': hashlib.sha256(json.dumps(schedule(settings(t,b)),
                           sort_keys=True).encode()).hexdigest() for s,o,t,b in cells()})


def resume_history(cfg):
    history = cfg.get('resumed', [])
    prev = 0
    for entry in history:
        at = entry['at_learner_steps']
        require(entry['steps'] == STEPS and prev <= at < STEPS and at % 24576 == 0, 'resume budget')
        require(Path(entry['checkpoint']).name == f'policy-{at*4//3:09d}.bin', 'resume checkpoint')
        require(entry['ema'] is True and entry['momentum'] is True and not entry.get('changed'), 'changed resume')
        require(entry['opponents'] == entry['joined'] == entry['left'] == [] and
                entry['bank_groups'] == cfg['selfplay']['bank_groups'], 'resume roster')
        prev = at
    return history


def recipe(cfg, seed, arm):
    # Compare the entire persisted recipe except the manipulated factors and
    # run-specific paths/identities. Validate the *effective* native config too.
    d = json.loads(json.dumps(cfg))
    resume_history(d)
    d.pop('resumed', None)
    env, train = d['native']['env'], d['native']['train']
    flags = 5 if arm.startswith('direct') else 0
    require(gpu.layout.action_flags(d) == gpu.layout.action_flags(env) == flags, 'controls')
    require(d['learner_delay_ticks'] == env['learner_delay'] == 0, 'learner delay')
    require(d['seed'] == train['seed'] == env['seed'] == seed, 'training seed')
    require(d['ema_decay'] == train['ema_decay'] == .9999 and d['learner_steps'] == STEPS, 'budget/EMA')
    require(set(d['training_maps']) == TRAIN and not d['init_weights'] and not d['frozen_opponents'], 'training distribution')
    require(train.pop('gamma') == (.9995 if arm.endswith('long') else .995), 'discount')
    for obj in (d, env):
        for key in ('single_slot_only', 'renewable_hold'):
            obj.pop(key, None)
    for key in ('evaluation_baseline_identity', 'evaluation_baseline', 'weights'):
        d.pop(key, None)
    return d


def checkpoints(root):
    paths, initial_seeds, resumes = {}, set(), {}
    for seed in SEEDS:
        baseline, init = None, None
        for arm in ARMS:
            run = root / f'{arm}_{seed}'
            status = read(run / 'status.json')
            require(status['status'] == 'complete' and status['learner_steps'] == STEPS, str(run))
            raw = run / 'checkpoints' / Path(status['checkpoint']).name
            path = raw.with_name(raw.stem + '-ema.bin')
            meta = read(path.with_suffix('.bin.json'))
            require(meta['learner_steps'] == STEPS and meta['config']['weights'] == 'ema', str(path))
            initial = identify(raw.with_name('policy-000000000.bin'))[0]
            cfg = read(run / 'config.json')
            current = recipe(meta['config'], seed, arm)
            require(current == recipe(cfg, seed, arm) and resume_history(cfg) == resume_history(meta['config']),
                    'sidecar mismatch')
            if cfg.get('resumed'):
                resumes[run.name] = cfg['resumed']
            if baseline is not None:
                require(current == baseline and initial == init, f'unmatched training: {run}')
            baseline, init = current, initial
            paths[seed, arm] = path
        require(init not in initial_seeds, 'duplicate initialization across seeds')
        initial_seeds.add(init)
    return paths, resumes


def validate(rows, kw, specs, direct):
    require(len(rows) == 2 * kw['pairs'], 'partial block')
    for r, task in zip(rows, schedule(kw), strict=True):
        require(all(r[k] == v for k, v in task.items()) and r['seed_base'] == kw['seed_base'], 'scenario mismatch')
        require([r['a'], r['b']] == specs, 'participant mismatch')
        require(0 < r['ticks'] <= kw['max_ticks'] and r['outcome'] in ('a','b','draw'), 'invalid result')
        if direct:
            require(not any(r['behavior'][k] for k in ('chords_a','latched_a','hold_gt0_a')), 'control leak')


def play(stem, paths, kw, direct, fingerprint):
    games, receipt = stem.with_suffix('.jsonl'), stem.with_suffix('.json')
    specs = [str(p.resolve()) for p in paths]
    key = dict(specs=specs, ids=[identify(p) for p in paths], settings=kw, panel=fingerprint)
    if receipt.exists():
        prev = read(receipt)
        require(prev['result']['delay_a'] == prev['result']['delay_b'] == 0, 'cached delay violation')
        require(prev['key'] == key and prev['sha256'] == sha(games), f'stale/corrupt block: {stem}')
    else:
        print('Playing', stem.name, flush=True)
        tmp = games.with_suffix('.partial')
        result = gpu.evaluate_matchup(*specs, games_out=tmp, **kw)
        require(result['delay_a'] == result['delay_b'] == 0, 'delay violation')
        tmp.replace(games)
    rows = [json.loads(line) for line in games.read_text().splitlines()]
    validate(rows, kw, specs, direct)
    if not receipt.exists():
        save(receipt, dict(key=key, sha256=sha(games), result=result))
    return rows


def preflight(a, b, base, device='cuda', pairs=PAIRS):
    # Compare the actual logits entering each sampler (including conditional aim)
    # and the recurrent update, not the frequency of matching random actions.
    from unittest.mock import patch
    torch = gpu.torch
    sample = gpu._sample_categorical
    act = gpu.FastV4Actor.act
    stats = dict(a=identify(a), b=identify(b), seed=base, rows=0, max_abs=0., device=device)

    @torch.inference_mode()
    def check(actor, obs, mask, state, **kwargs):
        raw, hidden = actor.policy.step_raw(obs, state)
        calls = []

        def trace(logits, allowed, temp, gen):
            calls.append((logits, allowed))
            return sample(logits, allowed, temp, gen)

        with patch.object(gpu, '_sample_categorical', trace):
            actions, updated = act(actor, obs, mask, state, **kwargs)
        expected, _ = actor.policy.game_logits(raw, buttons=actions[:, 1])
        buttons, hold, aim = calls
        actual, allowed = [torch.cat(tensors, dim=1) for tensors in zip(aim, buttons, hold)]
        require(torch.equal(allowed, mask != 0), 'sampling masks')
        for got, want in ((actual, expected), (updated, hidden)):
            torch.testing.assert_close(got, want, atol=2e-4, rtol=2e-5)
            stats['max_abs'] = max(stats['max_abs'], (got-want).abs().max().item())
        stats['rows'] += len(obs)
        return actions, updated

    kw = dict(settings('random', base), pairs=pairs, n_slots=2*pairs, max_ticks=256, device=device)
    with patch.object(gpu.FastV4Actor, 'act', check):
        result = gpu.evaluate_matchup(str(a), str(b), **kw)
    require(result['delay_a'] == result['delay_b'] == 0 and stats['rows'] >= 8*pairs, 'preflight incomplete')
    print('Preflight', a.parent.parent.name, b.name, stats['rows'], stats['max_abs'], flush=True)
    return stats


def outcomes(rows):
    scores = np.array([{'a': 1., 'draw': .5, 'b': 0.}[r['outcome']] for r in rows])
    sd = np.array([r['ticks'] >= gpu.SUDDEN_TICK for r in rows])
    return np.stack([scores, sd, np.where(sd, .5, scores)], axis=-1)


def summary(rows):
    score, sd, adjusted = outcomes(rows).mean(axis=0)
    return dict(games=len(rows), wins=sum(r['outcome']=='a' for r in rows),
                losses=sum(r['outcome']=='b' for r in rows), draws=sum(r['outcome']=='draw' for r in rows),
                timeouts=sum(r['draw_kind']=='timeout' for r in rows), score=score, sd=sd,
                sd_draw=adjusted, median_ticks=float(np.median([r['ticks'] for r in rows])),
                self_or_environment_losses=sum(r['outcome']=='b' and bool(r['deaths'][0]['self'] or
                                                r['deaths'][0]['environment']) for r in rows))


def effect(delta):
    # [training seed, opponent, kit track, scenario pair, measure].
    score = delta[..., 0]
    n = score.shape[-1]
    mu, sd, adjusted = delta.mean(axis=(0,1,2,3))
    se = np.sqrt(score.var(axis=-1, ddof=1).sum()/n) / np.prod(score.shape[:-1])
    return dict(delta=mu, simultaneous_ci=[mu-Z*se, mu+Z*se], se=se,
                seed_delta=score.mean(axis=(1,2,3)).tolist(), track_delta=score.mean(axis=(0,1,3)).tolist(),
                opponent_delta=score.mean(axis=(0,2,3)).tolist(), sd_delta=sd, sd_draw_delta=adjusted)


def analyze(matrix):
    # Matrix shape: [arm, seed, opponent, track, pair, measure].
    results = {}
    for name, weights in COEFS.items():
        e = effect(np.tensordot(weights, matrix, axes=1))
        if name != 'interaction':
            i = ARMS.index(name)
            simple = [(matrix[i]-matrix[0])[...,0].mean(), (matrix[3]-matrix[3-i])[...,0].mean()]
            gates = dict(effect=e['delta'] >= .02, interval=e['simultaneous_ci'][0] > 0,
                         seeds=min(e['seed_delta']) > 0, tracks=min(e['track_delta']) >= -.03,
                         sd=e['sd_delta'] <= .05, adjusted=e['sd_draw_delta'] >= 0,
                         no_reversal=min(simple) >= 0)
            e.update(simple=simple, gates={k: bool(v) for k,v in gates.items()}, replicate=all(gates.values()))
        results[name] = e
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    out = root / 'panel'
    out.mkdir(exist_ok=True)
    os.environ.update(BOPL_RL_BACKEND='rust', BOPL_RL_FORM_BODY='1', BOPL_RL_GAME=str(A/'libbopl_sim.so'),
                      BOPL_GPU_EVAL_LIB=str(A/'libbopl_gpu_eval.so'), BOPL_RL_BOOTSTRAP=str(ROOT/'native/fixtures/movement.rep'))
    lock = HERE / 'frozen.json'
    require(freeze() == read(lock), 'panel inputs changed')
    paths, resumes = checkpoints(root)
    if (root / 'PAUSE').exists():
        return
    # Exercise real matched-width observations with independent, non-scoring seeds.
    # The comparison runs here, after training, never alongside a learner.
    checks = []
    for i, (name, anchor) in enumerate(OPP.items()):
        arm = 'legacy' if i == 0 else 'direct'
        checks.append(preflight(paths[SEEDS[0],arm], anchor, 78200000 + 1000*i))
    save(out / 'preflight.json', checks)
    fingerprint = [sha(lock), sha(Path(__file__))]
    matrix = np.empty((len(ARMS),len(SEEDS),len(OPP),len(TRACKS),PAIRS,3))
    blocks, arms = {}, {}
    for a, arm in enumerate(ARMS):
        all_rows = []
        for seed, opp, track, base in cells():
            if (root / 'PAUSE').exists():
                return
            stem = f'{arm}_{seed}_{opp}_{track}'
            rows = play(out/stem, [paths[seed,arm], OPP[opp]], settings(track,base),
                        arm.startswith('direct'), fingerprint)
            matrix[a,SEEDS.index(seed),list(OPP).index(opp),TRACKS.index(track)] = outcomes(rows).reshape(PAIRS,2,3).mean(axis=1)
            blocks[stem] = summary(rows)
            all_rows.extend(rows)
        arms[arm] = dict(overall=summary(all_rows), excluded_maps=summary([r for r in all_rows if r['map'] not in TRAIN]))
    save(out/'summary.json', dict(arms=arms, blocks=blocks, contrasts=analyze(matrix), panel=fingerprint,
         seeds=SEEDS, resumes=resumes, tracks=TRACKS, opponents=list(OPP), pairs_per_block=PAIRS,
         inference='Conditional on trained policies; only two training seeds. Development only.'))
    print(out/'summary.json')


if __name__ == '__main__':
    main()
