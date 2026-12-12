"""Score fresh direct, slot-only and legacy generalists on matched scenarios."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'eval'))
import gpu_eval as gpu

FLAGS = {'direct': 5, 'slot': 1, 'legacy': 0}
BENCH = ('k2', 'r2')
EVASIVE = 'evasive-v2-easy'
MIRROR = list(map(list, itertools.permutations([16, 28, 14])))


def checkpoint(root, name, seed):
    if name in BENCH or name == EVASIVE:
        return name
    run = root / f'{name}_{seed}'
    status = json.loads((run / 'status.json').read_text())
    assert status['status'] == 'complete'
    path = run / 'checkpoints' / Path(status['checkpoint']).name
    cfg = json.loads(path.with_suffix('.bin.json').read_text())['config']
    assert gpu.layout.action_flags(cfg) == FLAGS[name] and cfg['learner_delay_ticks'] == 0
    return str(path.resolve())


def check_training(root, seed):
    initial, budgets, rewards = set(), set(), set()
    for name in FLAGS:
        path = Path(checkpoint(root, name, seed))
        initial.add(hashlib.sha256(path.with_name('policy-000000000.bin').read_bytes()).digest())
        meta = json.loads(path.with_suffix('.bin.json').read_text())
        cfg = meta['config']
        assert cfg['seed'] == seed
        budgets.add(meta['learner_steps'])
        rewards.add((json.dumps(cfg['reward'], sort_keys=True), cfg['style']['sha256']))
    assert len(initial) == len(budgets) == len(rewards) == 1, 'unmatched training arms'


def match(root, seed, a, b, base, pairs, mirror=False):
    stem = root / f'{a}_vs_{b}_{seed}{"_mirror" if mirror else ""}'
    games = stem.with_suffix('.jsonl')
    record = stem.with_suffix('.json')
    settings = dict(pairs=pairs, seed_base=base, n_threads=10, n_slots=512,
                    use_bf16=False, delay_a=0, delay_b=0)
    if mirror:
        settings.update(a_kits=MIRROR, b_kits=MIRROR)
    specs = [checkpoint(root, name, seed) for name in (a, b)]
    if record.exists():
        old = json.loads(record.read_text())
        assert old['settings'] == settings and old['specs'] == specs
    else:
        print('Playing', stem.name, flush=True)
        result = gpu.evaluate_matchup(*specs, **settings, games_out=games)
        record.write_text(json.dumps(dict(specs=specs, settings=settings, result=result), indent=2))
        print(result['score'], result['sd_rate'], flush=True)
    rows = [json.loads(line) for line in games.read_text().splitlines()]
    assert len(rows) == 2 * pairs
    for left, right in zip(rows[::2], rows[1::2]):
        assert (left['side'], right['side']) == (0, 1)
        assert left['seed'] == right['seed'] and left['map'] == right['map']
        if b != EVASIVE:
            assert left['kits'] == right['kits']
    for r in rows:
        for seat, arm in zip('ab', (a, b)):
            stats = r['behavior']
            if arm in ('direct', 'slot'):
                assert not stats['chords_' + seat]
            if arm == 'direct':
                assert not stats['hold_gt0_' + seat] and not stats['latched_' + seat]
    return rows


def summarize(rows):
    result = gpu.summarize_rows(rows)
    result['sd_outcomes'] = {outcome: sum(r['outcome'] == outcome and r['ticks'] >= gpu.SUDDEN_TICK for r in rows)
                             for outcome in ('a', 'b', 'draw')}
    training_maps = set(gpu.map_catalogue.parse_map_ids('training-111'))
    unseen = [r for r in rows if r['map'] not in training_maps]
    if unseen:
        stats = gpu.summarize_rows(unseen)
        result['heldout_maps'] = {k: stats[k] for k in ('games', 'wins', 'losses', 'draws', 'score', 'ci')}
    result['decisions'] = sum(r['behavior']['decisions'] for r in rows)
    for i, seat in enumerate('ab'):
        for key in ('chords', 'starts', 'four_plus', 'latched'):
            result[f'{key}_{seat}'] = sum(r['behavior'][f'{key}_{seat}'] for r in rows)
        result[f'pre_sd_credited_{seat}'] = sum(r['pre_sd_credited'][i] for r in rows)
        for cause in ('environment', 'self'):
            result[f'{cause}_losses_{seat}'] = sum(
                r['outcome'] == 'ba'[i] and r['deaths'][i][cause] > 0 for r in rows)
        result[f'env_or_self_losses_{seat}'] = sum(
            r['outcome'] == 'ba'[i] and bool(r['deaths'][i]['environment'] or r['deaths'][i]['self'])
            for r in rows)
    return result


def diff(a, b):
    def points(rows):
        return np.array([{'a': 1., 'draw': .5, 'b': 0.}[r['outcome']] for r in rows])
    for x, y in zip(a, b, strict=True):
        assert all(x[k] == y[k] for k in ('seed', 'map', 'side', 'kits', 'b'))
    d = (points(a) - points(b)).reshape(-1, 2).mean(axis=1)
    margin = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    return dict(delta=d.mean(), ci=[d.mean() - margin, d.mean() + margin])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('seeds', type=int, nargs='+')
    parser.add_argument('--base', type=int, default=2000000)
    args = parser.parse_args()
    os.environ.setdefault('BOPL_QUIET_OVERFLOW', '1')
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('each training seed must occur once')
    rows = {}
    for seed in args.seeds:
        check_training(args.root, seed)
        base = args.base + 10000 * seed
        for a, b in [('direct', 'legacy'), ('direct', 'slot'), ('slot', 'legacy')]:
            rows.setdefault(f'{a}-{b}', []).extend(match(args.root, seed, a, b, base, 1000))
        for i, b in enumerate(BENCH, 1):
            for a in FLAGS:
                rows.setdefault(f'{a}-bench', []).extend(match(args.root, seed, a, b, base + i*1000, 500))
        for a in FLAGS:
            rows.setdefault(f'{a}-evasive', []).extend(match(args.root, seed, a, EVASIVE, base + 4000, 500))
        rows.setdefault('mirror', []).extend(match(args.root, seed, 'direct', 'legacy', base + 3000, 504, True))
    summary = {name: summarize(group) for name, group in rows.items()}
    for group in ('bench', 'evasive'):
        for b in ('legacy', 'slot'):
            summary[f'{group}_delta_vs_{b}'] = diff(rows[f'direct-{group}'], rows[f'{b}-{group}'])
    out = args.root / ('summary_' + '_'.join(map(str, args.seeds)) + '.json')
    out.write_text(json.dumps(summary, indent=2))
    print(out)


if __name__ == '__main__':
    main()
