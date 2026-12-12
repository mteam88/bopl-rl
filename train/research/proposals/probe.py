"""Development-only, single CPU. Run via run.sh; see PROTOCOL.md before interpreting."""
import argparse
import ctypes as C
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / d) for d in ('eval', 'league', 'native/tools')]
import games  # noqa: E402
import map_catalogue  # noqa: E402
import registry  # noqa: E402
from environment import Environment, LIB  # noqa: E402
from native_policy import load, writer_ablation  # noqa: E402
from search_policy import Handle  # noqa: E402

BASE = 81267000
MIX = ROOT / 'native/data/lineups-human-mix.txt'
WEIGHTS = ROOT / 'native/artifacts/rl/v5_h512_142b/v5-142b-ema.bin'
METHODS = {'raw': slice(0, 1), 'iid4': slice(0, 4), 'top4': slice(4, 8),
           'diverse4': slice(20, 24), 'top16': slice(4, 20)}
STRATA = ('all', 'any', 'multi')
LIB.proposal_probe.argtypes = [C.c_void_p, C.c_int, np.ctypeslib.ndpointer(np.float32, shape=(2, 3), flags='C'),
                               C.c_uint64, np.ctypeslib.ndpointer(np.int32, shape=(28, 4), flags='C')]
LIB.proposal_probe.restype = C.c_int


def fixtures():
    kits = [[int(x) for x in row.split(',')] for line in MIX.read_text().splitlines()
            if (row := line.partition('#')[0].strip())]
    rng = np.random.default_rng([BASE, 101])
    maps = rng.permutation(map_catalogue.parse_map_ids('all-124'))[:32]
    mirror = iter(rng.permutation(kits)[:16])
    pool = [i for i in range(1, 39) if i not in (12, 15)]
    for i, level in enumerate(maps):
        lineup = rng.choice(pool, 6).tolist() if i % 2 else rng.permutation(next(mirror)).tolist() * 2
        yield dict(seed=BASE+i, level=int(level), track='any3' if i % 2 else 'mirror', lineup=lineup)


def summarize_root(proposals, counts):
    # Each row: aim, button combo (jump + three slot bits), hold, activated slot bits.
    _, base_btn, _, background = proposals[24]
    counts['no_baseline'] += int(base_btn < 0)
    counts['baseline_activation'] += int(bool(background))
    counts['unrequested_roots'] += int(any(act & ~(btn >> 1) for _, btn, _, act in proposals if btn >= 0))
    counts['legal_proposals'] += 24  # IID (includes raw) + native 16 (includes top4) + diverse4
    executable = 0
    if base_btn >= 0:
        for _, btn, _, act in proposals[25:]:
            if btn >= 0:
                counts['reference_taps'] += 1
                executable |= (btn >> 1) & act & ~background
    size = executable.bit_count()
    counts[f'executable_{size}'] += 1
    for subset in STRATA[:min(size, 2)+1]:
        counts[f'{subset}.roots'] += 1
        counts[f'{subset}.slots'] += size
        for name, rows in METHODS.items():
            prefix = f'{subset}.{name}.'
            buttons = {row[1] for row in proposals[rows]}
            counts[prefix+'buttons'] += len(buttons)
            counts[prefix+'groups'] += len({b >> 1 for b in buttons})
            covered = 0
            for _, btn, _, act in proposals[rows]:
                covered |= (btn >> 1) & act & executable
            counts[prefix+'covered'] += covered.bit_count()
            counts[prefix+'miss'] += int(covered == 0)
            counts[prefix+'two'] += int(covered.bit_count() >= 2)


def play(policy, ablate, seed, level, lineup, track, probe=True, smoke=False):
    fixture = dict(fixed=[2, 4, 14], pool=[], lineups=[lineup], no_dup=False, mirror_share=0.)
    phases = np.random.default_rng([seed, 102]).integers(12, size=2).tolist()
    counts = Counter()
    history = hashlib.sha256()
    with Environment(seed=seed, map_id=level, delay=0, limit=10800, loadouts=fixture) as env:
        assert env.loadouts[0]+env.loadouts[1] == lineup
        for side in range(2):
            env.set_actflags(side, policy.actflags)
            env.set_layout(side, 4, ablate=ablate)
        handle = Handle(env, policy, rollouts=1)
        try:
            handle.configure(k=1, n=1, depth=1)
            handle.reset((seed << 32) | 103)
            decision = 0
            while not env.ended and (not smoke or decision < 128):
                actions = np.asarray([handle.act(0), handle.act(1)], dtype=np.float32)
                history.update(actions)
                predicted = {}
                for side, phase in enumerate(phases):
                    if not probe or decision % 12 != phase:
                        continue
                    proposals = np.empty((28, 4), dtype=np.int32)
                    stream = (seed << 32) | (decision << 8) | (104+side)
                    rc = LIB.proposal_probe(handle.ptr, side, actions, stream, proposals)
                    if rc:
                        raise RuntimeError((seed, decision, side, rc))
                    predicted[side] = proposals[0, 3]
                    summarize_root(proposals.tolist(), counts)
                env.step(actions)
                history.update(env.telemetry)
                if smoke:
                    history.update(env.rows.tobytes())
                    history.update(env.mask.tobytes())
                for side, activation in predicted.items():
                    actual = sum(1 << j for j, delta in enumerate(env.telemetry[side, :3]) if delta > 0)
                    assert actual == activation, (seed, decision, side, actual, activation)
                decision += 1
            assert handle.counters()['forward_rows'] == decision * 2
            assert decision <= 2700
            return dict(seed=seed, level=level, track=track, lineup=lineup, phases=phases,
                        decisions=decision, ticks=env.state.header.episode_ticks, overflow=env.observation_overflow,
                        history=history.hexdigest(), counts=dict(counts))
        finally:
            handle.close()


def report(records):
    rng = np.random.default_rng([BASE, 106])
    # Each row of multiplicities selects whole games including both seats, using
    # the same draw for every method and preserving the size of each track.
    weights = np.zeros((5000, len(records)), dtype=np.int32)
    for track in ('mirror', 'any3'):
        ids = [i for i, row in enumerate(records) if row['track'] == track]
        weights[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), size=len(weights))

    def column(key):
        return np.array([row['counts'].get(key, 0) for row in records], dtype=np.int64)

    def interval(num, den):
        d = weights @ den
        valid = d > 0
        if not valid.any():
            return None
        samples = (weights @ num)[valid]/d[valid]
        return dict(rate=float(num.sum()/den.sum()), ci95=np.quantile(samples, [.025, .975]).tolist(),
                    valid=int(valid.sum()), numerator=int(num.sum()), denominator=int(den.sum()))

    metrics = {}
    for subset in STRATA:
        roots = column(subset+'.roots')
        slots = column(subset+'.slots')
        stats = dict(games=int((roots > 0).sum()), roots=int(roots.sum()), slots=int(slots.sum()))
        for name in METHODS:
            prefix = f'{subset}.{name}.'
            stats[name] = {k: interval(column(prefix+k), slots if k == 'covered' else roots)
                           for k in ('buttons', 'groups', 'covered', 'miss', 'two')}
        stats['paired_diverse_minus_top_two'] = interval(column(subset+'.diverse4.two')-column(subset+'.top4.two'), roots)
        metrics[subset] = stats
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='new output JSON')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('refusing to overwrite a previous run')
    files = [HERE/name for name in ('PROTOCOL.md', 'probe.c', 'probe.py', 'run.sh')]
    files += [ROOT/name for name in ('train/bopl_search.h', 'train/eval_binding.c', 'train/bopl_puffer.h',
                                     'train/policy_eval.c', 'sim/abi/bopl_rl.c', 'eval/search_policy.py')]
    files += [MIX, WEIGHTS, Path(str(WEIGHTS)+'.json'), registry.SIM]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert hashes[str(WEIGHTS.relative_to(ROOT))] == 'b6b0a6a1cec4583362f06882bb050e659df44fb906c8c564279be111e09c2e1e'
    with tempfile.TemporaryDirectory(prefix='proposal-probe-') as workspace:
        games.configure(workspace)
        policy, _ = load(WEIGHTS)
        ablate = writer_ablation(policy)
        smoke = dict(seed=BASE-1, level=3, track='smoke', lineup=[20, 19, 11, 2, 4, 14], smoke=True)
        check = play(policy, ablate, **smoke)
        assert check['counts']['all.roots'] and check['history'] == play(policy, ablate, **smoke, probe=False)['history']
        print('Smoke normal/probed histories match:', check['history'], flush=True)
        records = []
        for fixture in fixtures():
            records.append(play(policy, ablate, **fixture))
            print(f"Game {len(records)}/32: {records[-1]['ticks']} ticks", flush=True)
    metrics = report(records)
    result = dict(sha256=hashes, numpy=np.__version__, delay=0, actflags=policy.actflags,
                  writer_ablation=ablate, smoke_history=check['history'], records=records, metrics=metrics)
    with args.out.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    print('Paired difference:', metrics['multi']['paired_diverse_minus_top_two'])


if __name__ == '__main__':
    main()
