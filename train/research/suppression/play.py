"""S01: compare raw, no ability buttons, and ability buttons only after 6960."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / d) for d in ('eval', 'league', 'native/tools')]
import games
import registry
from environment import Environment
from native_policy import load, writer_ablation
from search_policy import Handle

BASE = 81347000
SD = 6960
MIX = ROOT / 'native/data/lineups-human-mix.txt'
MODEL = ROOT / 'native/artifacts/rl/v5_h512_142b/v5-142b-ema.bin'


def fixtures():
    rng = np.random.default_rng(BASE)
    pool = [x for x in range(1, 39) if x not in (12, 15)]
    kits = [[int(x) for x in row.split(',')] for line in MIX.read_text().splitlines()
            if (row := line.partition('#')[0].strip())]
    for level in range(124):
        seed = BASE + 2*level
        yield dict(level=level, seed=seed, track='any3', kits=rng.choice(pool, 6).tolist())
        mirror = rng.permutation(kits[rng.integers(len(kits))]).tolist()
        yield dict(level=level, seed=seed+1, track='mirror', kits=mirror*2)


def play(policy, task, arm, side=None):
    seed = task['seed']
    fixture = dict(fixed=[2, 4, 14], pool=[], lineups=[task['kits']], no_dup=False, mirror_share=0.)
    with Environment(seed=seed, map_id=task['level'], delay=0, limit=10800, loadouts=fixture) as env:
        assert env.loadouts[0]+env.loadouts[1] == task['kits']
        for p in range(2):
            env.set_actflags(p, policy.actflags)
            env.set_layout(p, 4, ablate=writer_ablation(policy))
        handle = Handle(env, policy, rollouts=1)
        try:
            handle.configure(k=1, n=1, depth=1)
            handle.reset((seed << 32) | 105)
            events = np.zeros_like(env.telemetry, dtype=np.float64)
            history = hashlib.sha256()
            first = [None, None]
            decision = blocked = 0
            prefix = None
            while not env.ended:
                tick = env.state.header.episode_ticks
                assert tick == 4*decision < 10800
                if tick == SD:
                    prefix = history.hexdigest()
                actions = np.asarray([handle.act(0), handle.act(1)], dtype=np.float32)
                for i in (0, 1):
                    aim, buttons, hold = map(int, actions[i])
                    if buttons & 14:
                        if first[i] is None:
                            first[i] = [tick, history.hexdigest()]
                        if side == i and (arm == 'off' or tick < SD):
                            blocked += 1
                            buttons &= 1
                            actions[i, 1] = buttons
                    assert env.mask[i, aim] and env.mask[i, 256+buttons] and env.mask[i, 272+hold]
                env.step(actions)
                events += env.telemetry
                history.update(actions)
                history.update(env.telemetry)
                decision += 1
            state = env.state
            flags = state.header.flags
            assert not flags & 8 and handle.counters()['forward_rows'] == decision*2
            wins = [i for i in range(2) if state.players[i].flags & 2]
            winner = wins[0] if not flags & 2 and len(wins) == 1 else None
            assert decision == (state.header.episode_ticks+3)//4
            return dict(arm=arm, side=side, winner=winner, flags=flags, ticks=state.header.episode_ticks,
                        events=events[:, :9].astype(int).tolist(), overflow=env.observation_overflow,
                        history=history.hexdigest(), prefix=prefix or history.hexdigest(), first=first, blocked=blocked)
        finally:
            handle.close()


def verify(rows):
    raw = rows[0]
    assert [(r['arm'],r['side']) for r in rows] == [('raw', None), ('off', 0), ('wait', 0), ('off', 1), ('wait', 1)]
    for side, (off, wait) in enumerate((rows[1:3], rows[3:])):
        assert off['prefix'] == wait['prefix']
        assert off['first'][side] == wait['first'][side] == raw['first'][side]
        assert off['blocked'] >= wait['blocked']
        if not wait['blocked']:
            assert wait['history'] == raw['history']
        if off['ticks'] <= SD:
            assert off['history'] == wait['history']
        if not off['blocked']:
            assert off['history'] == raw['history']


def run(policy, task):
    rows = [play(policy, task, 'raw')]
    rows += [play(policy, task, arm, side) for side in (0, 1) for arm in ('off', 'wait')]
    verify(rows)
    return dict(**task, rows=rows)


def provenance():
    files = [HERE/f for f in ('play.py', 'run.sh', 'PROTOCOL.md')]
    files += [ROOT/f for f in ('Makefile','train/bopl_puffer.h','train/eval_binding.c','train/bopl_search.h',
                               'train/policy_eval.c','eval/environment.py','eval/search_policy.py','league/games.py',
                               'sim/abi/bopl_rl.c', 'native/fixtures/movement.rep')]
    files += [MIX, MODEL, Path(str(MODEL)+'.json'), registry.SIM]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert hashes[str(MODEL.relative_to(ROOT))] == 'b6b0a6a1cec4583362f06882bb050e659df44fb906c8c564279be111e09c2e1e'
    return dict(sha256=hashes, numpy=np.__version__, delay=0, base=BASE)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='new JSONL file, omit for smoke only')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Requires assertions')
    meta = provenance()
    with tempfile.TemporaryDirectory(prefix='s01-') as workspace:
        games.configure(workspace)
        policy, _ = load(MODEL)
        assert not policy.actflags
        smoke = dict(seed=BASE-1, level=3, track='smoke', kits=[20, 19, 11, 2, 4, 14])
        start = time.monotonic()
        check = run(policy, smoke)
        assert check['rows'][0] == play(policy, smoke, 'raw') and sum(r['blocked'] for r in check['rows']) > 0
        print('Smoke OK', round(time.monotonic()-start, 2), [r['ticks'] for r in check['rows']])
        if args.out:
            with args.out.open('x', buffering=1) as out:
                print(json.dumps(meta), file=out)
                for i, task in enumerate(fixtures(), 1):
                    print(json.dumps(run(policy, task), allow_nan=False), file=out)
                    if i % 8 == 0:
                        print(i, '/ 248', round(time.monotonic()-start, 2), 's')
