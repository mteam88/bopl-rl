"""Frozen one-CPU development pilot. See PROTOCOL.md for sampling and estimands."""
import argparse
from collections import defaultdict
import ctypes as C
import hashlib
from itertools import islice
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'proposals'))
import probe as p  # noqa: E402

p.BASE = 81269000  # use probe's exact fixture generator on new seeds
LIB = p.LIB
LIB.live_hash.argtypes = [C.c_void_p]
LIB.live_hash.restype = C.c_uint64
LIB.test_round.argtypes = [C.c_void_p, C.c_int, np.ctypeslib.ndpointer(np.int32, shape=(8, 3), flags='C'),
                           C.c_uint64, C.c_int, C.c_int, np.ctypeslib.ndpointer(np.float64, shape=(8,), flags='C'),
                           np.ctypeslib.ndpointer(np.int32, ndim=3, flags='C')]
LIB.test_round.restype = C.c_int


def menus(rows, priority):
    # probe.c fills the prefix with one option per legal single slot, then native.
    # Recompute the length from the separately recorded mask, *not* activations.
    raw, base = rows[0], rows[24]
    shared = [raw]
    if raw[1] >> 1 and base[1] >= 0:
        shared.append(base)

    def fill(indices):
        out = shared.copy()
        for i in indices + list(range(4, 20)):
            if rows[i] not in out:
                out.append(rows[i])
            if len(out) == 4:
                return out
        raise AssertionError('insufficient candidates')
    return np.array(fill([]) + fill(priority), np.int32)


def fork(handle, actions, seed, decision, me, labels):
    h = handle.ptr
    tick = handle.env.state.header.episode_ticks
    start = LIB.live_hash(h)
    stream = (seed << 32) | (decision << 8) | (me << 6)
    rows = np.empty((28, 4), np.int32)
    rc = LIB.proposal_probe(h, me, actions, stream+1, rows)
    assert rc == 0, (seed, decision, me, 'probe', rc)
    buttons = handle.env.mask[me, 256:272]
    n_slots = sum(bool(buttons[b] or buttons[b+1]) for b in (2, 4, 8))
    priority = np.random.default_rng([seed, decision, me, 104]).permutation(np.arange(20, 20+n_slots)).tolist()
    menu = menus(rows[:, :3].tolist(), priority)

    def round_(key, n, depth):
        scores = np.empty(8, np.float64)
        end = np.empty((8, n, 4), np.int32)
        terminals = LIB.test_round(h, me, menu, stream+key, n, depth, scores, end)
        assert terminals >= 0 and terminals == np.count_nonzero(end[:, :, 0]), (seed, decision, me, key, terminals)
        return scores, end, terminals
    score, ranked, nt = round_(2, 1, 6)
    chosen = [int(score[:4].argmax()), int(score[4:].argmax()+4)]
    _, tested, ne = round_(3, 2, 32)
    assert start == LIB.live_hash(h)
    return dict(me=me, decision=decision, tick=tick, labels=labels, menu=menu.tolist(), chosen=chosen,
                scores=score.tolist(), ranked=ranked[:, 0].tolist(), tested=tested.tolist(),
                raw_activation=int(rows[0, 3]), no_baseline=bool(rows[24, 1] < 0)), nt+ne


def play(policy, ablate, case, targets=None, smoke=False):
    seed, lineup = case['seed'], case['lineup']
    fixture = dict(fixed=[2, 4, 14], pool=[], lineups=[lineup], no_dup=False, mirror_share=0.)
    casts, roots = [[], []], []
    history = hashlib.sha256()
    with p.Environment(seed=seed, map_id=case['level'], delay=0, limit=10800, loadouts=fixture) as env:
        assert env.loadouts[0]+env.loadouts[1] == lineup
        for side in range(2):
            env.set_actflags(side, policy.actflags)
            env.set_layout(side, 4, ablate=ablate)
        handle = p.Handle(env, policy, rollouts=16)
        try:
            handle.configure(k=1, n=1, depth=6)
            handle.reset((seed << 32) | 103)
            decision = terminals = 0
            while not env.ended and (not smoke or decision < 128):
                actions = np.asarray([handle.act(0), handle.act(1)], dtype=np.float32)
                history.update(actions)
                check = {}
                for me in range(2):
                    if targets and (decision, me) in targets:
                        row, done = fork(handle, actions, seed, decision, me, targets[decision, me])
                        terminals += done
                        roots.append(row)
                        check[me] = row['raw_activation']
                env.step(actions)
                history.update(env.telemetry)
                if smoke:
                    history.update(env.rows.tobytes())
                    history.update(env.mask.tobytes())
                for me in range(2):
                    actual = sum(1 << j for j, v in enumerate(env.telemetry[me, :3]) if v > 0)
                    if actual:
                        casts[me].append(decision)
                    assert check.get(me, actual) == actual
                decision += 1
            c = handle.counters()
            assert c['forward_rows'] == 2*(decision + c['steps'] - terminals) and c['rollouts'] == 24*len(roots)
            assert decision <= 2700 and len(roots) == len(targets or {})
            st = env.state
            flags = st.header.flags
            winners = [i for i in range(2) if st.players[i].flags & 2]
            winner = winners[0] if env.ended and not flags & 2 and len(winners) == 1 else None
            return dict(decisions=decision, ticks=st.header.episode_ticks, flags=flags, winner=winner,
                        history=history.hexdigest(), overflow=env.observation_overflow, casts=casts), roots
        finally:
            handle.close()


def select(seed, game):
    targets = defaultdict(list)
    d = game['decisions']
    for me in range(2):
        if game['winner'] is not None:
            for lead in (2, 6, 12, 24, 32):
                if d >= lead:
                    targets[d-lead, me].append('winner' if me == game['winner'] else 'loser')
        for j, (name, ids) in enumerate([('uniform', range(d)), ('cast', game['casts'][me])]):
            rng = np.random.default_rng([seed, me, 105+j])
            for i in rng.choice(ids, min(len(ids), 2), replace=False):
                targets[int(i), me].append(name)
    return targets


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, help='new output path; without this run smoke only')
    ap.add_argument('--count', type=int, choices=[16, 32], default=32)
    args = ap.parse_args()
    if args.out and args.out.exists():
        ap.error('refusing overwrite')
    files = [HERE/name for name in ('PROTOCOL.md', 'rank.c', 'rank.py', 'run.sh')]
    files += [p.ROOT/name for name in ('train/bopl_search.h', 'train/eval_binding.c', 'train/bopl_puffer.h',
                                      'train/policy_eval.c', 'sim/abi/bopl_rl.c', 'eval/search_policy.py',
                                      'train/research/proposals/probe.c', 'train/research/proposals/probe.py')]
    files += [p.MIX, p.WEIGHTS, Path(str(p.WEIGHTS)+'.json'), p.registry.SIM]
    hashes = {str(f.relative_to(p.ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    assert hashes[str(p.WEIGHTS.relative_to(p.ROOT))] == 'b6b0a6a1cec4583362f06882bb050e659df44fb906c8c564279be111e09c2e1e'
    with tempfile.TemporaryDirectory(prefix='rank-retest-') as tmp:
        p.games.configure(tmp)
        policy, _ = p.load(p.WEIGHTS)
        ablate = p.writer_ablation(policy)
        smoke = dict(seed=p.BASE-1, level=3, track='smoke', lineup=[20, 19, 11, 2, 4, 14])
        t = time.process_time()
        check, _ = play(policy, ablate, smoke, smoke=True)
        t1 = time.process_time()
        targets = {(i, j): ['smoke'] for i in range(0, check['decisions'], 32) for j in range(2)}
        test, roots = play(policy, ablate, smoke, targets, smoke=True)
        assert roots and check == test
        t2 = time.process_time()
        print('Smoke passed:', len(roots), 'roots, CPU seconds raw/replay', t1-t, t2-t1, flush=True)
        if not args.out:
            return
        games = []
        for case in islice(p.fixtures(), args.count):
            game, _ = play(policy, ablate, case)
            replay, roots = play(policy, ablate, case, select(case['seed'], game))
            assert game == replay, (case, game, replay)
            games.append(dict(**case, **game, roots=roots))
            print('Game', len(games), 'CPU seconds so far', round(time.process_time()-t2, 2), flush=True)
        assert len(games) == args.count
        with args.out.open('x') as f:
            json.dump(dict(sha256=hashes, smoke_history=check['history'], delay=0, actflags=policy.actflags,
                           writer_ablation=ablate, numpy=np.__version__, games=games), f, allow_nan=False)
            f.write('\n')


if __name__ == '__main__':
    main()
