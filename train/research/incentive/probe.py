"""Check actual C rewards on real deaths, independent of archived panel proxies."""
import argparse
import ctypes as C
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT/d) for d in ('eval', 'league', 'native/tools', 'train')]
import games
import kill_credit
import registry
import style_compile
from environment import Environment, LIB
from native_policy import load, writer_ablation
from search_policy import Handle

BASE = 81273000
KITS = {'both': [10, 11, 14], 'missile': [10]*3, 'spike': [11]*3, 'control': [28, 16, 14]}
STYLE = ROOT / 'styles/offense_kill_12_fast.toml'
WEIGHTS = ROOT / 'native/artifacts/rl/v5_h512_142b/v5-142b-ema.bin'
REWARD = dict(kill=.288, death=-.288, win=1, loss=-1, timeout=-1)
LIB.pay_style.argtypes = [C.c_void_p]
LIB.pay_style.restype = C.c_int
LIB.pay_rewards.argtypes = [C.c_void_p]
LIB.pay_rewards.restype = C.POINTER(C.c_float)


def play(policy, program, seed, level, track, kit):
    fixture = dict(fixed=[2, 4, 14], pool=[], lineups=[kit*2], no_dup=False, mirror_share=0.)
    rows = []
    with Environment(seed=seed, map_id=level, delay=0, reward=REWARD, limit=10800, loadouts=fixture) as env:
        assert env.loadouts == [kit, kit]
        for i in range(2):
            env.set_actflags(i, policy.actflags)
            env.set_layout(i, 4, ablate=writer_ablation(policy))
        assert env.install_style(program) == 1 and LIB.pay_style(env.handle) == 0
        rewards = np.ctypeslib.as_array(LIB.pay_rewards(env.handle), shape=(2,))
        h = Handle(env, policy, rollouts=1)
        try:
            h.configure(k=1, n=1, depth=1)
            h.reset((seed << 32) | 161)
            n = 0
            while not env.ended:
                env.step(np.asarray([h.act(0), h.act(1)], dtype=np.float32))
                n += 1
                assert n <= 2700
                events = [e for e in env.events() if e.kind == kill_credit.DEATH]
                if events or env.ended or rewards.any() or env.telemetry[:, 9:12].any():
                    s = env.state
                    ids = [s.players[i].id for i in range(2)]
                    assert ids == [1, 2] and not s.header.flags & 8
                    rows.append(dict(at=s.header.episode_ticks, end=env.ended, rewards=rewards.tolist(),
                                     components=env.telemetry[:, 9:12].tolist(),
                                     credited=kill_credit.credited_kills(events, ids),
                                     events=[{k: getattr(e, k) for k in ('actor', 'creator', 'subject', 'cause',
                                              'source_ability', 'flags', 'tick')} for e in events]))
            assert h.counters()['forward_rows'] == 2*n
            vm = env.style_tallies()
            assert all(v['event_support'] and v['decisions'] == n for v in vm)
            return dict(seed=seed, level=level, track=track, kit=kit, n=n, events=rows,
                        vm=[v['pay'][0] for v in vm], ticks=env.state.header.episode_ticks,
                        wins=[int(bool(env.state.players[i].flags & 2)) for i in range(2)],
                        timeout=bool(env.state.header.flags & 2), overflow=env.observation_overflow)
        finally:
            h.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path)
    out = ap.parse_args().out
    if out and out.exists():
        ap.error('refusing to overwrite')
    files = [HERE/f for f in ('PROTOCOL.md', 'paid.c', 'probe.py', 'run.sh')]
    files += [ROOT/f for f in ('train/style_compile.py', 'train/eval_binding.c', 'train/bopl_style.h',
               'train/bopl_puffer.h', 'train/bopl_search.h', 'train/binding.c', 'train/train.py',
               'sim/abi/bopl_rl.c', 'eval/kill_credit.py', 'eval/environment.py', 'eval/search_policy.py',
               'native/fixtures/movement.rep', 'native/artifacts/rl/libbopl_policy_eval.so')]
    files += [WEIGHTS, Path(str(WEIGHTS)+'.json'), STYLE, registry.SIM]
    hashes = {str(f.relative_to(ROOT)): sha256(f.read_bytes()).hexdigest() for f in files}
    assert hashes[str(WEIGHTS.relative_to(ROOT))] == 'b6b0a6a1cec4583362f06882bb050e659df44fb906c8c564279be111e09c2e1e'
    program = style_compile.compile_files([STYLE]).data
    rng = np.random.default_rng([BASE, 159])
    maps = rng.permutation(124)[:80].tolist()
    records = []
    with tempfile.TemporaryDirectory(prefix='pay-check-') as tmp:
        games.configure(tmp)
        policy, _ = load(WEIGHTS)
        assert writer_ablation(policy) == 112 and policy.actflags == 0
        if not out:
            print(play(policy, program, BASE-1, 3, 'smoke', [10, 11, 14]))
            return
        for i, level in enumerate(maps):
            track = list(KITS)[i % len(KITS)]
            records.append(play(policy, program, BASE+i, level, track, rng.permutation(KITS[track]).tolist()))
            if (i+1) % 10 == 0:
                print(i+1, 'games', flush=True)
    with out.open('x') as f:
        json.dump(dict(inputs=hashes, style_bin=sha256(program).hexdigest(), numpy=np.__version__,
                       games=records), f, allow_nan=False, separators=(',', ':'))
        f.write('\n')


if __name__ == '__main__':
    main()
