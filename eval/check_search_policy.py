"""Check recurrent search roots and joint candidate priors against the CPU actor.

    python eval/check_search_policy.py v5-142b-ema.bin older-v4.bin

Requires `make research` and the native policy evaluator. No training or live game.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'eval'), str(ROOT / 'league'), str(ROOT / 'native/tools')]
import games  # noqa: E402
from environment import Environment  # noqa: E402
from evaluation_protocol import resolve_loadouts  # noqa: E402
from native_policy import HEAD_BOUNDS, Stepper, load, writer_ablation  # noqa: E402
from search_policy import Handle  # noqa: E402


def prior(logits, mask, action):
    total = 0.
    for lo, hi, index in zip(HEAD_BOUNDS, HEAD_BOUNDS[1:], action):
        allowed = mask[lo:hi] != 0
        assert 0 <= index < hi - lo and allowed[index]
        head = logits[lo:hi].astype(np.float64)
        total += head[index] - np.logaddexp.reduce(head[allowed])
    return total


def check(path):
    policy, meta = load(path)
    ablate = writer_ablation(policy)
    stepper = Stepper(policy, batch=2)
    values, priors, conditioned = [], [], 0
    # This lineup exercises nonzero button-conditioned aim heads on the v5 EMA.
    kits = resolve_loadouts(fixed=(20, 19, 11))
    with Environment(seed=5, map_id=3, delay=0, limit=10800, loadouts=kits) as env:
        for side in (0, 1):
            env.set_actflags(side, policy.actflags)
            env.set_layout(side, 4, ablate=ablate)
        handle = Handle(env, policy, rollouts=4)
        try:
            handle.configure(k=4, n=1, depth=1)
            for _ in range(32):
                stepper.step(env.rows[:, :policy.obs_size])
                base = stepper.game_logits().copy()
                actions = []
                for side in (0, 1):
                    actions.append(handle.act(side))
                    rows = handle.stats()
                    assert len(rows) == 4 and np.all(rows[:, 3] == 1)
                    np.testing.assert_array_equal(rows[rows[:, 6] == 1, :3], [actions[-1]])
                    values.append(abs(handle.counters()[f'root_value_{side}'] - stepper.out[side, -1]))
                    for row in rows:
                        action = row[:3].astype(int)
                        logp = prior(stepper.game_logits(action[1])[side], env.mask[side], action)
                        conditioned += int(abs(logp - prior(base[side], env.mask[side], action)) > .01)
                        priors.append(abs(row[5] - logp))
                env.step(np.stack(actions))
                if env.ended:
                    break
            # Catch a v5 shape dropped only by the standalone timing probe.
            for batch in (1, 4, 64):
                assert handle.bench(4, 2, batch) > 0
        finally:
            handle.close()
    print(json.dumps(dict(weights_sha256=meta['weights_sha256'], obs_size=policy.obs_size, delay=0,
                          roots=len(values), priors=len(priors), conditioned=conditioned,
                          max_value_error=float(max(values)), max_logp_error=float(max(priors)))))
    # The research library uses fast math, unlike the reference actor.
    assert len(values) >= 4 and max(values) < 1e-3 and max(priors) < 1e-3
    if policy.aim_ar:
        assert conditioned, 'fixture did not exercise a distinct conditioned aim prior'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', type=Path, nargs='+')
    with tempfile.TemporaryDirectory(prefix='bopl-check-search-') as workspace:
        games.configure(workspace)
        for checkpoint in parser.parse_args().checkpoints:
            check(checkpoint)
