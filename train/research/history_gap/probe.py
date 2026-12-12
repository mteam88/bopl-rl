"""Fixed-weight actor precision sensitivity on the actor_drift development archive, CPU only."""
from copy import copy
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from train.research.actor_drift import probe as drift  # sets CPU-only environment before torch
import numpy as np
import torch
from . import parity

ROOT = drift.ROOT
ARCHIVE = Path(drift.__file__).with_name('report.json')
PAIRS = [('native', 'eval'), ('eval', 'reference'), ('native', 'rollout'),
         ('native', 'trainer'), ('rollout', 'trainer')]


class Capture:
    """Tap FastV4Actor's actor matmul *before* its conditional gather; keep all 16 aims."""
    def __init__(self, weight):
        self.weight = weight

    def __rmatmul__(self, y):
        self.row = y @ self.weight
        return self.row


def rounded_models(reference):
    # bopl_v4.cu:1731 stores projected KV in BF16. bopl_rollout_v4.cu:469-570
    # instead folds K into q and V out of the weighted sum, with FP32 intermediates.
    # Keep the same algebra/order here, vary just the rounding boundaries.
    trainer = copy(reference)
    trainer.set_dtype = torch.bfloat16
    rollout = copy(trainer)
    attention = copy(reference)
    attention.w = dict(reference.w, ent_kv=trainer._q(reference.w['ent_kv']))
    rollout.entity_attention = attention.entity_attention
    return rollout, trainer


def capture_round(c, game, path, stepper):
    history = []
    errors = []

    def capture(agent, *_):
        obs = agent.observation.copy()
        obs[4764:4812] = 0  # privileged, not geometry
        row = stepper.step(obs[None])[0, :-1].copy()
        # Forced shim leaves the aim head at combo 0, regardless of the recorded combo.
        err = np.abs(stepper.game_logits(0)[0] - agent.logits[:277])
        assert err[256:].max() < 1e-3, err[256:].max()
        errors.append([float(err[:256].max()), float(err[256:].max())])
        history.append((obs, agent.mask.copy(), row))
        return 0., 0.

    with patch.object(drift, 'decision', capture):
        drift.replay(c, game, path, [], [], {})
    assert len(history) == game['decisions']
    return history, np.max(errors, axis=0)


def metrics(left, right, mask):
    assert left.shape == right.shape == (165,) and mask.shape == (277,)
    assert np.isfinite(left).all() and np.isfinite(right).all()
    a, b = (drift.distribution(r, mask) for r in (left, right))
    joint, button, bkl, akl, _, flip = drift.compare(a, b)
    holds = [drift.probabilities(r[160:][mask[272:].astype(bool)])[0] for r in (left, right)]
    return dict(joint_tv=joint, button_tv=button, hold_tv=np.abs(holds[0] - holds[1]).sum()/2,
                joint_kl=bkl+akl, raw_linf=np.abs(left-right).max(), button_flip=flip,
                joint_flip=a[2].argmax() != b[2].argmax())


def summarize(rows):
    out = {}
    for key in rows[0]:
        v = np.array([row[key] for row in rows])
        out[key] = int(v.sum()) if key.endswith('_flip') else dict(
            mean=float(v.mean()), p95=float(np.quantile(v, .95)), max=float(v.max()))
    out['joint_tv_over_1pct'] = sum(int(r['joint_tv'] > .01) for r in rows)
    return out


@torch.inference_mode()
def study(actor, histories):
    # One independent batch lane per round. Retire finished lanes, never restart a state.
    tap = Capture(actor.w_actor_t)
    rollout, trainer = rounded_models(actor.policy)
    variants = dict(reference=actor.policy, rollout=rollout, trainer=trainer)
    states = {k: actor.init_state(len(histories)) for k in ['eval', *variants]}
    scores = {f'{a}_to_{b}': [[] for _ in histories] for a, b in PAIRS}
    snapshots = []
    active = list(range(len(histories)))
    with patch.object(actor, 'w_actor_t', tap):
        for tick in range(max(map(len, histories))):
            keep = [i for i, g in enumerate(active) if tick < len(histories[g])]
            active = [active[i] for i in keep]
            obs, mask, native = (np.stack(arr) for arr in zip(*(histories[g][tick] for g in active)))
            x = torch.from_numpy(obs)
            previous = states['eval'][:, keep]
            masks = torch.from_numpy(mask)
            snapshots.extend(zip(x, masks, previous.transpose(0, 1)))
            _, states['eval'] = actor.act(x, masks, previous, (0.,)*3)
            rows = dict(native=native, eval=tap.row.numpy())
            for k, model in variants.items():
                y, states[k] = model.trunk(x, states[k][:, keep])
                rows[k] = (y @ model.w['actor'].t()).numpy()
            rows = {k: v.astype(np.float64) for k, v in rows.items()}
            for a, b in PAIRS:
                for i, g in enumerate(active):
                    scores[f'{a}_to_{b}'][g].append(metrics(rows[a][i], rows[b][i], mask[i]))
    assert all(list(map(len, v)) == list(map(len, histories)) for v in scores.values())
    return scores, snapshots


def main():
    from train.research.mac_runtime import clock as c
    import gpu_eval, native_policy
    os.environ['BOPL_RL_FORM_BODY'] = '0'
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert c.digest(ARCHIVE) == 'dbbf5250da17057f8e2f89863abb1ce871e94a6bba17a19cd21055ffe5d4f49a'
    pins = {k: v for k, v in json.loads(ARCHIVE.read_text())['sha256'].items()
            if not any(s in k for s in ('016384000', 'base0_12202', 'rank_transfer/proxy'))}
    extra = [ARCHIVE, Path(parity.__file__), Path(__file__), ROOT/'eval/gpu_eval.py', ROOT/'eval/policy_v4.py',
             ROOT/'train/bopl_rollout_v4.cu', ROOT/'train/bopl_v4.cu']
    pins.update({str(p.relative_to(ROOT)): c.digest(p) for p in extra})

    def verify():
        for key, value in pins.items():
            assert c.digest(ROOT/key) == value, key

    verify()
    path = c.ART/'zero_ab/base0_12201/checkpoints/policy-000000000.bin'
    games = list(map(json.loads, c.JOURNAL.read_text().splitlines()))
    assert {g['agent_sha256'] for g in games} == {c.digest(path)} and len(games) == 14
    actor = gpu_eval.FastV4Actor(path, device='cpu', use_bf16=False)
    native, _ = native_policy.load(path, library=c.ART/'menu00/x01.so')
    assert (native.aim_fourier, native.aim_ar, native.obs_size, native.v4_shape['ablate']) == (4, 1, 4836, 112)
    histories, checks = zip(*(capture_round(c, g, path, native_policy.Stepper(native)) for g in games))
    ticks = sum(g['ticks'] for g in games)
    decisions = sum(map(len, histories))
    restricted = sum(not m[256:272].all() for h in histories for _, m, _ in h)
    assert (ticks, decisions, restricted) == (16543, 4144, 96)
    scores, snapshots = study(actor, histories)
    checks_fp32 = [parity.preflight(gpu_eval, actor, snapshots, Capture, batch=b) for b in (248, 1)]
    verify()
    return dict(preflight=checks_fp32, sha256=pins, python=sys.version.split()[0], numpy=np.__version__, torch=torch.__version__,
                ticks=ticks, decisions=decisions, restricted=restricted, delay=0, repeat=4, form_body=0,
                max_native_shim_error_aim0_and_rest=np.max(checks, axis=0).tolist(),
                rounds=[dict(round=g['round'], decisions=len(histories[i]), mean_joint_tv={
                    k: float(np.mean([r['joint_tv'] for r in v[i]])) for k, v in scores.items()})
                        for i, g in enumerate(games)],
                metrics={k: summarize([r for h in v for r in h]) for k, v in scores.items()})


if __name__ == '__main__':
    print(json.dumps(main(), allow_nan=False, sort_keys=True, indent=2))
