"""CPU sensitivity of frozen pilots to learner-only packed entity overflow."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', RAYON_NUM_THREADS='1', BOPL_QUIET_OVERFLOW='1',
                  BOPL_RL_BACKEND='rust', BOPL_RL_FORM_BODY='1', BOPL_RL_NO_RECORD='1')
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT / 'native/artifacts/rl'
sys.path.insert(0, str(ROOT / 'eval'))
import layout
import native_policy
from environment import Environment, configure

T, N = 128, 48
ENTITY = slice(layout.V4_ENTITY_OFFSET, layout.V4_SLIME_OFFSET)


def entities(x):
    return x[..., ENTITY].reshape(*x.shape[:-1], layout.V4_ENTITIES, layout.V4_ENTITY_FEATURES)


def count(x):
    return np.count_nonzero(entities(x)[..., 0], axis=-1)


def trajectories(policy, cfg, rng):
    """Each segment is one seat's observed states, masks, start memory and decoder (behavior)."""
    kits, maps = cfg['loadouts'], cfg['training_maps']
    assert not kits['no_dup'] and not kits['mirror_share']
    def draw():
        if rng.random() < kits['kits_share']:
            return kits['kits'][rng.integers(len(kits['kits']))]
        return rng.choice(kits['pool'], 3).tolist()
    step = native_policy.Stepper(policy, 2)
    actions = np.zeros((2, 3), dtype=np.int32)
    x = np.empty((N, T, policy.obs_size), np.float32)
    mask = np.empty((N, T, layout.LOGITS), bool)
    old = np.empty((N, T, policy.width + 1), np.float32)
    start = np.empty((N, policy.hidden), np.float32)
    resets = np.zeros((N, T), bool)
    with Environment(7171, maps[0], cfg['episode_ticks'], delay=0, reward=cfg['reward']) as env:
        for seat in range(2):
            env.set_layout(seat, 4, policy.v4_shape['ablate'])
            env.set_actflags(seat, policy.actflags)
        for s in range(0, N, 2):
            ab = slice(s, s + 2)
            for t in range(T):
                if (s % 6 == 0 and t == 0) or env.ended:
                    env.configure_loadouts(dict(kits, pool=[], lineups=[draw() + draw()]))
                    env.reset(int(rng.integers(2**31)), int(rng.choice(maps)))
                    step.state.fill(0.)
                    resets[ab, t] = True
                if not t:
                    start[ab] = step.state[0]
                x[ab, t] = env.rows
                mask[ab, t] = env.mask
                old[ab, t] = step.step(env.rows)
                g = rng.gumbel(size=env.mask.shape)
                g[env.mask == 0] = -np.inf
                actions[:, 1] = np.argmax(step.game_logits()[:, 256:272] + g[:, 256:272], 1)
                logits = step.game_logits(actions[:, 1])
                actions[:, 0] = np.argmax(logits[:,:256] + g[:,:256], 1)
                actions[:, 2] = np.argmax(logits[:, 272:] + g[:, 272:], 1)
                env.step(actions)
    return x, mask, old, start, resets


def log_softmax(x, valid):
    x = np.where(valid, x, -np.inf)
    x -= np.max(x, axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def joint(policy, dec, mask):
    # Enumerate every legal autoregressive aim conditional, not just the sampled button.
    # These direct-control pilots have exactly one unmasked hold entry.
    assert (mask[:, 272:].sum(1) == 1).all()
    rows = np.repeat(dec, 16, axis=0)
    combos = np.tile(np.arange(16, dtype=np.int32), len(dec))
    logits, _ = policy.game_logits(rows, combos)
    out = logits.numpy().reshape(len(dec), 16, -1).astype(np.float64)
    b = log_softmax(out[:, 0, 256:272], mask[:, 256:272])
    a = log_softmax(out[:,:,:256], mask[:, None,:256])
    return a + b[:,:, None]


def measure(policy, old, new, masks, clip):
    stats = []
    for i in range(0, len(old), 16):
        # Pad the final chunk to keep a single native decoder context.
        ix = np.minimum(np.arange(i, i + 16), len(old) - 1)
        k = min(len(old) - i, 16)
        p, q = (joint(policy, d[ix], masks[ix])[:k] for d in (old, new))
        valid = np.isfinite(p)
        assert np.array_equal(valid, np.isfinite(q))
        assert np.allclose(np.exp(p).sum((1, 2)), 1.) and np.allclose(np.exp(q).sum((1, 2)), 1.)
        dr = np.subtract(q, p, out=np.zeros_like(p), where=valid)
        w = np.exp(p)
        outside = (dr < np.log1p(-clip)) | (dr > np.log1p(clip))
        stats.append(np.column_stack([(-w * dr).sum((1, 2)), .5*np.abs(w - np.exp(q)).sum((1, 2)),
                                      (w * outside).sum((1, 2)), np.abs(old[ix, -1] - new[ix, -1])[:k]]))
    return np.concatenate(stats)


def probe(seed):
    base = ART / f'renew_ab/direct_{seed}'
    p, meta = native_policy.load(base / 'checkpoints/policy-032768000.bin')
    cfg = meta['config']
    p.use_fast_path(value=True)
    h = cfg['native']['train']
    assert p.num_layers == 1 and p.aim_ar == 1 and h['minibatch_size'] == N * T and h['horizon'] == T
    assert cfg['learner_delay_ticks'] == 0 and cfg['fixes']['v4_full_rows'] == '0'
    metrics = [json.loads(line) for line in (base / 'metrics.jsonl').read_text().splitlines()]
    excess = [m['set_overflow'][2] for m in metrics if m['set_overflow'][2]]
    assert h['clip_coef'] == 0.2 and layout.V4_ENTITIES == 48
    assert len(metrics) == 1000 and sum(excess) == metrics[-1]['set_overflow_total'][2]
    assert all(m['set_rows'][2] == 18 for m in metrics if m['set_overflow'][2])
    rng = np.random.default_rng(73000 + seed)
    x, mask, old, start, resets = trajectories(p, cfg, rng)
    counts = count(x)
    step = native_policy.Stepper(p, 1)
    def replay(perm, cut):
        n = counts[perm]
        results, controls = [], 0
        affected = np.flatnonzero(cut.any(1))
        for i in affected if len(affected) else [0]:
            j = perm[i]
            obs = x[j].copy()
            rows = entities(obs)
            rank = (rows[..., 0] != 0).cumsum(1)
            rows[rank > (n[i] - cut[i])[:, None]] = 0
            assert np.array_equal(count(obs), n[i] - cut[i])
            step.state[0, 0] = start[j]
            new = np.empty_like(old[j])
            for t in range(T):
                if resets[j, t]:
                    step.state.fill(0.)
                new[t] = step.step(obs[t:t + 1])[0]
            untouched = (cut[i].cumsum() == 0)
            assert np.array_equal(old[j, untouched], new[untouched])
            controls += int(untouched.sum())
            if len(affected):
                results.append(measure(p, old[j, ~untouched], new[~untouched], mask[j, ~untouched], h['clip_coef']))
        return results, controls

    results, part, controls = [], 0, 0
    for e in [0] + excess:
        # Only the suffix matters for a known total excess E. Assign a random
        # order to real segments, then remove exactly E valid rows from the end.
        perm = rng.permutation(N)
        n = counts[perm]
        rem = n.ravel()[::-1].cumsum()[::-1].reshape(n.shape) - n
        cut = np.clip(e - rem, 0, n)
        assert cut.sum() == e
        part += int(((cut > 0) & (cut < n)).sum())
        rows, checked = replay(perm, cut)
        results.extend(rows)
        controls += checked

    # Separately, construct one actual 6144-row input at the original budget.
    # Repeat the same seat at the front and back, then oversample the densest
    # trajectory until the entire final segment falls beyond capacity.
    cap = N * T * 18
    perm = rng.permutation(N)
    perm[0] = perm[-1]
    for i in range(1, N - 1):
        if counts[perm[:-1]].sum() >= cap:
            break
        perm[i] = counts.sum(1).argmax()
    n = counts[perm]
    cut = np.clip(n.cumsum().reshape(n.shape) - cap, 0, n)
    assert not cut[0].any() and (cut[-1] == n[-1]).all() and cut.sum() == n.sum() - cap
    dense, _ = replay(perm, cut)
    dup = dense[-1]
    stress = dict(entities=int(n.sum()), dropped=int(cut.sum()),
                  distinct_segments=int(len(set(perm))), duplicated_segment=int(perm[-1]),
                  last_copy_mean_KL=float(dup[:, 0].mean()), last_copy_mean_TV=float(dup[:, 1].mean()),
                  last_copy_mean_abs_value_delta=float(dup[:, 3].mean()))
    a = np.concatenate(results)
    return dict(constructed_stress=stress, seed=seed, sample_seed=73000 + seed, checkpoint=meta['weights_sha256'],
                observations=N * T, entity_count_mean=float(counts.mean()),
                recorded_last_forwards=len(metrics), overflow_forwards=len(excess),
                excess_entities=sum(excess), maximum_excess=max(excess),
                minimum_cut_decisions=sum((e + 47) // 48 for e in excess),
                bitwise_controls=controls, affected_steps=len(a), partial_steps=part,
                affected_segments=len(results),
                affected={name:dict(mean=float(v.mean()), median=float(np.median(v)), p95=float(np.quantile(v,.95)))
                          for name, v in zip(('KL_full_to_cut_nats','joint_TV','old_mass_ratio_outside_clip','abs_value_delta'), a.T)},
                proxy_all_last_forwards_mean_outside_clip=float(a[:, 2].sum() / (len(metrics) * N * T)))


if __name__ == '__main__':
    configure(HERE / 'logs', ART / 'libbopl_sim.so')
    for seed in (12401, 12402):
        print(json.dumps(probe(seed), allow_nan=False), flush=True)
