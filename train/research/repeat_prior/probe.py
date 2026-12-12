"""Frozen direct policies: fixed-row and closed-loop stress test of matched repetition priors."""
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', RAYON_NUM_THREADS='1', BOPL_QUIET_OVERFLOW='1',
                  BOPL_RL_BACKEND='rust', BOPL_RL_FORM_BODY='1', BOPL_RL_NO_RECORD='1')
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT / 'native/artifacts/rl'
BUTTONS = np.array([0, 1, 2, 3, 4, 5, 8, 9])
SLOTS = BUTTONS & ~1
MASK = np.zeros(277, dtype=bool)
MASK[:256] = MASK[256+BUTTONS] = MASK[272] = True
LOW, HIGH = np.log([3/11, 9])
PREFIX, FIXTURES, CAP = 8192, 16, 256
ARMS = ('raw', 'tail', 'placebo')


def shift(previous, age, arm, tag=False):
    """Return additive offsets for the eight legal button states, per seat."""
    if arm == 'raw':
        return np.zeros((len(previous), len(BUTTONS)))
    if arm not in ('tail', 'placebo'):
        raise ValueError(arm)
    high = age >= 2 if arm == 'tail' else tag
    repeats = (previous[:, None] != 0) & (previous[:, None] == SLOTS)
    return repeats * np.where(high, HIGH, LOW).reshape(-1, 1)


def advance(previous, age, buttons):
    slot = buttons & ~1
    return slot, np.where(slot == 0, 0, np.where(slot == previous, age+1, 1))


def moments(logits, prev):
    weights = np.exp(logits-logits.max(axis=1, keepdims=True))
    prob = weights/weights.sum(axis=1, keepdims=True)
    repeat = (prob*(prev[:, None] == SLOTS)).sum(axis=1)
    entropy = -(prob*np.log(np.maximum(prob, 1e-300))).sum(axis=1)
    return np.column_stack((repeat, entropy, repeat*(1-repeat)))


def fixed_rows(t):
    prev, age, logits = t['prev'], t['age'], t['logits']
    keep = prev != 0
    prev, age, logits = prev[keep], age[keep], logits[keep]
    raw = moments(logits, prev)
    lo, hi = [moments(logits+shift(prev, age, 'placebo', tag), prev) for tag in (False, True)]
    tail = np.where((age >= 2)[:, None], hi, lo)
    placebo = .75*lo+.25*hi  # expectation conditional on tag; not mixture entropy
    result = {}
    for name, rows in [('eligible', age > 0), ('first', age == 1), ('later', age >= 2)]:
        def stats(m):
            return dict(zip(['repeat', 'entropy_nats', 'repeat_fisher'], m[rows].mean(axis=0).tolist()))
        result[name] = dict(n=int(rows.sum()), raw_repeat_p10_p50_p90=np.quantile(raw[rows, 0], [.1,.5,.9]).tolist(),
                            raw=stats(raw), low=stats(lo), high=stats(hi), tail=stats(tail), placebo=stats(placebo))
    return result


def summary(t):
    prev, age, buttons, last = (t[k] for k in ('prev', 'age', 'buttons', 'last'))
    slot, length = advance(prev, age, buttons)
    active, eligible = slot != 0, prev != 0
    # End of any sampled window (terminal or cap) can truncate a run.
    starts = int((length == 1).sum())
    censored = active & last
    repeat, entropy, fisher = moments(t['biased'][eligible], prev[eligible]).mean(axis=0)
    return dict(decisions=len(slot), starts=starts, active=int(active.sum()), jump=int((buttons & 1).sum()),
                reaches4=int((length == 4).sum()), reaches9=int((length == 9).sum()),
                mean_observed_length=float(active.sum()/starts), window_end_runs=int(censored.sum()),
                window_end_short=int((censored & (length < 9)).sum()),
                eligible=int(eligible.sum()), later=int((age >= 2).sum()),
                high_tags=int((eligible & t['high']).sum()), repeat=repeat, entropy_nats=entropy,
                repeat_fisher=fisher, activations=int(t['activations'].sum()))


def play(env, stepper, cfg, gen, count, arm, cache=None, tags=None):
    """Replay learn_audit/sample.py's RNG order, or run one capped common-seed fixture."""
    kits = cfg['loadouts']
    def kit():
        if gen.random() < kits['kits_share']:
            return kits['kits'][gen.integers(len(kits['kits']))]
        return gen.choice(kits['pool'], 3).tolist()
    rows = []
    actions = np.zeros((2,3), dtype=np.int32)
    for i in range(count):
        if i == 0 or env.ended:
            if i and cache is None:
                break
            lineup = kit()+kit()
            env.configure_loadouts(dict(kits, pool=[], lineups=[lineup]))
            env.reset(int(gen.integers(2**31)), int(gen.choice(cfg['training_maps'])))
            assert sum(env.loadouts, []) == lineup
            stepper.state.fill(0.)
            prev, age = np.zeros((2,2), dtype=np.int32)
            start = i
        tick = env.state.header.episode_ticks
        assert tick == (i-start)*4 and (env.mask == MASK).all()
        stepper.step(env.rows)
        noise = gen.gumbel(size=env.mask.shape)
        noise[env.mask==0] = -np.inf
        logits = stepper.game_logits()[:, 256+BUTTONS].astype(np.float64)
        tag = tags.random(2) < .25 if arm == 'placebo' else np.zeros(2, dtype=bool)
        biased = logits + shift(prev, age, arm, tag)
        actions[:,1] = BUTTONS[np.argmax(biased+noise[:, 256+BUTTONS], axis=1)]
        logits_ar = stepper.game_logits(actions[:,1])
        actions[:,0] = np.argmax(logits_ar[:,:256]+noise[:,:256], axis=1)
        actions[:,2] = np.argmax(logits_ar[:,272:]+noise[:,272:], axis=1)
        assert not actions[:,2].any()
        if cache is not None:
            assert (cache['ticks'][i] == tick).all() and (cache['values'][i] == stepper.out[:,-1]).all(), i
        env.step(actions)
        if cache is not None:
            assert (cache['done'][i] == env.ended).all(), i
        rows.append(dict(prev=prev, age=age, logits=logits, biased=biased, buttons=actions[:,1].copy(),
                         high=(age >= 2 if arm == 'tail' else tag), activations=env.telemetry[:,:3].sum(axis=1),
                         last=np.full(2, bool(env.ended or i == count-1))))
        prev, age = advance(prev, age, actions[:,1])
    return combine(rows)


def combine(rows):
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def probe(seed, audit_seed):
    path = ART / f'renew_ab/direct_{seed}/checkpoints/policy-032768000.bin'
    archive = ART / f'learn_audit/fresh{audit_seed}.npz'
    p, meta = native_policy.load(path)
    p.use_fast_path(value=True)
    cfg = meta['config']
    assert cfg['seed'] == seed and cfg['stocks'] == cfg['learner_delay_ticks'] == cfg['observation_delay_ticks'] == 0
    assert p.actflags == 5 and p.aim_ar and not cfg['loadouts']['no_dup'] and not cfg['loadouts']['mirror_share']
    style = (ART / 'renew_ab/direct_12401/style.bin').read_bytes()
    assert hashlib.sha256(style).hexdigest() == cfg['style']['sha256']
    with np.load(archive) as a:
        assert a['checkpoint'].item() == meta['weights_sha256'] and a['seed'].item() == audit_seed
        cache = {k:a[k][:PREFIX] for k in ('values', 'ticks', 'done')}
    stepper = native_policy.Stepper(p, 2)
    with Environment(audit_seed, cfg['training_maps'][0], cfg['episode_ticks'], delay=0, reward=cfg['reward']) as env:
        for seat in range(2):
            env.set_layout(seat, 4, p.v4_shape['ablate'])
            env.set_actflags(seat, p.actflags)
        assert env.install_style(style) == 1
        base = play(env, stepper, cfg, np.random.default_rng(audit_seed), PREFIX, 'raw', cache)
        assert len(base['age']) == PREFIX*2
        result = dict(weights=meta['weights_sha256'], sidecar=sha(Path(str(path)+'.json')), archive=sha(archive),
                      historical=summary(base), fixed=fixed_rows(base), closed={})
        for arm in ARMS:
            trials = [play(env, stepper, cfg, np.random.default_rng([audit_seed, 2026, j]), CAP, arm,
                           tags=np.random.default_rng([audit_seed, 2027, j])) for j in range(FIXTURES)]
            result['closed'][arm] = dict(total=summary(combine(trials)), fixtures=[summary(t) for t in trials])
        return result


if __name__ == '__main__':
    if not __debug__ or os.sched_getaffinity(0) != {10} or os.nice(0) < 15:
        sys.exit('Run under nice -n15 taskset -c 10 without Python optimization')
    resource.setrlimit(resource.RLIMIT_CPU, (160, 170))
    sys.path.insert(0, str(ROOT / 'eval'))
    os.environ['BOPL_RESEARCH_LIBRARY'] = str(ART/'libbopl_research.so')
    from environment import Environment, configure
    import native_policy
    libraries = {k:sha(ART/k) for k in ['libbopl_sim.so', 'libbopl_research.so', 'libbopl_policy_eval.so']}
    with tempfile.TemporaryDirectory() as d:
        configure(Path(d), ART/'libbopl_sim.so')
        report = {seed:probe(seed, audit) for seed, audit in [(12401,48801), (12402,48802)]}
    print(json.dumps(dict(prefix=PREFIX, fixtures=FIXTURES, cap=CAP, libraries=libraries, numpy=np.__version__,
                          results=report), indent=2, allow_nan=False))
    print(f'CPU seconds {time.process_time():.2f}', file=sys.stderr)
