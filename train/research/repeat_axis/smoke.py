"""RA00 mechanics and timings only. Never reads scores, winners or critic targets."""
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT / 'native/artifacts/rl'
if not __debug__ or os.sched_getaffinity(0) != {11} or os.nice(0) < 15:
    sys.exit('Require taskset -c 11 nice -n15 and assertions enabled')
if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_CPU, (60, 65))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
for k in list(os.environ):
    if k.startswith(('BOPL', 'PUFFER')):
        del os.environ[k]
os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', RAYON_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
                  BOPL_QUIET_OVERFLOW='1', BOPL_RL_BACKEND='rust', BOPL_RL_FORM_BODY='1',
                  BOPL_RL_NO_RECORD='1', BOPL_RL_INPROC_SPARE='0',
                  BOPL_RESEARCH_LIBRARY=str(ART/'libbopl_research.so'))
import numpy as np

BUTTONS = np.array([0, 1, 2, 3, 4, 5, 8, 9])
SLOTS = BUTTONS & ~1
MASK = np.zeros(277, dtype=bool)
MASK[:256] = MASK[256+BUTTONS] = MASK[272] = True
KEY, H, WINDOW, ALPHA = 51182200, 64, 8, .95


def shift(logits, prev, sign):
    """Add a constant per group in log space. Groups keep positive mass."""
    if not prev or not sign:
        return logits
    hit = SLOTS == prev
    weights = np.exp(logits-logits.max())
    u, v = weights[hit].sum(), weights[~hit].sum()
    if not min(u, v):
        return logits
    delta = sign * ALPHA * min(u, v)
    return logits + np.where(hit, np.log1p(delta/u), np.log1p(-delta/v))


def check_rows(logits, prev):
    def prob(row):
        a = np.exp(row-row.max())
        return a / a.sum()
    raw = prob(logits)
    a, b = (prob(shift(logits, prev, sign)) for sign in (-1, 1))
    assert np.max(np.abs(.5*(a+b)-raw)) < 2e-13
    if prev:
        hit = SLOTS == prev
        p = raw[hit].sum()
        assert abs(b[hit].sum()-p-ALPHA*min(p, 1-p)) < 2e-13
    else:
        assert np.array_equal(a, raw) and np.array_equal(b, raw)


def draw(env, net, prev, seat, sign, noise):
    assert not env.ended and (env.mask == MASK).all()
    net.step(env.rows)
    logits = net.game_logits()[:, 256+BUTTONS].astype(np.float64)
    logits[seat] = shift(logits[seat], prev, sign)
    actions = np.zeros((2, 3), dtype=np.int32)
    actions[:, 1] = BUTTONS[(logits+noise[:, 256+BUTTONS]).argmax(1)]
    aim = net.game_logits(actions[:, 1])[:, :256]
    actions[:, 0] = (aim+noise[:, :256]).argmax(1)
    # Only hold=0 is legal. No post-sampling action rewrite; aim sees sampled jump+slot.
    return actions


def digest(env, net):
    d = hashlib.sha256()
    for part in (env.state.header, env.state.players, env.rows, env.mask, net.state):
        d.update(bytes(part))
    return d.digest()


def fixture(env, net, cfg, seed, idx, stats):
    rng = lambda stream: np.random.default_rng([KEY, seed, idx, stream])
    setup, seat = rng(0), idx % 2
    k = cfg['loadouts']
    if setup.random() < k['kits_share']:
        lineup = sum([setup.permutation(k['kits'][setup.integers(len(k['kits']))]).tolist() for _ in range(2)], [])
    else:
        lineup = setup.choice(k['pool'], 6).tolist()
    world = 408000000 + 1000*(seed-12401) + idx
    level, age = int(setup.choice(cfg['training_maps'])), int(setup.integers(1, 97))
    env.configure_loadouts(dict(k, pool=[], lineups=[lineup]))

    def reset():
        env.reset(world, level)
        assert sum(env.loadouts, []) == lineup and env.state.header.episode_ticks == 0

    start = time.process_time()
    reset()
    net.state.fill(0)
    prefix = []
    prev = 0
    for noise in rng(1).gumbel(size=(age+31, 2, 277)):
        actions = draw(env, net, prev, seat, 0, noise)
        env.step(actions)
        prefix.append(actions)
        prev = int(actions[seat, 1]) & ~1
        if env.ended or (len(prefix) >= age and prev):
            break
    stats['source_s'] += time.process_time()-start
    stats['source_steps'] += len(prefix)
    if env.ended or not prev:
        return
    assert env.state.header.episode_ticks == 4*len(prefix)
    state = net.state.copy()
    root = digest(env, net)
    # Fixed-row identity on the natural root as well as synthetic rows.
    net.step(env.rows)
    check_rows(net.game_logits()[seat, 256+BUTTONS].astype(np.float64), prev)
    stats['roots'] += 1
    signs = np.ones(WINDOW, dtype=int)
    control = rng(2).choice([-1, 1], WINDOW)
    control[0] = 1  # orient the unordered pair; remaining signs still iid
    schedules = (signs, -signs, control, -control, signs*0)
    for rep in (0, 1):
        start = time.process_time()
        tape = rng(3+rep).gumbel(size=(H, 2, 277))
        stats['suffix_s'] += time.process_time()-start
        firsts, duplicate = {}, (idx+rep)%5
        for branch in (0, 1, 2, 3, 4, duplicate):
            start = time.process_time()
            reset()
            for a in prefix:
                env.step(a)
            net.state[:] = state
            assert digest(env, net) == root
            stats['reset_s'] += time.process_time()-start
            stats['replayed_steps'] += len(prefix)
            stats['restarts'] += 1
            start = time.process_time()
            slot = prev
            trace = hashlib.sha256()
            for j, noise in enumerate(tape):
                sign = schedules[branch][j] if j < WINDOW else 0
                a = draw(env, net, slot, seat, sign, noise)
                if j == 0:
                    if branch in (2, 3):
                        assert np.array_equal(a, firsts[branch-2])
                    if firsts:
                        assert np.array_equal(a[1-seat], firsts[0][1-seat])
                    firsts[branch] = a
                env.step(a)
                slot = int(a[seat, 1]) & ~1
                if branch == duplicate:
                    trace.update(bytes(a))
                    trace.update(digest(env, net))
                if env.ended:
                    break
            stats['suffix_steps'] += j+1
            stats['suffix_s'] += time.process_time()-start
            if branch == duplicate:
                if 'prior_trace' in firsts:
                    assert firsts['prior_trace'] == trace.digest()
                    stats['exact_replays'] += 1
                firsts['prior_trace'] = trace.digest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(seed, expected):
    path = ART / f'renew_ab/direct_{seed}/checkpoints/policy-032768000.bin'
    assert sha(path) == expected['weights'] and sha(Path(str(path)+'.json')) == expected['sidecar']
    policy, meta = native_policy.load(path)
    policy.use_fast_path(value=True)
    cfg = meta['config']
    assert meta['learner_steps'] == 24576000 and cfg['seed'] == seed
    assert cfg['learner_delay_ticks'] == cfg['observation_delay_ticks'] == cfg['stocks'] == 0
    assert cfg['episode_ticks'] == 10800 and policy.actflags == 5 and policy.aim_ar
    assert not cfg['loadouts']['no_dup'] and not cfg['loadouts']['mirror_share']
    style = (ART/'renew_ab/direct_12401/style.bin').read_bytes()
    assert hashlib.sha256(style).hexdigest() == cfg['style']['sha256']
    net = native_policy.Stepper(policy, 2)
    stats = dict(roots=0, source_steps=0, source_s=0., replayed_steps=0, reset_s=0.,
                 restarts=0, suffix_steps=0, suffix_s=0., exact_replays=0)
    with Environment(KEY, cfg['training_maps'][0], cfg['episode_ticks'], delay=0, reward=cfg['reward']) as env:
        for seat in range(2):
            env.set_layout(seat, 4, policy.v4_shape['ablate'])
            env.set_actflags(seat, policy.actflags)
        assert env.install_style(style) == 1
        for idx in range(6):
            fixture(env, net, cfg, seed, idx, stats)
    assert stats['roots'] and stats['exact_replays'] == 2*stats['roots']
    return dict(weights=expected['weights'], sidecar=expected['sidecar'], **stats)


if __name__ == '__main__':
    test = np.random.default_rng(KEY+1)
    for scale in (0., 1., 10., 1000.):
        for prev in (0, 2, 4, 8):
            for row in test.normal(size=(64, 8))*scale:
                check_rows(row, prev)
    refs = json.loads((HERE.parent/'repeat_prior/report.json').read_text())
    libs = {k:sha(ART/k) for k in ('libbopl_sim.so', 'libbopl_research.so', 'libbopl_policy_eval.so')}
    assert libs == refs['libraries']
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(HOME=tmp, XDG_CACHE_HOME=tmp, TORCH_HOME=tmp)
        sys.path.insert(0, str(ROOT/'eval'))
        from environment import Environment, configure
        import native_policy
        configure(Path(tmp), ART/'libbopl_sim.so')
        results = {seed:run(seed, refs['results'][str(seed)]) for seed in (12401, 12402)}
        assert len(os.listdir('/proc/self/task')) == 1
    print(json.dumps(dict(libs=libs, source_sha=sha(Path(__file__)), numpy=np.__version__,
                          cpu_s=time.process_time(), panels=results), indent=2, allow_nan=False))
