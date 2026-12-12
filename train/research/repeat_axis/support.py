"""RA01: only necessary-event counts and diagnostics. No policy comparisons or direction estimates."""
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
resource.setrlimit(resource.RLIMIT_CPU, (830, 835))
from smoke import ART, ROOT, WINDOW, H, BUTTONS, SLOTS, draw, digest, sha, np

KEY, WANT, MAX_ATTEMPTS = 51182351, 1200, 1600
PANELS = (12401, 12402)
LIBS = ('libbopl_sim.so', 'libbopl_research.so', 'libbopl_policy_eval.so')


def inputs():
    files = [HERE/k for k in ('support.py', 'smoke.py', 'README.md', 'RA01.md', 'power.py', 'timing.json')]
    files += [ROOT/'eval'/k for k in ('environment.py', 'telemetry.py', 'layout.py', 'native_policy.py', 'evaluation_protocol.py')]
    files += [ROOT/'native/tools/reference.py', ROOT/'native/fixtures/movement.rep', ART/'renew_ab/direct_12401/style.bin']
    files += [ART/k for k in LIBS]
    for seed in PANELS:
        path = ART / f'renew_ab/direct_{seed}/checkpoints/policy-032768000.bin'
        files.extend((path, Path(str(path)+'.json')))
    return {str(p.relative_to(ROOT)):sha(p) for p in files}


def slot_flags(env, seat, index):
    s = env.state
    p = s.players[seat]
    slimes = [b for b in s.slimes[:s.header.slime_count] if b.owner == p.id and
              any(f & 1 and 0 < a <= 39 for f,a in zip(b.ability_flags,b.abilities))]
    if not slimes:
        return 0
    def priority(b):
        dx, dy = float(b.x)-float(p.x), float(b.y)-float(p.y)
        return (bool(b.flags & 8), dx*dx + dy*dy)
    return min(slimes, key=priority).ability_flags[index]


def reward_code(env, seat):
    # Twice the payoff difference from neutral. Matches elo_ladder's terminal flag rule.
    if not env.ended or env.state.header.flags & 2:
        return 0
    a, b = env.state.players[:2]
    return (1-2*seat)*(int(bool(a.flags & 2))-int(bool(b.flags & 2)))


def trial(env, net, cfg, seed, idx):
    def rng(stream):
        return np.random.default_rng([KEY, seed, idx, stream])
    setup, seat = rng(0), int(rng(5).integers(2))
    k = cfg['loadouts']
    if setup.random() < k['kits_share']:
        lineup = sum([setup.permutation(k['kits'][setup.integers(len(k['kits']))]).tolist() for _ in range(2)], [])
    else:
        lineup = setup.choice(k['pool'], 6).tolist()
    world = int(rng(6).integers(2**31))
    level, age = int(setup.choice(cfg['training_maps'])), int(setup.integers(1, 97))
    env.configure_loadouts(dict(k, pool=[], lineups=[lineup]))
    def reset():
        env.reset(world, level)
        assert sum(env.loadouts, []) == lineup and env.state.header.episode_ticks == 0
    reset()
    net.state.fill(0.)
    prefix = []
    prev = 0
    for noise in rng(1).gumbel(size=(age+31, 2, 277)):
        actions = draw(env, net, prev, seat, 0, noise)
        env.step(actions)
        prefix.append(actions)
        prev = int(actions[seat, 1]) & ~1
        if env.ended or (len(prefix) >= age and prev):
            break
    record = dict(idx=idx, seat=seat, world=world, age=len(prefix))
    if env.ended or not prev:
        return dict(record, skip='terminal' if env.ended else 'idle')
    assert env.state.header.episode_ticks == 4*len(prefix)
    state = net.state.copy()
    root = digest(env, net)
    sl = prev.bit_length()-2
    source_cast = bool(env.telemetry[seat, sl] > 0)
    flags = slot_flags(env, seat, sl)
    record.update(source_cast=source_cast, present=bool(flags & 1), ready=bool(flags & 4), active=bool(flags & 8))
    # Separate no-score probe of sampled jump/aim conditional on repeating the prior button slot.
    probe = rng(2).gumbel(size=(2, 277))
    probe[seat, 256+BUTTONS[SLOTS != prev]] = -np.inf
    action = draw(env, net, prev, seat, 0, probe)
    assert (int(action[seat, 1]) & ~1) == prev
    env.step(action)
    record.update(probe_cast=bool(env.telemetry[seat, sl] > 0))
    for rep in (0, 1):
        tape = rng(3+rep).gumbel(size=(H, 2, 277))
        pair = []
        for sign, label in ((1, 'plus'), (-1, 'minus')):
            reset()
            for a in prefix:
                env.step(a)
            net.state[:] = state
            assert digest(env, net) == root
            streak, slot = 1, prev
            for j, noise in enumerate(tape):
                action = draw(env, net, slot, seat, sign if j < WINDOW else 0, noise)
                if j == 0:
                    if sign == 1:
                        other = action[1-seat].copy()
                    else:
                        assert np.array_equal(action[1-seat], other)
                env.step(action)
                slot = int(action[seat, 1]) & ~1
                if j < WINDOW and slot == prev and streak == j+1:
                    streak += 1
                if env.ended:
                    break
            if rep == 0:
                record[label+'_nine'] = streak == 9
            pair.append(reward_code(env, seat))
        disagreement = pair[0] != pair[1]
        if rep == 0:
            record['first_diff'] = disagreement
            if not disagreement:  # exact: a zero delta on A kills both cross-fit directions
                record['support'] = False
                break
        else:
            record['support'] = disagreement
    return record


def run(seed, ref):
    path = ART / f'renew_ab/direct_{seed}/checkpoints/policy-032768000.bin'
    assert sha(path) == ref['weights'] and sha(Path(str(path)+'.json')) == ref['sidecar']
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
    records, n = [], 0
    with Environment(KEY, cfg['training_maps'][0], cfg['episode_ticks'], delay=0, reward=cfg['reward']) as env:
        for seat in range(2):
            env.set_layout(seat, 4, policy.v4_shape['ablate'])
            env.set_actflags(seat, policy.actflags)
        assert env.install_style(style) == 1
        for idx in range(MAX_ATTEMPTS):
            row = trial(env, net, cfg, seed, idx)
            records.append(row)
            if 'skip' not in row:
                n += 1
                if n % 300 == 0:
                    print(f'{seed=} {n=} cpu_s={time.process_time():.1f}', file=sys.stderr, flush=True)
                if n == WANT:
                    break
    return records


def cdf(n, p, k):
    if p == 1:
        return float(k == n)
    if not p:
        return 1.
    return math.fsum(math.exp(math.lgamma(n+1)-math.lgamma(x+1)-math.lgamma(n-x+1)
                     + x*math.log(p)+(n-x)*math.log1p(-p)) for x in range(k+1))


def summary(records):
    good = [r for r in records if 'skip' not in r]
    result = dict(attempted=len(records), eligible=len(good),
                  skipped={key:sum(r.get('skip') == key for r in records) for key in ('terminal','idle')})
    if len(good) != WANT:
        return result
    for key in ('seat','present','ready','active','source_cast','probe_cast','first_diff','support','plus_nine','minus_nine'):
        result[key] = sum(r[key] for r in good)
    result['active_or_probe'] = sum(r['active'] or r['probe_cast'] for r in good)
    for sign in ('plus','minus'):
        result[sign+'_nine_active_or_probe'] = sum(r[sign+'_nine'] and (r['active'] or r['probe_cast']) for r in good)
    k = result['support']
    lo, hi = 0., 1.
    for _ in range(60):
        mid = (lo+hi)/2
        if cdf(WANT, mid, k) > .025:
            lo = mid
        else:
            hi = mid
    result.update(q_upper_975=hi, gain_upper_pp=50*hi, p_at_q01=cdf(WANT,.01,k), reject=k<=5)
    return result


if __name__ == '__main__':
    def write(path, data):
        with path.open('x') as f:
            print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False), file=f)
    if sys.argv[1:] == ['freeze']:
        write(HERE/'freeze.json', inputs())
        sys.exit(0)
    assert sys.argv[1:] == ['run'] and not (HERE/'support.json').exists()
    frozen = json.loads((HERE/'freeze.json').read_text())
    assert frozen == inputs()
    assert cdf(WANT,.01,5) < .025 < cdf(WANT,.01,6)
    refs = json.loads((HERE/'timing.json').read_text())
    assert refs['libs'] == {k:sha(ART/k) for k in LIBS}
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(HOME=tmp, XDG_CACHE_HOME=tmp, TORCH_HOME=tmp)
        sys.path.insert(0, str(ROOT/'eval'))
        from environment import Environment, configure
        import native_policy
        configure(Path(tmp), ART/'libbopl_sim.so')
        assert len(os.listdir('/proc/self/task')) == 1
        records = {seed:run(seed, refs['panels'][str(seed)]) for seed in PANELS}
        assert len(os.listdir('/proc/self/task')) == 1
    assert frozen == inputs()
    report = {seed:summary(rows) for seed,rows in records.items()}
    digest_all = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    write(HERE/'support.json', dict(results=report, records_sha=digest_all, freeze=sha(HERE/'freeze.json'),
                                    cpu_s=time.process_time(), numpy=np.__version__))
    print(json.dumps(report, indent=2))
