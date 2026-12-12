"""Exact policy change at fixed recorded histories, not closed-loop play."""
from contextlib import ExitStack
import ctypes as C
import json
import math
import os
from pathlib import Path
import sys
import tempfile

for name in list(os.environ):
    if name.startswith('BOPL_'):
        del os.environ[name]
os.environ.update(BOPL_RL_NO_RECORD='1', BOPL_RL_ABILITY_SPAWNS='0', BOPL_QUIET_OVERFLOW='1')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'action_support'))
import probe as support
from probe import c, np
assert os.environ["BOPL_RL_FORM_BODY"] == "0"


def policies(tmp):
    src = c.SIDECAR.read_text()
    meta = json.loads(src)
    assert meta['aim_ar'] == meta['config']['aim_ar'] == 1
    assert meta['weights_sha256'] == c.digest(c.MODEL)
    for renewable in (0, 1):
        path = tmp/f'd0_{renewable}.bin'
        path.symlink_to(c.MODEL)
        edits = dict(learner_delay_ticks=0, observation_delay_ticks=0, single_slot_only=0,
                     no_idle_hold=0, renewable_hold=renewable)
        meta['config'].update(edits)
        text = json.dumps(meta)
        # The native parser takes the first occurrence, not the config subtree.
        assert all(text.count(json.dumps(k)) == 1 for k in edits)
        Path(str(path)+'.json').write_text(text)
        yield path


def mass(logits, subset):
    x = np.asarray(logits, np.float64)
    assert np.isfinite(x).all()
    weights = np.exp(x-x.max())
    return math.fsum(weights[subset])/math.fsum(weights)


def shift(buttons, durations, release):
    # On the common support, conditional buttons and conditional aim are
    # identical. Sum the two exclusive tails directly, never 1 - rounded p.
    repeat = mass(buttons, (np.arange(16) & release) != 0)
    longer = mass(durations, slice(1, None))
    return repeat, longer, max(repeat, longer)


def make(stack, path, game):
    a = stack.enter_context(c.Agent(path, players=2, player=1))
    lib = a.lib
    lib.bopl_agent_forced_fixed.argtypes = [C.c_void_p]
    lib.bopl_agent_set_map.argtypes = [C.c_void_p, C.c_uint32]
    lib.bopl_agent_force.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int]
    lib.bopl_agent_set_map.restype = lib.bopl_agent_force.restype = None
    lib.bopl_agent_set_map(a.handle, game['map'])
    a.reset(game['seed'])
    assert a.id == 'policy:'+game['agent_sha256'] and a.observation_delay == 0
    assert a.warmup_ticks == 240 and lib.bopl_agent_repeat(a.handle) == 4
    return a


def uniforms(seed):
    mask = 2**64-1
    state = seed*7+1
    while True:
        state = (state+0x9E3779B97F4A7C15) & mask
        z = ((state ^ (state >> 30))*0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27))*0x94D049BB133111EB) & mask
        yield ((z ^ (z >> 31)) >> 11) / 2**53


def draw(u, logits, mask):
    # Native subtracts in f32 and accumulates exp in f64, in index order.
    legal = np.flatnonzero(mask)
    best = max(logits[legal])
    weights = [math.exp(float(logits[i]-best)) for i in legal]
    total = 0.
    for w in weights:
        total += w
    upto, acc = u*total, 0.
    for i, w in zip(legal, weights):
        acc += w
        if upto < acc:
            return i
    return legal[-1]


def sampler_check(paths, game, wires):
    # Unforced control. World stays recorded; histories here are sampled.
    for path in paths:
        with ExitStack() as stack:
            a = make(stack, path, game)
            rng = uniforms(game['seed'])
            for t, wire in enumerate(wires[:64]):
                status, packet = a.tick(wire)
                assert status == 0
                if t % 4:
                    continue
                b, ang, h = [draw(next(rng), a.logits[s], a.mask[s]) for s in
                             (slice(256,272), slice(256), slice(272,277))]
                assert (ang, b, h) == a.decision and packet == (ang,b)
    return (min(len(wires),64)+3)//4


def measure(paths, game, row):
    inputs, bows, events, wires = row
    packets = inputs[:,1]
    triggered = {(t//4, 2 << slot) for t,slot in events[1]}
    obs = []
    prev = 0
    with ExitStack() as stack:
        old, new = [make(stack, path, game) for path in paths]
        for t, wire in enumerate(wires):
            j = t//4
            packet = (int(packets['angle'][t]), int(packets['buttons'][t]))
            for a in (old,new):
                if t%4 == 0:
                    a.lib.bopl_agent_force(a.handle, *packet, 0)
                assert a.tick(wire) == (0,packet) and a.decisions == j+1
            if t%4:
                continue
            for a in (old,new):
                assert a.decision == (*packet,0) and not a.lib.bopl_agent_forced_fixed(a.handle)
                assert np.all(a.mask[:256] == 1)
            release = prev & int(bows[1,j])
            assert np.array_equal(old.mask[256:272], (np.arange(16)&release)==0)
            assert old.mask[272:].tolist() == [1]*5 and np.all(new.mask[256:272] == 1)
            assert new.mask[272:].tolist() == [1,0,0,0,0]
            for x,y in ((old.observation,new.observation), (old.logits,new.logits)):
                assert np.isfinite(x).all() and np.array_equal(x,y)
            active = any((j-1, bit) in triggered and release & bit for bit in (2,4,8))
            kind = 'after_activation' if active else 'other_release' if release else 'unchanged_buttons'
            obs.append((kind, *shift(old.logits[256:272], old.logits[272:277], release)))
            prev = packet[1]
    assert len(obs) == game['decisions']
    return obs


def describe(rows):
    out = {}
    for label in ('all','after_activation','other_release','unchanged_buttons'):
        group = [r for r in rows if label == 'all' or r[0] == label]
        out[label] = dict(n=len(group), repeat_sum=math.fsum(r[1] for r in group),
                          repeat_max=max((r[1] for r in group), default=None),
                          repeat_over_half=sum(r[1]>.5 for r in group),
                          longer_sum=math.fsum(r[2] for r in group),
                          tv_sum=math.fsum(r[3] for r in group))
    return out


def main():
    games = list(map(json.loads, c.JOURNAL.read_text().splitlines()))
    assert len(games) == len({g['replay_sha256'] for g in games}) == 14
    files = [c.JOURNAL, c.MODEL, c.SIDECAR, c.SIMS['q32'], c.AGENT, c.RESEARCH,
             Path(support.__file__), HERE.parent/'action_support/support.c', Path(c.__file__),
             c.ROOT/'eval/agent_shim.py', c.ROOT/'train/bopl_agent.c', c.ROOT/'train/bopl_puffer.h',
             c.ROOT/'train/bopl_aim.h', c.ROOT/'train/policy_eval.c', Path(__file__).resolve()]
    def hashes():
        return {str(p.relative_to(c.ROOT)):c.digest(p) for p in files}
    report = dict(sha256=hashes(), games=[], sampled_checks_per_arm=0)
    rows = []
    with tempfile.TemporaryDirectory() as d:
        paths = list(policies(Path(d)))
        lib = support.build(Path(d))
        for g in games:
            assert not g['failed'] and len(g['players']) == 2
            replay = support.replay(lib, g, c.JOURNAL.parent/Path(g['replay']).name, True)
            assert replay is not None
            report['sampled_checks_per_arm'] += sampler_check(paths, g, replay[3])
            obs = measure(paths, g, replay)
            rows.extend(obs)
            report['games'].append(dict(round=g['round'], **describe(obs)))
    assert hashes() == report['sha256'] and len(rows) == 4144
    print(json.dumps(dict(report, total=describe(rows)), indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
