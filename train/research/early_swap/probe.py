"""One q32 counterfactual quartet, no scheduling, file writes, scoring pipeline or CLI."""
from bisect import bisect_right
from hashlib import sha256
from itertools import accumulate
import math
import os
from pathlib import Path
from struct import pack
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT/'native/artifacts/rl'
sys.path.insert(0, str(ROOT/'eval'))
import layout

ARMS = ('BB', 'BR', 'RB', 'RR')
CUT, LIMIT = 600, 10800
WORD = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
TRUTH = slice(layout.V4_PRIVILEGED_OFFSET, layout.V4_OBS_SIZE)


def uniform(state):
    # bopl_agent.c, NOT the search sampler (which adds 0.5 to the top 53 bits).
    x = (state + GAMMA) & WORD
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & WORD
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & WORD
    return ((x ^ (x >> 31)) >> 11) / (1 << 53)


def head(logits, mask, state):
    allowed = np.flatnonzero(mask)
    if not len(allowed):
        raise ValueError('empty action mask')
    x = logits[allowed]
    # FP32 subtraction, libm double exp, left-to-right FP64 sum, strict u < acc.
    cdf = list(accumulate(map(math.exp, (x - x.max()).tolist())))
    i = bisect_right(cdf, uniform(state) * cdf[-1])
    return int(allowed[min(i, len(allowed)-1)])


def decision(net, obs, mask, state):
    net.step(obs[None, :])
    logits = net.game_logits(0)[0]
    b = head(logits[256:272], mask[256:272], state)
    logits = net.game_logits(b)[0]
    a = head(logits[:256], mask[:256], state + GAMMA)
    h = head(logits[272:], mask[272:], state + 2*GAMMA)
    return a, b, h


class Tail:
    """Independent check of the shared legacy latch, including across the splice."""
    def __init__(self):
        self.buttons = self.left = 0
        self.runs = [0]*4

    def check(self, obs, mask):
        p = layout.V4_PREVIOUS_OFFSET
        bits = [(self.buttons >> j) & 1 for j in range(4)]
        assert obs[p+3:p+12].tolist() == bits + [self.left/16] + [min(n/16, 1) for n in self.runs]
        assert mask[272:].tolist() == [1] + [int(not self.left)]*4
        if self.left:
            assert np.flatnonzero(mask[256:272]).tolist() == [self.buttons]

    def apply(self, packet):
        _, b, h = packet
        if self.left:
            assert (b, h) == (self.buttons, 0)
            self.left -= 1
        else:
            self.buttons, self.left = b, layout.HOLD_LENGTHS[h]-1
        self.runs = [n+1 if b & (1 << j) else 0 for j, n in enumerate(self.runs)]


def leg(env, nets, side, sampler, arm, guard, wire):
    """nets = (fresh B, fresh R, fresh B rival); env is already reset at D0."""
    assert __debug__ and arm in ARMS and side in (0, 1) and 0 < sampler < 2**32
    assert len(nets) == len({id(net) for net in nets}) == 3 and not any(net.state.any() for net in nets)
    n, boundary = 0, None
    tails = [Tail(), Tail()]
    digest = sha256(pack('<BI', side, sampler))
    actions = np.empty((2, 3), np.float32)
    while not env.ended:
        if n % 32 == 0:
            guard()
        tick = 4*n
        assert env.state.header.episode_ticks == tick < LIMIT
        obs, masks = env.rows.copy(), env.mask.copy()
        obs[:, TRUTH] = 0  # retain geo_ext AFTER the privileged block
        for i in range(2):
            assert obs[i, 2] == np.float32(tick / LIMIT)
            tails[i].check(obs[i], masks[i])
        # Indexed draws make all arms consume the same three variates per physical
        # seat per decision, including singleton masks. Only env.step owns history.
        clocks = [(7*sampler + i + 3*n*GAMMA) & WORD for i in range(2)]
        digest.update(pack('<IQQ', tick, *clocks))
        digest.update(wire(env.state))
        digest.update(obs)
        digest.update(masks)
        packets = []
        for net, i in zip(nets, (side, side, 1-side)):
            packet = decision(net, obs[i], masks[i], clocks[i])
            digest.update(net.state)
            digest.update(pack('<BBB', *packet))
            packets.append(packet)
        if tick == CUT:
            boundary = digest.hexdigest()  # includes first post-cut proposals; before routing
        active = arm[0] if tick < CUT else arm[1]
        chosen = packets[0 if active == 'B' else 1]
        actions[side] = chosen
        actions[1-side] = packets[2]
        tails[side].apply(chosen)
        tails[1-side].apply(packets[2])
        digest.update(actions)
        env.step(actions)
        digest.update(env.telemetry)
        n += 1
    digest.update(wire(env.state))
    h = env.state.header
    assert 0 < h.episode_ticks <= LIMIT and (h.episode_ticks+3)//4 == n
    assert h.flags in (5, 7) and (h.flags == 7) == (h.episode_ticks == LIMIT)
    flags = [p.flags for p in env.state.players[:2]]
    won = [bool(x & 2) for x in flags]
    score = .5 if h.flags == 7 or won[0] == won[1] else int(won[side])
    return dict(ticks=h.episode_ticks, flags=h.flags, players=flags, score=score,
                overflow=env.observation_overflow, boundary=boundary, trace=digest.hexdigest())


def validate(group):
    assert set(group) == set(ARMS)
    for first in 'BR':
        a, b = (group[first+last] for last in 'BR')
        assert a['boundary'] == b['boundary'], 'shared-prefix drift'
        for row in (a, b):
            assert (row['boundary'] is None) == (row['ticks'] <= CUT)
        if a['boundary'] is None:
            assert a == b, 'different outcomes before switch'


SHIM = ART/'libbopl_agent.so'
BINDING = ART/'libbopl_research.so'
SIM = ROOT/'native/target-q32/release/libbopl_sim.so'
BASE = ART/'v5_h512_142b/v5-142b-ema.bin'
RESPONDERS = {s: ART/f'response01/close-brawl_{s}/train/checkpoints/policy-491520000.bin'
              for s in (12881, 13137)}
PINS = {
    SHIM: '6b1d6499329076f170b04b7665f24565de08c2e8b04ae8870fab94db23f0b61e',
    BINDING: '99e617f3b087b9ab799a067ec72c57987c2e758b7e4505824603e9b7a4dd0a00',
    SIM: '4a955ebe9fa1cf50a8dbc12112f7c4b82e35dcf65cad092246c4ed89094f34da',
    ROOT/'native/fixtures/movement.rep': '813fda56cec79199cb3930c12c081352c7f80d8f15483983d9ff8f1e7595e7eb',
    Path(f'{BASE}.json'): 'e91f1a1152d2cdce13b6c0950aeaf4fc1465be657d8cffef100521318ac5009f',
    Path(f'{RESPONDERS[12881]}.json'): 'c836158d75d4aae60e795bf3745640a64878259e4e24d36477b58558179d4ac0',
    Path(f'{RESPONDERS[13137]}.json'): '9ee9152068489f5dbd15a2d8f7054fa36d90b05fe5d7d33819f2e95446b763bc',
}


def setup(logs, guard):
    """Dedicated clean CPU worker only. Return a function, not an experiment runner."""
    if not __debug__ or not sys.dont_write_bytecode or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('use -B, assertions, CUDA hidden')
    guard()
    for path, pin in PINS.items():
        assert sha256(path.read_bytes()).hexdigest() == pin, path
    assert 'environment' not in sys.modules and not any(k.startswith('BOPL') for k in os.environ)
    os.environ.update(BOPL_RESEARCH_LIBRARY=str(BINDING), BOPL_RL_BACKEND='rust',
                      BOPL_RL_FORM_BODY='1', BOPL_RL_NO_RECORD='1', BOPL_RL_ABILITY_SPAWNS='0',
                      BOPL_RL_INPROC_SPARE='0', BOPL_QUIET_OVERFLOW='1')
    import native_policy as native
    import environment
    from agent_shim import state_bytes
    environment.configure(logs, SIM)
    assert Path(environment.LIB._name).resolve() == BINDING.resolve()
    models = {}
    for name, path in {0: BASE, **RESPONDERS}.items():
        m, _ = native.load(path, library=SHIM)  # load verifies weights against pinned metadata
        assert (m.hidden, m.num_layers, m.obs_size, m.aim_ar, m.aim_fourier) == (512, 1, 4836, 1, 4)
        assert not m.actflags and native.writer_ablation(m) == 112
        models[name] = m.use_fast_path(value=False)  # transposed, no critic; rejects fast-math builds

    def quartet(*, responder, side, level, world, sampler, mine, theirs):
        assert responder in RESPONDERS and side in (0, 1) and 0 <= level < 124
        assert all(type(v) is int and 0 < v < 2**32 for v in (world, sampler))
        kits = [list(mine), list(theirs)][::1-2*side]
        assert all(len(k) == 3 and all(a in range(2, 39) and a not in (12, 15) for a in k) for k in kits)
        lineup = dict(fixed=[2, 4, 14], pool=[], lineups=[sum(kits, [])], no_dup=False, mirror_share=0.)
        group = {}
        for arm in ARMS:
            guard()
            assert environment.selected_game().resolve() == SIM.resolve() and os.environ['BOPL_RL_FORM_BODY'] == '1'
            with environment.Environment(seed=world, map_id=level, delay=0, limit=LIMIT, loadouts=lineup) as env:
                assert env.loadouts == kits and [p.id for p in env.state.players[:2]] == [1, 2]
                assert env.state.header.warmup_ticks == 240
                for i in range(2):
                    env.set_actflags(i, 0)
                    env.set_layout(i, 4, ablate=112)
                nets = [native.Stepper(models[i]) for i in (0, responder, 0)]
                group[arm] = leg(env, nets, side, sampler, arm, guard, state_bytes)
                env.check()
        validate(group)
        guard()
        return group
    return quartet
