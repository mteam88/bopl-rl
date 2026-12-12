"""Forced, fixed-history D0 actor readout audit. Prints JSON; no sampled games."""
import ctypes as C
import json
import os
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError('Run without -O: assertions check replay integrity')
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', RAYON_NUM_THREADS='1', BOPL4_ABLATE='112')
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SEEDS = (12201, 12202)
SWAPS = ('full', 'trunk_only', 'head_only')
FIELDS = ('joint_tv', 'button_tv', 'button_kl', 'conditional_aim_kl', 'non_tap', 'button_argmax_flips')


def basis():
    # bopl_aim.h: bin 0 has only a neutral logit. Columns 1..255 wrap the circle.
    angles = np.outer(np.arange(1, 5), np.arange(255) * (2 * np.pi / 255))
    out = np.zeros((9, 256))
    out[0, 0] = 1
    out[1::2, 1:] = np.cos(angles) / 2
    out[2::2, 1:] = np.sin(angles) / 2
    return out


BASIS = basis()


def probabilities(logits):
    # Last axis is the category; keep finite log probabilities even in the tails.
    shifted = logits - logits.max(axis=-1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    return np.exp(logp), logp


def distribution(row, mask):
    allowed = mask[256:272].astype(bool)
    assert mask[:256].all() and allowed.any() and mask[272]
    buttons, logb = probabilities(row[144:160][allowed])
    aim, loga = probabilities(row[:144].reshape(16, 9)[allowed] @ BASIS)
    hold, _ = probabilities(row[160:165][mask[272:].astype(bool)])
    return buttons, logb, buttons[:, None] * aim, loga, hold[1:].sum()


def compare(parent, other):
    b, logb, joint, loga, _ = parent
    q, logq, alt, logaim, non_tap = other
    return (0.5 * np.abs(joint - alt).sum(), 0.5 * np.abs(b - q).sum(),
            b @ (logb - logq), (joint * (loga - logaim)).sum(), non_tap,
            b.argmax() != q.argmax())


def actor_matrix(policy, layout):
    tensors = layout.policy_v4_tensors(policy.hidden, policy.num_layers, policy.aim_fourier,
                                       policy.aim_ar, **policy.v4_shape)
    offset = 0
    for name, (h, width) in tensors:
        if name == 'actor':
            assert (h, width) == (165, 512)
            return policy.weights[offset:offset+h*width].reshape(h, width).astype(np.float64)
        offset += layout.aligned(h * width)
    raise ValueError('missing actor matrix')


def decision(agent, nets, states, heads, errors, first):
    obs = agent.observation.copy()
    obs[4764:4812] = 0  # blank privileged fields; preserve geometry tail
    ys = []
    for i, net in enumerate(nets):
        raw, states[i], y, _ = net.step(obs, states[i])
        ys.append(y.astype(np.float64))
        row = ys[i] @ heads[i].T
        errors['actor_row'] = max(errors['actor_row'], float(np.abs(raw[:-1] - row).max()))
        if i == 0:
            # Force bypasses conditional resampling: the shim reports combo ZERO aim.
            err = float(np.abs(raw[144:165] - agent.logits[256:277]).max())
            errors['shim_parent_buttons_hold'] = max(errors['shim_parent_buttons_hold'], err)
        if first:
            # Cross-check the Fourier basis independently against the native decoder.
            aims = row[:144].reshape(16, 9) @ BASIS
            for combo, logits in enumerate(aims):
                native, _ = net.policy.game_logits(raw[None, :], [combo])
                err = float(np.abs(native[0, :256].numpy() - logits).max())
                errors['aim_openers'] = max(errors['aim_openers'], err)
    assert max(errors.values()) < 1e-3, errors
    parent = distribution(ys[0] @ heads[0].T, agent.mask)
    scores = [[compare(parent, distribution(ys[t] @ heads[h].T, agent.mask))
               for t, h in ((i, i), (i, 0), (0, i))] for i in range(1, len(nets))]
    return np.array(scores), parent[-1]


def replay(c, game, path, nets, heads, errors):
    m, inputs = c.decode(c.JOURNAL.parent / Path(game['replay']).name)
    for k, key in [('sha256', 'replay_sha256'), ('source', 'source_hash'), ('catalog', 'catalog_hash'),
                   ('level', 'map'), ('mode', 'game_mode'), ('stocks', 'stocks'), ('ticks', 'level_ticks')]:
        assert m[k] == game[key], (game['round'], k)
    assert not game['failed'] and game['agent_index'] == 1 and len(m['players']) == len(game['players']) == 2
    for i, (p, q) in enumerate(zip(m['players'], game['players'])):
        assert q['agent'] == (i == 1) and all(p[k] == q[k] for k in ('id', 'team', 'abilities', 'keyboard'))
    warm = game['warmup_ticks']
    assert warm == 240 and m['ticks'] == warm + game['ticks'] and not inputs['delay'][:, 1].any()
    assert not inputs[:warm]['angle'].any() and not inputs[:warm]['buttons'].any()
    states = [n.initial() for n in nets]
    total = np.zeros((len(SEEDS), len(SWAPS), len(FIELDS)))
    parent_non_tap, masked = 0., 0
    with c.ReplayWorld(m, '/dev/null', limit=m['ticks'] + 1, game=c.SIMS['q32'],
                       warmup_ticks=warm, check_identity=False) as w, c.Agent(path, players=2, player=1) as a:
        lib = a.lib
        lib.bopl_agent_set_map.argtypes = [C.c_void_p, C.c_uint32]
        lib.bopl_agent_set_map.restype = None
        lib.bopl_agent_force.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int]
        lib.bopl_agent_force.restype = None
        lib.bopl_agent_forced_fixed.argtypes = [C.c_void_p]
        lib.bopl_agent_forced_fixed.restype = C.c_int
        lib.bopl_agent_set_map(a.handle, m['level'])
        a.reset(game['seed'])
        assert a.is_policy and a.id == 'policy:' + game['agent_sha256'] and a.warmup_ticks == warm
        assert a.observation_delay == 0 and lib.bopl_agent_repeat(a.handle) == 4
        for tick, packet in enumerate(inputs[warm:]):
            assert not w.ended and w.state.header.episode_ticks == tick
            truth = int(packet['angle'][1]), int(packet['buttons'][1])
            if tick % 4 == 0:
                lib.bopl_agent_force(a.handle, *truth, 0)
            status, action = a.tick(w.state)
            assert not status and action == truth and a.decisions == tick // 4 + 1
            if tick % 4 == 0:
                assert not lib.bopl_agent_forced_fixed(a.handle) and a.decision == (*truth, 0)
                scores, non_tap = decision(a, nets, states, heads, errors, tick == 0)
                total += scores
                parent_non_tap += non_tap
                masked += int(not a.mask[256:272].all())
            w.step(list(zip(packet['angle'], packet['buttons'])))
        assert a.decisions == game['decisions'] and w.ended and not w.state.header.flags & (2 | 8)
        assert all(bool(p.flags & 2) == q['won_round'] for p, q in zip(w.state.players, game['players']))
    return total, parent_non_tap, masked


def main():
    sys.path.insert(0, str(ROOT))
    from train.research.mac_runtime import clock as c
    from train.research.rank_transfer.proxy import Proxy
    import layout, native_policy
    os.environ['BOPL_RL_FORM_BODY'] = '0'  # override clock's default before the first world reset
    library = c.ART / 'menu00/x01.so'
    games = list(map(json.loads, c.JOURNAL.read_text().splitlines()))
    assert len(games) == len({g['replay_sha256'] for g in games}) == 14
    assert {g['agent_sha256'] for g in games} == {c.digest(c.MODEL)}
    runs = [c.ART / f'zero_ab/base0_{s}/checkpoints' for s in SEEDS]
    ini = [p / 'policy-000000000.bin' for p in runs]
    ends = [p / 'policy-016384000.bin' for p in runs]
    deps = [Path(__file__), Path(c.__file__), c.JOURNAL, c.MODEL, c.AGENT, c.RESEARCH, c.SIMS['q32'], library,
            ROOT/'native/fixtures/movement.rep', ROOT/'native/tools/reference.py', ROOT/'train/bopl_aim.h',
            ROOT/'train/research/rank_transfer/proxy.py', ROOT/'train/research/rank_transfer/proxy.c']
    deps += [ROOT / 'eval' / f'{s}.py' for s in ('agent_shim', 'environment', 'evaluation_protocol', 'layout',
                                               'map_catalogue', 'map_set', 'native_policy', 'replay_data', 'telemetry')]
    deps += [p for file in ini + ends for p in (file, Path(str(file) + '.json'))]
    deps += [c.JOURNAL.parent / Path(g['replay']).name for g in games]
    def hashes():
        return {str(p.relative_to(ROOT)): c.digest(p) for p in deps}
    manifest = hashes()
    assert all(c.digest(p) == c.digest(c.MODEL) for p in ini)
    nets, heads = [], []
    for i, path in enumerate([ini[0], *ends]):
        policy, meta = native_policy.load(path, library=library)
        assert (policy.aim_fourier, policy.aim_ar, policy.obs_size, policy.v4_shape['ablate']) == (4, 1, 4836, 112)
        assert meta['config']['learner_delay_ticks'] == 0 and meta['config']['seed'] == SEEDS[max(0, i-1)]
        assert meta['learner_steps'] == (12_288_000 if i else 0)
        heads.append(actor_matrix(policy, layout))
        nets.append(Proxy(policy))
    errors = dict(actor_row=0., shim_parent_buttons_hold=0., aim_openers=0.)
    totals = np.zeros((len(SEEDS), len(SWAPS), len(FIELDS)))
    parent_mass, masked, rounds = 0., 0, []
    for g in games:
        scores, mass, n = replay(c, g, ini[0], nets, heads, errors)
        totals += scores
        parent_mass += mass
        masked += n
        rounds.append(dict(round=g['round'], decisions=g['decisions'],
                           button_tv=(scores[:, :, 1] / g['decisions']).round(8).tolist()))
    decisions = sum(g['decisions'] for g in games)
    ticks = sum(g['ticks'] for g in games)
    assert all(net.calls == decisions for net in nets) and (ticks, decisions) == (16543, 4144)
    assert hashes() == manifest
    def metrics(values):
        return {k: int(v) if k.endswith('flips') else float(v / decisions) for k, v in zip(FIELDS, values)}
    return dict(sha256=manifest, python=sys.version.split()[0], numpy=np.__version__, torch=native_policy.torch.__version__,
                delay=0, repeat=4, form_body=0, learner_steps=12_288_000, ticks=ticks, decisions=decisions,
                masked_button_decisions=masked, parent_non_tap=parent_mass / decisions, max_abs_error=errors,
                seeds=SEEDS, swaps=SWAPS, rounds=rounds,
                metrics={s: {name: metrics(row) for name, row in zip(SWAPS, rows)} for s, rows in zip(SEEDS, totals)})


if __name__ == '__main__':
    print(json.dumps(main(), allow_nan=False, indent=2, sort_keys=True))
