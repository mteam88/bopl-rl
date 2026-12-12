"""Opt-in evaluation only. No policy/trainer changes and no import-time patches."""
from pathlib import Path
from unittest.mock import patch

import torch
from history_gap import parity

HERE = Path(__file__).resolve().parent
SOURCES = (HERE/'gate.py', HERE/'README.md', Path(parity.__file__).resolve())
VERSION = 'strided-fp32-exact-v1'
PAIRS = 124
SLOTS = 2 * PAIRS


def _require(ok, reason):
    if not ok:
        raise ValueError('layout gate: ' + reason)


def _precision(device):
    _require(device in ('cpu', 'cuda') and not torch.is_autocast_enabled(device)
             and torch.get_float32_matmul_precision() == 'highest'
             and (device != 'cuda' or not torch.backends.cuda.matmul.allow_tf32), 'not strict FP32')


def load(gpu, path, *, device='cuda'):
    """Return a regular preloaded participant. Retain it for preflight AND scoring."""
    _precision(device)
    part = gpu.parse_participant(str(path), device=device, use_bf16=False)
    _require(part['kind'] == 'model' and part['path'] == str(Path(path).resolve()), 'participant')
    actor = parity.transposed(part['actor'])
    _require(not actor.use_bf16 and actor.set_dt == actor.policy.flat.dtype == torch.float32
             and actor.policy.flat.device.type == device and torch.isfinite(actor.policy.flat).all(),
             'invalid actor')
    actor.layout_gate = VERSION
    return dict(part, actor=actor)


def _exact(name, got, want):
    _require(got.dtype == want.dtype == torch.float32 and torch.isfinite(got).all()
             and torch.equal(got, want), name)


class _Tap:
    """Capture the actor GEMM result before the sampled conditional gather."""
    def __init__(self, weight):
        self.weight = weight

    def __rmatmul__(self, y):
        self.raw = y @ self.weight
        return self.raw


class _Seat:
    """Independent reference carry per seat; fixtures never recycle a slot."""
    def __init__(self, gpu, actor):
        _require(getattr(actor, 'layout_gate', None) == VERSION, 'unconverted participant')
        self.gpu, self.actor = gpu, actor
        self.steps = 0

    def init_state(self, slots):
        _require(slots == SLOTS and not hasattr(self, 'carry'), 'slot count or reuse')
        self.carry = self.actor.policy.initial(slots)
        return self.actor.init_state(slots)

    @torch.inference_mode()
    def act(self, obs, mask, state, *, temperature, gen):
        _require(len(obs) == SLOTS and tuple(temperature) == (1., 1., 1.)
                 and torch.isfinite(obs).all() and mask.dtype == torch.uint8, 'inputs')
        _exact('incoming state', state, self.carry)
        policy = self.actor.policy
        raw, hidden = policy.step_raw(obs, self.carry)
        calls = []
        sampler = self.gpu._sample_categorical

        def trace(logits, allowed, temp, gen):
            _require(temp == 1. and allowed.dtype == torch.bool, 'sampler settings')
            calls.append((logits, allowed))
            return sampler(logits, allowed, temp, gen)

        tap = _Tap(self.actor.w_actor_t)
        with patch.object(self.gpu, '_sample_categorical', trace), patch.object(self.actor, 'w_actor_t', tap):
            actions, updated = self.actor.act(obs, mask, state, temperature=temperature, gen=gen)
        buttons, hold, aim = calls
        actual, allowed = [torch.cat(x, dim=1) for x in zip(aim, buttons, hold)]
        _require(torch.equal(allowed, mask != 0), 'sampling masks')
        # The separate critic is never run by Fast. If value is part of the
        # actor GEMM, include that row too; otherwise compare every actor row.
        _exact('raw', tap.raw, raw[:, :policy.width] if policy.shape['critic_dim'] else raw)
        expected, _ = policy.game_logits(raw, buttons=actions[:, 1])
        _exact('decoded', actual, expected)
        _exact('hidden', updated, hidden)
        self.carry = hidden
        self.steps += 1
        return actions, updated


def validate(record, a_id, b_id, base, *, device='cuda'):
    """Replay receipt validation offline, with identities from the panel manifest."""
    steps = record['steps_per_seat']
    _require(type(steps) is int and 2 <= steps <= 64 and type(record['rows']) is int
             and type(record['max_abs']) is float and record == dict(
                 gate=VERSION, a=a_id, b=b_id, seed=base, device=device, steps_per_seat=steps,
                 rows=2*SLOTS*steps, max_abs=0.), 'invalid receipt')


def preflight(h, pa, pb, base, *, device='cuda'):
    """Unscored H01 random fixture, exact checks on both preloaded actors."""
    _precision(device)
    ids = [h.identify(Path(p['path'])) for p in (pa, pb)]
    seats = [_Seat(h.gpu, p['actor']) for p in (pa, pb)]
    opts = dict(h.settings('random', base), pairs=PAIRS, n_slots=SLOTS, max_ticks=256, device=device)
    _require(opts['seed_base'] == base and not opts['use_bf16'] and opts['delay_a'] == opts['delay_b'] == 0,
             'fixture settings')
    result = h.gpu.evaluate_matchup(pa['path'], pb['path'], pa_loaded=dict(pa, actor=seats[0]),
                                    pb_loaded=dict(pb, actor=seats[1]), **opts)
    _require(result['delay_a'] == result['delay_b'] == 0 and result['games'] == SLOTS
             and result['pairs'] == PAIRS and seats[0].steps == seats[1].steps, 'incomplete fixture')
    steps = seats[0].steps
    record = dict(gate=VERSION, a=ids[0], b=ids[1], seed=base, device=device, steps_per_seat=steps,
                  rows=2*SLOTS*steps, max_abs=0.)
    validate(record, *ids, base, device=device)
    return record
