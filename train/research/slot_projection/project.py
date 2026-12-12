"""S0 (chord rows copied onto singles + single-slot mask) vs B on forced D0 histories.

Reuses the audited actor_drift replay unchanged (asserts its whole report). No sampled games.
"""
import json
import os
from pathlib import Path
import resource
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from train.research.actor_drift import probe
from train.research.actor_drift.probe import BASIS, np, probabilities

BITS = (2, 4, 8)
CODES = np.arange(16)
PRESSED = CODES & 14
SINGLE = (PRESSED & (PRESSED - 1)) == 0          # 0, jump and the six one-slot codes
REQUEST = PRESSED != 0
JUMP = (CODES & 1).astype(bool)
DONOR = np.where(REQUEST & SINGLE, 14 + (CODES & 1), CODES)   # HS01: s <- 14, s+1 <- 15
# eval/telemetry.py keeps legacy names; the simulator increments ability_activations[slot] (mod.rs:318).
COUNTERS = ('dash_activations', 'bow_activations', 'platform_activations')
S4 = {'s3_parent': 'v5_h512_s3/anneal_3b/checkpoints/policy-4000055296-ema.bin',
      's4_revived_init': 'v5_h512_s4/init_revived.bin',
      's4_plus_1.0B': 'v5_h512_s4/run/checkpoints/policy-1333395456-ema.bin'}


def s0_actor(actor):
    """(edited 165 x H matrix, changed row indices). FABLE_GENERALIST.md 'The intervention'."""
    assert actor.shape[0] == 165
    out = actor.copy()
    for s in BITS:
        for j in (0, 1):
            out[144+s+j] = actor[144+14+j]
            out[9*(s+j):9*(s+j)+9] = actor[9*(14+j):9*(14+j)+9]
    return out, np.flatnonzero((out != actor).any(1))


def s0_row(row):
    """The same edit applied to one decision's 165 logits (the actor has no bias)."""
    out = row.copy()
    out[144:160] = row[144:160][DONOR]
    out[:144] = row[:144].reshape(16, 9)[DONOR].ravel()
    return out


def single_mask(mask):
    """bopl_mask_controls with BOPL_ACTFLAG_SINGLE_SLOT: a locked hold returns before the filter."""
    mask = np.asarray(mask, bool)
    return mask.copy() if mask.sum() == 1 else mask & SINGLE


def target(code, ready):
    """Single code that keeps jump and the slot the priority scan would enter (first ready pressed).
    A request covering no ready slot maps to its lowest pressed slot, which is then unready too."""
    pressed = code & 14
    if not pressed:
        return code
    covered = pressed & sum(ready)
    pick = covered or pressed
    return (code & 1) | (pick & -pick)


def joint(row, mask):
    """(16 x 256) button-and-aim probabilities; illegal buttons are exact zeros."""
    out = np.zeros((16, 256))
    p, _ = probabilities(row[144:160][mask])
    aim, _ = probabilities(row[:144].reshape(16, 9)[mask] @ BASIS)
    out[mask] = p[:, None] * aim
    return out


def project(b, ready):
    """Teacher marginal projection of B's joint onto single codes. An offline target only."""
    out = np.zeros_like(b)
    for code in np.flatnonzero(b.sum(1) > 0):
        out[target(int(code), ready)] += b[code]
    return out


def project_uniform(b, ready, mask):
    """Second offline target: B's request, jump, aim and ready-cast timing; slot uniform over ready legal singles."""
    out = np.zeros_like(b)
    for code in np.flatnonzero(b.sum(1) > 0):
        code = int(code)
        picks = [code & 1 | bit for bit in ready if mask[code & 1 | bit]] if code & 14 & sum(ready) else []
        for single in picks or [target(code, ready)]:
            out[single] += b[code] / max(1, len(picks))
    return out


def outcome(p, ready):
    """[no request, request covering no ready slot, ready-first slot 1, 2, 3]. A proxy, not a cast."""
    out = np.zeros(5)
    for code, mass in enumerate(p):
        covered = code & 14 & sum(ready)
        out[0 if not code & 14 else 1 if not covered else 1 + (covered & -covered).bit_length() - 1] += mass
    return out


def tv(p, q):
    return .5 * float(np.abs(p - q).sum())


def kl(p, q):
    keep = p > 0
    assert (q[keep] > 0).all()
    return float((p[keep] * (np.log(p[keep]) - np.log(q[keep]))).sum())


def entropy(p):
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def measure(row, mask, ready):
    """Per-decision drift of S0 and of the projection T from B. mask is the recorded legacy mask."""
    mask = np.asarray(mask, bool)
    b = joint(row, mask)
    s = joint(s0_row(row), single_mask(mask))
    t = b.copy() if mask.sum() == 1 else project(b, ready)
    assert not t[~single_mask(mask)].any() and abs(t.sum() - 1) < 1e-9
    pb, ps, pt = b.sum(1), s.sum(1), t.sum(1)
    cells = lambda p: np.array([p[(REQUEST == r) & (JUMP == j)].sum() for r in (0, 1) for j in (0, 1)])
    ob, os_, ot = outcome(pb, ready), outcome(ps, ready), outcome(pt, ready)
    assert np.allclose(cells(pb), cells(pt)) and np.allclose(ob, ot)
    assert np.allclose(b[REQUEST].sum(0), t[REQUEST].sum(0))
    rb, rs = pb[REQUEST].sum(), ps[REQUEST].sum()
    out = dict(req_b=rb, req_s=rs, jump_b=pb[JUMP].sum(), jump_s=ps[JUMP].sum(),
               req_jump_tv=tv(cells(pb), cells(ps)), outcome_tv=tv(ob, os_),
               cast_b=ob[2:].sum(), cast_s=os_[2:].sum(), dud_b=ob[1], dud_s=os_[1],
               button_tv=tv(pt, ps), button_kl=kl(pt, ps), joint_tv=tv(t, s), joint_kl=kl(t, s),
               mass_b_14_15=pb[14:].sum(), mass_b_other_chords=pb[~SINGLE][:-2].sum(),
               mass_b_singles=pb[SINGLE & REQUEST].sum(),
               mass_b_multi_ready=sum(m for c, m in enumerate(pb) if bin(c & 14 & sum(ready)).count('1') > 1))
    # Request odds: how far S0 moves the timing of any ability press.
    eps = 1e-300
    if mask.sum() > 1:
        u = project_uniform(b, ready, mask)
        pu, ou = u.sum(1), outcome(u.sum(1), ready)
        assert not u[~single_mask(mask)].any() and np.allclose(cells(pb), cells(pu)) and np.allclose(b[REQUEST].sum(0), u[REQUEST].sum(0))
        assert np.allclose(ob[:2], ou[:2]) and np.isclose(ob[2:].sum(), ou[2:].sum())
        out.update(uniform_button_tv=tv(pu, ps), uniform_button_kl=kl(pu, ps), uniform_joint_tv=tv(u, s),
                   uniform_joint_kl=kl(u, s), priority_vs_uniform_tv=tv(t, u))
    out['req_logit_shift'] = float(np.log((rs+eps)/(1-rs+eps)) - np.log((rb+eps)/(1-rb+eps))) if 0 < rb < 1 and 0 < rs < 1 else 0.
    if rb > 0 and rs > 0:
        ab, as_ = b[REQUEST].sum(0)/rb, s[REQUEST].sum(0)/rs
        out.update(aim_req_tv=tv(ab, as_), neutral_b=ab[0], neutral_s=as_[0])
        # Aim of the slot that fires: B's (= T's) aim for each projected single vs S0's block for that single.
        out['aim_slot_tv'] = sum(pt[c]/rb * tv(t[c]/pt[c], s[c]/ps[c]) for c in np.flatnonzero(REQUEST & (pt > 0)))
    if len(ready) >= 2 and ob[2:].sum() > 0 and os_[2:].sum() > 0:
        low = min(ready).bit_length()
        for name, o in (('b', ob), ('s', os_)):
            q = o[2:] / o[2:].sum()
            out[f'slot_entropy_{name}'] = entropy(q)
            out[f'slot_lowest_{name}'] = o[low] / o[2:].sum()
    return {k: float(v) for k, v in out.items()}, pb, ob, os_


def describe(values, weights=None):
    v = np.asarray(values, float)
    out = dict(n=len(v), mean=float(v.mean()), q05_50_95=np.quantile(v, [.05, .5, .95]).tolist())
    if weights is not None:
        w = np.asarray(weights, float)
        out['weighted_by_b_request'] = float((v * w).sum() / w.sum())
    return out


CONDITIONAL = ('aim_req_tv', 'aim_slot_tv', 'neutral_b', 'neutral_s')


def table(rows):
    out = dict(n=len(rows), rounds=len({r.game for r in rows}))
    for key in sorted({k for r in rows for k in r.m}):
        sub = [r for r in rows if key in r.m]
        out[key] = describe([r.m[key] for r in sub], [r.m['req_b'] for r in sub] if key in CONDITIONAL else None)
    return out


def by_round(rows, key):
    games = sorted({r.game for r in rows})
    means = [float(np.mean([r.m[key] for r in rows if r.game == g])) for g in games]
    loo = [float(np.mean([r.m[key] for r in rows if r.game != g])) for g in games]
    return dict(round_min_max=[min(means), max(means)], leave_one_round_out_min_max=[min(loo), max(loo)])


def slot_choice(pairs):
    """Mass-weighted slot split of proxy casts over (outcome, ready) decisions with >=2 ready slots."""
    cast = sum(o[2:].sum() for o, _ in pairs)
    spread = sum(o[2:].sum() * entropy(o[2:] / o[2:].sum()) for o, _ in pairs if o[2:].sum() > 0)
    return dict(n=len(pairs), mean_cast=float(cast / len(pairs)), lowest_ready_share=float(sum(o[min(r).bit_length()] for o, r in pairs) / cast),
                slot_share=[float(sum(o[i] for o, _ in pairs) / cast) for i in (2, 3, 4)], mean_entropy_nats=float(spread / cast))


def summarize(records):
    free = [r for r in records if r.mask.sum() > 1]
    report = dict(decisions=len(records), latched=len(records) - len(free),
                  latched_on_chord=sum(not SINGLE[r.buttons] for r in records if r.mask.sum() == 1),
                  release_masked=sum(1 < r.mask.sum() < 16 for r in records),
                  no_inventory=sum(not r.inventory for r in records),
                  recorded_requests=sum(bool(r.buttons & 14) for r in records),
                  recorded_chords=sum(not SINGLE[r.buttons] for r in records),
                  free_ready_counts=[sum(len(r.ready) == k for r in free) for k in range(4)])
    eligible = [r for r in records if r.buttons & 14 and sum(r.mask[b | (r.buttons & 1)] for b in r.ready) >= 2]
    groups = dict(all_free=free, recorded_request_free=[r for r in free if r.buttons & 14], eligible=eligible)
    groups.update({f'free_ready_{k}': [r for r in free if len(r.ready) == k] for k in range(4)})
    report['groups'] = {k: table(v) for k, v in groups.items() if v}
    report['dispersion_all_free'] = {k: by_round(free, k) for k in
                                     ('req_b', 'req_s', 'cast_b', 'cast_s', 'outcome_tv', 'joint_tv', 'req_jump_tv')}
    codes = np.mean([r.pb for r in free], 0)
    report['b_mean_code_mass_free'] = codes.tolist()
    report['b_request_mass_share'] = (codes[REQUEST] / codes[REQUEST].sum()).tolist()
    # Does the ready-first proxy name the slot that actually activated in the archive?
    hit = miss = dud = multi = 0
    for r in records:
        if sum(r.casts.values()) == 1:
            slot = next(k for k, v in r.casts.items() if v)
            want = target(r.buttons, r.ready) & 14 if r.buttons & 14 & sum(r.ready) else 0
            if not want:
                dud += 1
            elif want == BITS[slot]:
                hit += 1
            else:
                miss += 1
        elif sum(r.casts.values()) > 1:
            multi += 1
    report['proxy_vs_archived_activation'] = dict(match=hit, other_slot=miss, proxy_predicted_none=dud, multi_activation_windows=multi,
                                                  activated_slot_counts=[sum(r.casts.get(i, 0) for r in records) for i in range(3)],
                                                  requests_pressing_a_ready_slot=sum(bool(r.buttons & 14 & sum(r.ready)) for r in records),
                                                  of_which_activated=sum(bool(r.casts) for r in records if r.buttons & 14 & sum(r.ready)))
    multi = {k: [r for r in free if len(r.ready) == k] for k in (2, 3)}
    report['slot_choice'] = {f'ready_{k}': dict(b=slot_choice([(r.ob, r.ready) for r in rows]), s0=slot_choice([(r.os, r.ready) for r in rows]),
                                                **{name: slot_choice([(outcome(r.extra[name], r.ready), r.ready) for r in rows]) for name in records[0].extra})
                             for k, rows in multi.items()}
    extra = {}
    for name in records[0].extra:
        rows = [r.extra[name] for r in free]
        p = np.mean(rows, 0)
        extra[name] = dict(mean_code_mass=p.tolist(), mean_request=float(p[REQUEST].sum()), mean_single_slot_codes=float(p[SINGLE & REQUEST].sum()),
                           mean_chords=float(p[~SINGLE].sum()), mean_button_entropy=float(np.mean([entropy(x) for x in rows])),
                           single_share_lt_1e6=sum(x[SINGLE & REQUEST].sum() < 1e-6 for x in rows))
    report['legacy_mask_button_mass_on_same_histories'] = extra
    return report


def guard():
    art = ROOT/'native/artifacts/rl'
    for folder in (ROOT, HERE, HERE.parent, art, *art.iterdir(), art/'human/20261211-204153'):
        assert not (folder/'PAUSE').exists(), folder
    assert os.sched_getaffinity(0) == {7} and os.nice(0) >= 19 and not os.environ['CUDA_VISIBLE_DEVICES']


def main():
    if not __debug__ or not sys.dont_write_bytecode:
        raise RuntimeError('requires -B and assertions')
    limit = min([420] + [v for v in resource.getrlimit(resource.RLIMIT_CPU) if v != resource.RLIM_INFINITY])
    resource.setrlimit(resource.RLIMIT_CPU, (limit, limit))
    guard()
    for k in list(os.environ):
        if k.startswith('BOPL') and k != 'BOPL4_ABLATE':
            del os.environ[k]
    os.environ.update(BOPL_RL_NO_RECORD='1', BOPL_RL_ABILITY_SPAWNS='0')
    from train.research.mac_runtime import clock as c
    from train.research.rank_transfer.proxy import Proxy
    import layout as L
    import native_policy
    assert L.aim_block_offset(4, 1, 14) == 126 and L.decoder_buttons_offset(4, 1) == 144 and L.decoder_logits(4, 1) == 165
    assert L.action_flags(dict(single_slot_only=1)) == 1
    expected = HERE.parent/'actor_drift/report.json'
    olds = {k: c.ART/v for k, v in S4.items()}
    deps = [Path(__file__), expected, ROOT/'train/bopl_puffer.h', ROOT/'train/surgery.py', *olds.values()]
    hashes = lambda: {str(p.relative_to(ROOT)): c.digest(p) for p in deps}
    manifest = hashes()
    old = {}
    for name, path in olds.items():
        policy, meta = native_policy.load(path, library=c.ART/'menu00/x01.so')
        assert (policy.aim_fourier, policy.aim_ar, policy.obs_size) == (4, 1, 4836)
        old[name] = SimpleNamespace(net=Proxy(policy), state=None, learner=meta.get('learner_steps'),
                                    delay=meta['config'].get('learner_delay_ticks'), surgery=bool(meta['config'].get('surgery')))
    records, edit = [], {}
    decide, step = probe.decision, c.ReplayWorld.step

    def observe(a, nets, states, heads, errors, first):
        if first:
            guard()
            for o in old.values():
                o.state = o.net.initial()
        if not edit:
            s0, changed = s0_actor(heads[0])
            edit.update(matrix=s0, rows_changed=len(changed), buttons_changed=int((changed >= 144).sum()),
                        hold_rows_changed=int((changed >= 160).sum()))
        seen = []
        def tap(net):
            def forward(*args):
                data = net.step(*args)
                seen.append(data[2].astype(np.float64))
                return data
            return SimpleNamespace(step=forward, policy=net.policy)
        result = decide(a, [tap(nets[0]), *nets[1:]], states, heads, errors, first)
        row = seen[0] @ heads[0].T
        assert np.abs(seen[0] @ edit['matrix'].T - s0_row(row)).max() < 1e-9  # weight edit == logit gather
        obs = a.observation.copy()
        obs[4764:4812] = 0
        extra = {}
        mask = a.mask[256:272].astype(bool)
        for name, o in old.items():
            raw, o.state, _, _ = o.net.step(obs, o.state)
            p = np.zeros(16)
            p[mask] = probabilities(raw[144:160][mask].astype(np.float64))[0]
            extra[name] = p
        j = L.V4_SLOT_OFFSET
        slots = a.observation[j:j+3*18].reshape(3, 18)
        own = bool(slots[:, 1].any())
        assert not own or ((slots[:, :2] == 1).all() and np.array_equal(2*slots[:, 3], np.arange(3)))
        b = a.decision[1]
        assert mask[b] and L.is_latched(a.mask) == (mask.sum() == 1)
        records.append(SimpleNamespace(buttons=b, mask=mask, row=row, extra=extra, own=own,
                                       ready=tuple(bit for bit, s in zip(BITS, slots) if own and s[7]),
                                       flags=slots[:, 6:8].copy(), kit=slots[:, 17].copy(), casts={}))
        return result

    def track(w, actions):
        t = w.state.header.episode_ticks
        r = records[-1]
        assert r.buttons == actions[1][1]
        if t % 4 == 0:
            r.game = w.meta['sha256']
            p = w.state.players[1]
            bodies = [s for s in w.state.slimes[:w.state.header.slime_count] if s.owner == p.id and any(s.abilities)]
            r.inventory = bool(bodies)
            if bodies:
                body, = bodies
                assert r.own and np.array_equal(r.kit, body.abilities)
                assert np.array_equal(r.flags, [[t >= cd, t > cd] for t, cd in zip(body.timers, body.cooldowns)])
            else:
                assert not r.own and not r.ready
        tel = w.state.telemetry[1]
        before = [getattr(tel, k) for k in COUNTERS]
        step(w, actions)
        tel = w.state.telemetry[1]
        for slot, k in enumerate(COUNTERS):
            delta = getattr(tel, k) - before[slot]
            assert delta >= 0
            if delta:
                r.casts[slot] = r.casts.get(slot, 0) + delta

    with patch.object(probe, 'decision', observe), patch.object(c.ReplayWorld, 'step', track):
        reference = probe.main()
    assert json.loads(json.dumps(reference)) == json.loads(expected.read_text())
    assert len(records) == reference['decisions'] == 4144 and len({r.game for r in records}) == 14
    for r in records:
        r.m, r.pb, r.ob, r.os = measure(r.row, r.mask, r.ready)
    guard()
    assert manifest == hashes()
    report = summarize(records)
    assert report['recorded_requests'] == 445 and report['groups']['eligible']['n'] == 114  # button_support
    edit.pop('matrix')
    return dict(sha256=manifest, edit=edit, old_checkpoints={k: dict(learner_steps=o.learner, trained_delay=o.delay,
                surgery_sidecar=o.surgery) for k, o in old.items()}, **report)


if __name__ == '__main__':
    print(json.dumps(main(), indent=2, allow_nan=False, sort_keys=True, default=lambda o: o.item()))
