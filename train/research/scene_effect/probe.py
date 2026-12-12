"""Teacher-forced v4 hidden-rival sensitivity. No paired gameplay or live client."""
from pathlib import Path
import hashlib
import json
import os
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'public_scene'))
from check import ART, ROOT, Q, L, build, clone, compare, entities, ne, np, snapshot, witness
import native_policy as native
import torch

TRUTH = slice(L.V4_PRIVILEGED_OFFSET, L.V4_OBS_GEO_OFFSET)
WEIGHTS = ART/'v5_h512_142b/v5-142b-ema.bin'
MODEL_SHA = 'b6b0a6a1cec4583362f06882bb050e659df44fb906c8c564279be111e09c2e1e'
SIMS = {'form': ART/'libbopl_sim.so', 'q32': ROOT/'native/target-q32/release/libbopl_sim.so'}


# Match the previous-action stick, including the explicit neutral direction.
THETA = np.arange(255)*2*np.pi/255
STICKS = np.vstack(([0., 0.], np.stack([np.cos(THETA), np.sin(THETA)], axis=1)))


def joint(logits, mask):
    """Rows indexed by buttons. Preserve conditional aim; do not decode only combo zero."""
    assert logits.shape == (16, 277) and mask.shape == (277,)
    assert np.isfinite(logits).all() and (logits[:,256:] == logits[0,256:]).all()
    assert mask[:256].any() and mask[256:272].any() and mask[272:].any()
    x = np.where(mask, logits.astype(np.float64), -np.inf)

    def soft(a):
        e = np.exp(a-a.max(axis=-1, keepdims=True))
        return e/e.sum(axis=-1, keepdims=True)

    a, b, h = soft(x[:,:256]), soft(x[0,256:272]), soft(x[0,272:])
    out = b[:,None,None] * a[:,:,None] * h[None,None,:]
    assert abs(out.sum()-1) < 1e-12
    return out


def forward(model, obs, h):
    # h is always pre-choice. Native step_raw copies it to scratch, never updates it in place.
    row, nxt = model.step_raw(torch.from_numpy(obs[None]), h)
    return row, nxt


def law(model, row, mask):
    logits, _ = model.game_logits(row.repeat(16,1), np.arange(16))
    return joint(logits.numpy(), mask)


def tv(a, b):
    distance = float(np.abs(a-b).sum()/2)
    assert 0 <= distance <= 1+1e-12
    return min(1., distance)


def contrast(a, b):
    u, v = a.sum((0,2)), b.sum((0,2))
    return dict(joint=tv(a,b), buttons=tv(a.sum((1,2)),b.sum((1,2))), aim=tv(u,v),
                stick_l2=float(np.linalg.norm((u-v) @ STICKS)))


def missiles(row):
    a = entities(row)
    return np.count_nonzero((a[:, 8] == 1) & (a[:, 26] == 1) & (a[:, -1] == 4))


def changes(s, caster, bow, projectile):
    """Artificial ABI contrasts at fixed ticks, not new physical trajectories."""
    def bodies(t):
        return [a for a in t.slimes[:t.header.slime_count] if a.owner == s.players[caster].id]
    def objects(t, flag):
        return [e for e in t.entities[:t.header.entity_count] if e.owner == s.players[caster].id and e.flags & flag]

    if projectile:
        twin = clone(s)
        missile, = [e for e in objects(twin, 256) if e.reserved0 == 4]
        missile.flags = 0
        yield 'projectile_removed', twin, False
    elif bow:
        twin = clone(s)
        rival, = bodies(twin)
        rival.ability_flags[1] &= ~(7 << 4)  # charge only; keep active and cooldown
        yield 'charge_zero', twin, True
        twin = clone(s)
        rival, = bodies(twin)
        rival.timers[2] = 0
        yield 'platform_timer_zero', twin, True
    else:
        twin = clone(s)
        hits = [e for e in objects(twin, 4096) if e.layer == 18]
        assert len(hits) == 3
        for e in hits:
            e.x += 4*Q
        yield 'hits_shifted_x4', twin, True


def run(encode, model, caster, bow):
    seat = 1-caster
    kit, fade, hold, stop, end = ([19,4,14],8,31,48,59) if bow else ([19,26,2],72,84,102,102)
    loadouts = dict(fixed=kit, lineups=[], pool=[], mirror_share=0, no_dup=False)
    h, stock_h = model.initial(1), model.initial(1)
    hidden, visible, probes = [], [], {}
    with ne.Environment(seed=17440071, map_id=0, delay=0, limit=10800, loadouts=loadouts) as env:
        for i in range(2):
            env.set_layout(i, 4, 112)
            env.set_actflags(i, 7 if i == caster else model.actflags)
        for d in range(end+1):
            if d:
                cmds = [[0,0,0], [0,0,0]]
                cmds[caster][1] = 2 if d-1 == fade else 4 if hold <= d-1 < stop else 0
                env.step(cmds)
            s = env.state
            assert s.header.episode_ticks == 4*d and not env.ended
            orig = snapshot(s)
            raw, _, hide = encode(s, seat, False)
            filt, _, hide2 = encode(s, seat, True)
            control = env.rows[seat].copy()
            control[TRUTH] = 0
            compare(control, raw)
            # scene.c constructs a direct mask, not the observer's actual legacy one.
            # Idle legacy observer, no latch or previous Bow press. No masked logits.
            mask = env.mask[seat].copy()
            assert mask.all() and hide == hide2 and not filt[TRUTH].any()
            curr, nxt = forward(model, filt, h)
            stock, stock_next = forward(model, raw, stock_h)
            exposed, _ = forward(model, raw, h)
            poison = filt.copy()
            poison[TRUTH] = np.linspace(-1, 1, L.V4_PRIVILEGED)
            ctrl, ctrl_next = forward(model, poison, h)
            assert torch.equal(ctrl[:,:-1], curr[:,:-1]) and torch.equal(ctrl_next, nxt)
            if not hide:
                compare(filt, raw)
                assert torch.equal(curr, exposed)
                if not hidden:
                    assert torch.equal(curr, stock) and torch.equal(nxt, stock_next)
                visible.append(tv(law(model, curr, mask), law(model, stock, mask)))
            else:
                p, q = law(model, curr, mask), law(model, exposed, mask)
                local = contrast(p, q)
                historical = law(model, stock, mask)
                full = tv(p, historical)
                hidden.append([local['joint'], local['buttons'], local['aim'], full])
                if d == stop or (bow and d == end):
                    if d == stop:
                        witness(s, seat, kit, raw, filt)
                    probe = dict(current=local, cumulative=full)
                    for name, twin, private in changes(s, caster, bow, d != stop):
                        modified, _, h1 = encode(twin, seat, False)
                        modified_f, _, h2 = encode(twin, seat, True)
                        assert h1 and h2 and not np.array_equal(modified, raw)
                        if name == 'charge_zero':
                            assert np.count_nonzero(modified != raw) == 1
                        if name == 'projectile_removed':
                            for before, after in [(raw, modified), (filt, modified_f)]:
                                assert missiles(before) == 1 and missiles(after) == 0
                        pa, _ = forward(model, modified, h)
                        ph, _ = forward(model, modified, stock_h)
                        pb, pb_next = forward(model, modified_f, h)
                        if private:
                            compare(modified_f, filt)
                            assert torch.equal(curr,pb) and torch.equal(nxt,pb_next)
                        else:
                            assert not np.array_equal(modified_f, filt)
                        delta = dict(stock=contrast(q, law(model, pa, mask)),
                                     filtered=contrast(p, law(model, pb, mask)),
                                     stock_history=contrast(historical, law(model, ph, mask)))
                        assert delta['stock']['joint'] > 0 and delta['stock_history']['joint'] > 0
                        assert (delta['filtered']['joint'] == 0) == private
                        probe[name] = delta
                    probes[str(d*4)] = probe
            h, stock_h = nxt, stock_next
            assert snapshot(s) == orig
    assert set(probes) == ({'192','236'} if bow else {'408'})
    assert len(hidden) == (21 if bow else 10)
    return dict(caster=caster, kit=kit, hidden=len(hidden), visible=len(visible),
                visible_history_max=max(visible), hidden_median=np.median(hidden,0).tolist(),
                hidden_max=np.max(hidden,0).tolist(), probes=probes)


def main():
    if not __debug__ or os.nice(0) < 15 or os.environ['CUDA_VISIBLE_DEVICES'] or os.sched_getaffinity(0) != {9}:
        raise RuntimeError('Use nice -n15 taskset -c 9, CPU only and enable assertions')
    files = [WEIGHTS,Path(str(WEIGHTS)+'.json'),native.LIBRARY,ART/'libbopl_research.so',*SIMS.values()]
    digests = {str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    model, meta = native.load(WEIGHTS)
    assert meta['weights_sha256'] == MODEL_SHA and not model.actflags and native.writer_ablation(model) == 112
    assert model.aim_ar and model.aim_fourier == 4 and model.obs_size == L.OBS_STRIDE
    model.use_fast_path(value=False)
    report = dict(sha256=digests, columns=['current_joint','current_buttons','current_aim','cumulative_joint'])
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        os.environ['TMPDIR'] = tmp
        encode = build(tmp)
        for name, sim in SIMS.items():
            os.environ['BOPL_RL_FORM_BODY'] = '1' if name == 'form' else '0'
            ne.configure(tmp, sim)
            report[name] = [run(encode, model, seat, bow) for seat in (0,1) for bow in (True,False)]
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
