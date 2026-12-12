"""Read the three unmodified actor_drift forwards on forced P2 histories."""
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
from train.research.actor_drift.probe import np

BITS = (2, 4, 8)
BUTTONS = np.arange(16)
CHORD = np.isin(BUTTONS & 14, [6, 10, 12, 14])
NAMES = ('parent', *map(str, probe.SEEDS))


def guard():
    art = ROOT/'native/artifacts/rl'
    for folder in (ROOT, HERE, HERE.parent, art, art/'human', art/'human/20261211-204153',
                   art/'horizon01', art/'teacher_screen01', art/'defense01', art/'mature_duel01', art/'tactical01'):
        assert not (folder/'PAUSE').exists(), folder
    assert os.sched_getaffinity(0) == {7} and os.nice(0) >= 19 and not os.environ['CUDA_VISIBLE_DEVICES']


def inspect_slots(slots, buttons, mask):
    """Archive has a full P2 triple or no P2 inventory."""
    assert 0 <= buttons < 16 and mask[buttons]
    assert slots.shape == (3,18)
    if not slots[:,1].any():
        return ()
    assert (slots[:,:2] == 1).all()
    assert np.array_equal(2*slots[:,3], np.arange(3)) and np.all((slots[:,17]>=1)&(slots[:,17]<=39))
    assert np.isin(slots[:,6:8], [0,1]).all() and np.all(slots[:,6] >= slots[:,7])
    return tuple(b for b, row in zip(BITS, slots) if row[7] and mask[b | (buttons & 1)])


def support(logits, mask, jump, ready):
    """Rows = policies. Distinguish exact buttons, sole-ready chords and priority."""
    assert logits.shape[1] == 16 and np.isfinite(logits).all() and len(ready) >= 2
    request = (BUTTONS & 14 != 0) & (BUTTONS & 1 == jump) & mask
    def law(legal):
        out = np.zeros_like(logits, dtype=np.float64)
        out[:,legal] = probe.probabilities(logits[:,legal].astype(np.float64))[0]
        return out
    raw, cond = law(mask), law(request)
    singles = [jump | b for b in ready]
    assert request[singles].all()
    out = dict(raw_any_request=raw[:,2:].sum(1), raw_event=raw[:,request].sum(1),
               raw_any_chord=raw[:,CHORD].sum(1), raw_ready_singles=raw[:,singles].sum(1),
               cond_chord=cond[:,CHORD].sum(1), cond_ready_singles=cond[:,singles].sum(1),
               cond_unready_singles=cond[:,~CHORD & ~np.isin(BUTTONS,singles)].sum(1))
    covered = BUTTONS & sum(ready)
    out['cond_multi_ready'] = cond[:,(covered & (covered-1)) != 0].sum(1)
    out['cond_no_ready'] = cond[:,covered == 0].sum(1)
    for k, b in enumerate(ready):
        # Proxy only: assume first strictly ready pressed slot is used.
        takes = (covered & (2*b-1)) == b
        out[f'slot_{b.bit_length()-1}'] = cond[:,jump | b]
        out[f'first_{b.bit_length()-1}'] = cond[:,takes].sum(1)
        if k == 0:
            out['cond_later_first'] = cond[:,(covered != 0) & ~takes].sum(1)
    assert np.allclose(out['cond_chord']+out['cond_ready_singles']+out['cond_unready_singles'], 1.)
    return out


def describe(samples):
    p = np.asarray(samples)
    return dict(n=len(p), mean=float(p.mean()), q05_50_95=np.quantile(p,[.05,.50,.95]).tolist(),
                zero=int((p == 0).sum()), lt_1e6th=int((p < 1e-6).sum()), lt_1pct=int((p < .01).sum()))


def summarize(records):
    requests = [r for r in records if r.buttons & 14]
    eligible = [r for r in requests if len(r.ready) >= 2]
    groups = {'eligible':eligible, 'eligible_free_body':[r for r in eligible if r.free],
              'eligible_activated':[r for r in eligible if r.casts]}
    report = dict(decisions=len(records), requests=len(requests), no_inventory=sum(not r.inventory for r in records),
                  requests_without_inventory=sum(not r.inventory for r in requests),
                  activations=sum(r.casts for r in records), activated_windows=sum(bool(r.casts) for r in records),
                  request_ready_counts=[sum(len(r.ready)==i for r in requests) for i in range(4)])
    for r in eligible:
        r.metrics = support(np.stack(r.logits), r.mask, r.buttons & 1, r.ready)
    # Same subset across policies; discard histories whose conditioning event is rare under D0.
    groups["eligible_likely"] = [r for r in eligible if r.metrics["raw_event"][0] >= .5]
    for key, rows in groups.items():
        sample = dict(n=len(rows), rounds=len({r.game for r in rows}), jump=sum(r.buttons & 1 for r in rows),
                      chords=sum(bool(CHORD[r.buttons]) for r in rows), activated=sum(bool(r.casts) for r in rows))
        for i, name in enumerate(NAMES):
            fields = sorted({k for r in rows for k in r.metrics})
            sample[name] = {k:describe([r.metrics[k][i] for r in rows if k in r.metrics]) for k in fields}
        report[key] = sample
    return report


def counts(world):
    t = world.state.telemetry[1]
    return t.dash_activations + t.bow_activations + t.platform_activations


def main():
    if not __debug__ or not sys.dont_write_bytecode:
        raise RuntimeError('requires -B and assertions')
    limit = min([180] + [v for v in resource.getrlimit(resource.RLIMIT_CPU) if v != resource.RLIM_INFINITY])
    resource.setrlimit(resource.RLIMIT_CPU, (limit, limit))
    guard()
    for k in list(os.environ):
        if k.startswith('BOPL') and k != 'BOPL4_ABLATE':
            del os.environ[k]
    os.environ.update(BOPL_RL_NO_RECORD='1', BOPL_RL_ABILITY_SPAWNS='0')
    from train.research.mac_runtime import clock as c
    import layout as L
    expected = HERE.parent/'actor_drift/report.json'
    deps = [Path(__file__), expected, ROOT/'train/bopl_rows_v4.h', ROOT/'native/src/rollout/mod.rs']
    def hashes():
        return {str(p.relative_to(ROOT)):c.digest(p) for p in deps}
    manifest = hashes()
    records = []
    decide, step = probe.decision, c.ReplayWorld.step

    def observe(a, nets, states, heads, errors, first):
        if first:
            guard()
        logits = []
        def tap(net):
            def forward(*args):
                data = net.step(*args)
                logits.append(data[0][144:160].copy())
                return data
            return SimpleNamespace(step=forward,policy=net.policy)
        result = decide(a, list(map(tap,nets)), states, heads, errors, first)
        assert len(logits) == len(NAMES)
        j = L.V4_SLOT_OFFSET
        slots = a.observation[j:j+3*18].reshape(3,18)
        b = a.decision[1]
        mask = a.mask[256:272].astype(bool)
        ready = inspect_slots(slots, b, mask)
        records.append(SimpleNamespace(buttons=b, mask=mask, ready=ready, logits=logits, casts=0,
                                       flags=slots[:,6:8].copy(), kit=slots[:,17].copy(), own=bool(slots[0,1])))
        return result

    def track(w, actions):
        t = w.state.header.episode_ticks
        r = records[-1]
        assert r.buttons == actions[1][1]
        if t % 4 == 0:
            r.game = w.meta['sha256']
            # Require a unique inventoried P2 body and match flags to raw fixed-point timers.
            p = w.state.players[1]
            bodies = [s for s in w.state.slimes[:w.state.header.slime_count] if s.owner==p.id and any(s.abilities)]
            r.inventory = bool(bodies)
            r.free = False
            if bodies:
                body, = bodies
                assert r.own and np.array_equal(r.kit, body.abilities)
                assert np.array_equal(r.flags, [[t>=cd,t>cd] for t,cd in zip(body.timers,body.cooldowns)])
                r.free = (body.flags & 63) == (1|2|16) and body.state != 9
            else:
                assert not r.own and not r.ready
        before = counts(w)
        step(w,actions)
        delta = counts(w)-before
        assert delta >= 0
        r.casts += delta

    with patch.object(probe, 'decision', observe), patch.object(c.ReplayWorld, 'step', track):
        reference = probe.main()
    assert json.loads(json.dumps(reference)) == json.loads(expected.read_text())
    assert len(records) == reference['decisions'] and len({r.game for r in records}) == 14
    guard()
    assert manifest == hashes()
    return dict(sha256=manifest, **summarize(records))


if __name__ == '__main__':
    print(json.dumps(main(), indent=2, allow_nan=False, sort_keys=True))
