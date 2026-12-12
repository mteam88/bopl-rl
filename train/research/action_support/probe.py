"""Exact input support on observed states. No outcomes from counterfactual actions."""
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from collections import Counter
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'mac_runtime'))
import clock as c
import numpy as np
from environment import State
from layout import HOLD_LENGTHS

os.environ['BOPL_RL_FORM_BODY'] = '0'
ARCHIVE = c.ART / 'human_reps/mac_human/games.jsonl'
assert list(HOLD_LENGTHS) == [1, 2, 4, 8, 16]


def build(tmp):
    lib = tmp / 'support.so'
    subprocess.run(['cc', '-O3', '-Isim/abi', '-Itrain', '-shared', '-fPIC', '-Wl,-z,defs',
                    str(HERE / 'support.c'), '-o', str(lib), '-lm'], cwd=c.ROOT, check=True)
    mod = C.CDLL(str(lib))
    mod.bow_mask.argtypes = [C.POINTER(State), C.c_int]
    ptr = lambda dtype: np.ctypeslib.ndpointer(dtype=dtype, flags='C_CONTIGUOUS')
    mod.project.argtypes = [C.c_int, ptr(np.int32), ptr(np.uint8), C.c_int, ptr(np.uint8)]
    return mod


def project(lib, buttons, bows, flags):
    # Error = number of ticks on which the low four bits are not an exact match.
    cost = np.add.reduceat(buttons[:, None] != np.arange(16), np.arange(0, len(buttons), 4),
                           axis=0, dtype=np.int32)
    path = np.empty((len(cost), 2), np.uint8)
    assert len(bows) == len(cost) and np.all(bows <= 14) and not np.any(bows & 1)
    err = lib.project(len(cost), cost, bows, flags, path)
    assert err == np.count_nonzero(np.repeat(path[:, 0], 4)[:len(buttons)] != buttons)
    return err, path


def mode_error(a, repeat):
    # Per-window mode, including the partial final window (no padded votes).
    n = len(a) // repeat * repeat
    w = a[:n].reshape(-1, repeat)
    return int(n - (w[:, :, None] == w[:, None, :]).sum(2).max(1).sum() +
               (len(a)-n - np.bincount(a[n:]).max() if n < len(a) else 0))


def possible(start, end, bit, bows):
    """Can an isolated run reach both edges within two ticks? Ignore other bits."""
    n = len(bows)
    for first in range(max(0, (start+1)//4), (start+2)//4 + 1):
        last = min(n-1, (end+2)//4)  # must see the release, not a censored tail
        if first >= last:
            continue
        reached = {first}
        for t in range(first, last+1):
            if t not in reached:
                continue
            if t > first and abs(end-4*t) <= 2:
                return True
            if t == first or not (int(bows[t]) & bit):
                reached.update(t+h for h in HOLD_LENGTHS)
    return False


def stats(lib, packet, bows, events):
    b = packet['buttons'] & 15
    a = packet['angle']
    s = Counter(ticks=len(a), decisions=len(bows), higher_bits=int((packet['buttons'] > 15).sum()),
                multi_ticks=int(np.count_nonzero((b & 14) & ((b & 14).astype(int)-1))))
    for repeat in (2, 4):
        s[f'aim_error_r{repeat}'] = mode_error(a, repeat)
        s[f'buttons_floor_r{repeat}'] = mode_error(b, repeat)
        s[f'packet_floor_r{repeat}'] = mode_error(256*b + a, repeat)
    for flag, name in [(0, 'legacy'), (1, 'single_committed'), (5, 'direct'), (4, 'free')]:
        s[name], _ = project(lib, b, bows, flag)
    assert s['free'] == s['buttons_floor_r4'] <= min(s['legacy'], s['direct'])
    assert s['single_committed'] >= max(s['direct'], s['legacy'])
    for bit in (2, 4, 8):
        on = (b & bit) != 0
        for t in np.flatnonzero(np.diff(on, prepend=False)):
            edge = 'press' if on[t] else 'release'
            s[f'{edge}_phase_{t%4}'] += 1
    starts = []
    for t, slot in events:
        bit = 2 << slot
        s['activations'] += 1
        assert b[t] & bit
        s[f'activation_phase_{t%4}'] += 1
        if not bows[t//4] & bit:
            continue
        s['bow_slot_at_decision'] += 1
        stop = np.flatnonzero((b[t:] & bit) == 0)
        if not len(stop):
            s['censored'] += 1
            continue
        prior = np.flatnonzero((b[:t] & bit) == 0)
        start, end = int(prior[-1])+1 if len(prior) else 0, t + int(stop[0])
        starts.append((start, end, bit))
    for start, end, bit in sorted(set(starts)):
        s['completed_runs'] += 1
        s['over32'] += int(end-start > 32)
        s['legacy_edges'] += int(possible(start, end, bit, bows))
        s['free_edges'] += int(possible(start, end, bit, np.zeros_like(bows)))
    return s, sorted(set(starts))


def replay(lib, g, path, recent):
    m, packets = c.decode(path)
    for k, key in [('sha256','replay_sha256'), ('catalog','catalog_hash'), ('source','source_hash'),
                   ('level','map'), ('mode','game_mode'), ('stocks','stocks'), ('ticks','level_ticks')]:
        assert m[k] == g[key]
    assert g['agent_index'] == 1 and g['warmup_ticks'] == 240 and g['ticks'] + 240 == len(packets)
    for i, (p,q) in enumerate(zip(g['players'], m['players'])):
        assert all(p[k] == q[k] for k in ('id', 'team', 'abilities', 'keyboard'))
        assert p['agent'] == (i == 1)
    assert m['players'][0]['team'] != m['players'][1]['team']
    assert not packets['buttons'][:240].any() and not packets['angle'][:240].any()
    inputs = packets[240:]
    n = (len(inputs)+3)//4
    bows = np.empty((2,n), np.uint8)
    wires, events = [], [[],[]]
    game = c.SIMS['q32' if recent else 'training']
    with c.ReplayWorld(m, '/dev/null', warmup_ticks=240, limit=m['ticks']+1,
                       game=game, check_identity=False) as w:
        prev = [0]*6
        for t, act in enumerate(inputs):
            state = w.state
            assert state.header.episode_ticks == t
            if not t % 4:
                for i in range(2):
                    bows[i, t//4] = lib.bow_mask(C.byref(state), i)
            if recent:
                wires.append(c.state_bytes(state))
            w.step(list(zip(act['angle'], act['buttons'])))
            tel = w.state.telemetry
            for i in range(2):
                x = tel[i]
                for j, value in enumerate((x.dash_activations, x.bow_activations, x.platform_activations)):
                    assert prev[3*i+j] <= value
                    events[i].extend([(t,j)] * (value-prev[3*i+j]))
                    prev[3*i+j] = value
            if w.ended:
                break
        if not (w.ended and t+1 == len(inputs) and not w.state.header.flags & (2|8) and all(
                bool(p.flags & 2) == q['won_round'] for p, q in zip(w.state.players, g['players']))):
            return None
    return inputs, bows, events, wires


def tap_certain(logits):
    # All 5 allowed. bopl_sample_head: subtract in float, sum exp in double
    # in index order. Test even the largest possible SplitMix uniform.
    x = np.asarray(logits, dtype=np.float32)
    weights = [math.exp(float(v)) for v in (x-x.max())]
    total = 0.0
    for w in weights:
        total += w
    return math.nextafter(1.0, 0.0)*total < weights[0]


def hold_probe(g, policy, seat, packets, wires, runs):
    # Real prefix only. No oracle DP path, no future inputs and no long commitments.
    # At t the net has seen projected historical actions through t-4 and the current state.
    out, fixes = [], 0
    with c.Agent(policy, players=2, player=seat) as a:
        lib = a.lib
        lib.bopl_agent_forced_fixed.argtypes = [C.c_void_p]
        lib.bopl_agent_set_map.argtypes = [C.c_void_p, C.c_uint32]
        lib.bopl_agent_force.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int]
        lib.bopl_agent_set_map.restype = lib.bopl_agent_force.restype = None
        lib.bopl_agent_set_map(a.handle, g['map'])
        a.reset(g['seed'])
        assert a.observation_delay == 0 and lib.bopl_agent_repeat(a.handle) == 4 and a.id == 'policy:' + g['agent_sha256']
        for t, wire in enumerate(wires):
            if not t % 4:
                angle, buttons = int(packets['angle'][t]), int(packets['buttons'][t]) & 15
                lib.bopl_agent_force(a.handle, angle, buttons, 0)
            status, packet = a.tick(wire)
            assert status == 0 and a.decisions == t//4 + 1
            if t % 4:
                continue
            assert a.mask[272:277].all() and a.decision == (*packet, 0)
            fixed = lib.bopl_agent_forced_fixed(a.handle)
            assert fixed in (0,32) and bool(fixed) == (packet != (angle, buttons))
            fixes += bool(fixed)
            if seat == 1:
                assert packet == (angle, buttons)
            for start, end, bit in runs:
                if t != (start//4)*4:
                    continue
                x = a.logits[272:277].astype(float)
                p = np.exp(x-x.max())
                assert np.isfinite(p).all()
                locked_out = not bool(a.mask[256+bit])
                out.append((end-start, locked_out, float(p[1:].sum()/p.sum()), float(p[4]/p.sum()), tap_certain(x)))
    assert len(out) == len(runs)
    return out, fixes


def report(lib, tmp, recent):
    journal = c.JOURNAL if recent else ARCHIVE
    exclusions = journal.with_name('excluded.json')
    skip = json.loads(exclusions.read_text()) if exclusions.exists() else []
    result = dict(journal=c.digest(journal), excludes=c.digest(exclusions) if skip else None,
                  game=c.digest(c.SIMS['q32' if recent else 'training']))
    seen, trials = set(), Counter()
    sources, policies = {}, set()
    sums, probs = [Counter(), Counter()], [[], []]
    if recent:
        policy = tmp / 'zero.bin'
        policy.symlink_to(c.MODEL)
        meta = json.loads(c.SIDECAR.read_text())
        meta['config'].update(learner_delay_ticks=0, observation_delay_ticks=0)
        Path(str(policy)+'.json').write_text(json.dumps(meta))
        result.update(weights=c.digest(c.MODEL), sidecar=c.digest(c.SIDECAR), shim=c.digest(c.AGENT))
    for g in map(json.loads, journal.read_text().splitlines()):
        if len(g['players']) != 2 or g['failed'] or any(e['session'] == g['session'] and (
                'rounds' not in e or g['round'] in e['rounds']) for e in skip):
            continue
        key = g['replay_sha256']
        if key in seen:
            continue
        seen.add(key)
        row = replay(lib, g, journal.parent / Path(g['replay']).name, recent)
        if row is None:
            trials['end_mismatch'] += 1
            continue
        trials['admitted'] += 1
        inputs, bows, events, wires = row
        if g['agent_sha256']:
            policies.add(g['agent_sha256'])
            source = 'hashed_policy'
        else:
            source = 'unhashed_remote' if '://' in g['agent'] else g['agent']
            assert source == 'unhashed_remote' or source.endswith('-hard')
        counts = sources.setdefault(source, Counter())
        counts['games'] += 1
        for i in range(2):
            s, runs = stats(lib, inputs[:,i], bows[i], events[i])
            sums[i].update(s)
            if i == 1:
                counts.update({k: s[k] for k in ('completed_runs','over32')})
            if recent:
                ps, fixes = hold_probe(g, policy, i, inputs[:,i], wires, runs)
                probs[i].extend(ps)
                sums[i]['forced_fixes'] += fixes
    result.update(distinct_policy_hashes=len(policies), bot_sources=sources)
    assert (len(seen), trials['admitted']) == ((14,14) if recent else (371,337))
    result['trials'] = dict(trials)
    result['replay_set'] = hashlib.sha256(''.join(sorted(seen)).encode()).hexdigest()
    for i, name in enumerate(('human','bot')):
        result[name] = dict(sums[i])
        if recent:
            assert sums[i]['legacy'] == 0 if i else True
            for group, low in [('all',0), ('over32',32)]:
                rows = [r for r in probs[i] if r[0] > low]
                if rows:
                    result[name]['hold_'+group] = dict(n=len(rows), tap_certain=sum(r[4] for r in rows),
                        banned=sum(r[1] for r in rows),
                        prob_not_tap=np.quantile([r[2] for r in rows], [0,.5,1]).tolist(),
                        prob_longest=np.quantile([r[3] for r in rows], [0,.5,1]).tolist())
    return result


if __name__ == '__main__':
    with TemporaryDirectory() as td:
        tmp = Path(td)
        lib = build(tmp)
        print(json.dumps(dict(research=c.digest(c.RESEARCH),
                              sources={k: c.digest(c.ROOT/k) for k in ['train/bopl_agent.c', 'train/bopl_puffer.h',
                                  'train/research/action_support/support.c', 'train/research/action_support/probe.py']},
                              recent=report(lib,tmp,True),
                              archive=report(lib,tmp,False)), indent=2, sort_keys=True))
