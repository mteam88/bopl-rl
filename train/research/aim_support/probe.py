"""Local stick-byte interventions. No match replay as an adaptive opponent."""
import ctypes as C
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
from contextlib import contextmanager

if not __debug__:
    raise RuntimeError('Integrity assertions require non-optimized Python')
assert len(os.sched_getaffinity(0)) == 1 and os.nice(0) >= 15
assert not any(k.startswith('BOPL_') for k in os.environ)
resource.setrlimit(resource.RLIMIT_CPU, (165, 170))
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'mac_runtime'))
import clock as c
from replay_data import LIB, action_array
import numpy as np

os.environ.update(BOPL_RL_FORM_BODY='0', BOPL_RL_NO_RECORD='0', BOPL_RL_ABILITY_SPAWNS='0')
Q32 = c.SIMS['q32']
AUDIT = HERE.parent/'mac_identity/differential.json'
LIB.bopl_rl_fork.argtypes = [C.c_void_p, C.c_void_p]
LIB.bopl_rl_fork.restype = C.c_void_p
LIB.bopl_rl_close.restype = None


@contextmanager
def clones(w):
    # The first fork holds an unmodified copy while the reference walks forward.
    root = LIB.bopl_rl_fork(w.handle, None)
    assert root
    branch = None
    try:
        branch = LIB.bopl_rl_fork(w.handle, None)
        assert branch
        yield root, branch
    finally:
        LIB.bopl_rl_close(branch)
        LIB.bopl_rl_close(root)


def step(handle, act):
    if LIB.bopl_rl_step(handle, act, 2, 1):
        raise RuntimeError(LIB.bopl_rl_error(handle).decode())
    s = LIB.bopl_rl_state(handle).contents
    assert not s.header.flags & (2 | 8)
    return s


def projectiles(s):
    return sorted((e.id, e.x, e.y, e.vx, e.vy) for e in s.entities[:s.header.entity_count]
                  if e.owner == s.players[0].id and e.flags & 1 and not e.flags & 4
                  and e.flags & 256 and e.reserved0 == 4)


def neutral_equivalence(root, branch, acts, wires, stats):
    # At the actual state, was the recorded stick mechanically equivalent to zero?
    # Run a fresh branch for each seat, preserving the other seat and every button.
    for i, seat in enumerate(('human', 'bot')):
        angles = [x[i].angle for x in acts]
        assert LIB.bopl_rl_fork(root, branch) == branch
        exact = True
        for x, wire in zip(acts, wires):
            x[i].angle = 0
            s = step(branch, x)
            if c.state_bytes(s) != wire:
                exact = False
                break
        for x, a in zip(acts, angles):
            x[i].angle = a
        if not any(angles):
            assert exact
        for tag in ('all', 'no_ability_button'):
            if tag == 'no_ability_button' and any(x[i].buttons & 14 for x in acts):
                continue
            row = stats[seat+'_vs_zero_'+tag]
            row['n'] += 1
            row['actual_all_zero'] += not any(angles)
            row['exact_path'] += exact


def endpoints(root, branch, acts, start, wires, ref, fired):
    """Is any constant byte sufficient? Each loss has its own optimistic oracle."""
    angles = tuple(x[0].angle for x in acts)
    neutral_only = not any(angles)
    shots = projectiles(ref) if fired else None
    p = ref.players[0]
    events = bytes(ref.telemetry[0]) + bytes(ref.telemetry[1])

    def run(a):
        assert LIB.bopl_rl_fork(root, branch) == branch
        match = True
        for i, act in enumerate(acts):
            act[0].angle = a[i]
            s = step(branch, act)
            assert s.header.episode_ticks == start+i+1
            if match or i == 3:
                wire = c.state_bytes(s)
                match = match and wire == wires[i]
            if s.header.flags & 1 and i < 3:
                return (1, 1, math.inf, 1, int(fired))
        q = s.players[0]
        err = math.hypot(p.x-q.x, p.y-q.y) / 2**32
        return (int(wire != wires[-1]), int(not match), err,
                int(events != bytes(s.telemetry[0])+bytes(s.telemetry[1])),
                int(fired and projectiles(s) != shots))

    zero = (0, 0, 0., 0, 0)
    assert run(angles) == zero, 'fork replay did not reproduce all four wires'

    def search(candidates, keep_neutral=False, exhaustive=False):
        # Exact path match implies all other errors zero. Otherwise test every bin.
        best = None
        exact = 0
        for tries, a in enumerate(candidates, 1):
            seq = tuple(a if x else 0 for x in angles) if keep_neutral else (a,)*4
            other = run(seq)
            exact += other == zero
            best = other if best is None else tuple(map(min, best, other))
            if best == zero and not exhaustive:
                break
        assert best == zero or tries == len(candidates)
        assert math.isfinite(best[2])
        return best, tries, exact

    if neutral_only:
        best, tries, count = search(range(1, 256), exhaustive=True)
        return {'direction_oracle': best}, {'nonzero_trials': tries}, count
    results = {'r2': run((angles[0],)*2+(angles[2],)*2), 'r4': run((angles[0],)*4)}
    results['oracle'], tries, _ = search(dict.fromkeys((*angles, *range(256))))
    coverage = {'constant_trials': tries}
    if 0 in angles:
        dirs = dict.fromkeys((*filter(None, angles), *range(1, 256)))
        results['mask_oracle'], coverage['mask_trials'], _ = search(dirs, keep_neutral=True)
    return results, coverage, None


def window(w, root, branch, inputs, start, digest, stats, errors):
    n = len(inputs)
    assert 1 <= n <= 4 and w.state.header.episode_ticks == start and not w.ended
    acts = [action_array(list(zip(x['angle'],x['buttons']))) for x in inputs]
    assert all(bytes(x[1]) == bytes(acts[0][1]) for x in acts)
    angles = [x[0].angle for x in acts]
    changed = len(set(angles)) > 1
    buttons = [x[0].buttons for x in acts]
    stable = len(set(buttons)) == 1
    stats['coverage']['ticks'] += n
    for i, seat in enumerate(('human', 'bot')):
        stats['coverage'][seat+'_neutral_grid'] += acts[0][i].angle == 0
        stats['coverage'][seat+'_neutral_ticks'] += sum(x[i].angle == 0 for x in acts)
    stats['coverage']['byte_floor'] += n-max(Counter(angles).values())
    stats['coverage']['windows'] += 1
    if n == 4:
        assert LIB.bopl_rl_fork(w.handle, root) == root
    initial = bytes(w.state.telemetry[0])[:12]  # three uint32 slot counters
    arrows = w.state.telemetry[0].arrows_fired
    wires = []
    for i, act in enumerate(acts):
        s = step(w.handle, act)
        assert s.header.episode_ticks == start+i+1
        wires.append(c.state_bytes(s))
        digest.update(wires[-1])
    if n < 4:
        stats['coverage']['partial'] += 1
        stats['coverage']['partial_ticks'] += n
        return
    neutral_equivalence(root, branch, acts, wires, stats)
    stats['coverage']['full'] += 1
    stats['coverage']['fixed_buttons'] += stable
    stats['coverage']['activation_windows'] += initial != bytes(s.telemetry[0])[:12]
    fired = arrows != s.telemetry[0].arrows_fired
    stats['coverage']['arrow_windows'] += fired
    if fired:
        stats['coverage']['arrow_windows_visible'] += bool(projectiles(s))
    if not changed and any(angles):
        return
    groups = ['changed', 'fixed_buttons' if stable else 'varying_buttons']
    if not changed:
        groups = ['all_neutral']
    elif 0 in angles:
        groups.append('neutral_transition')
    else:
        distances = [abs(a-b) for a in angles for b in angles]
        diameter = max(min(d, 255-d) for d in distances)
        groups.append('bins_1_4' if diameter <= 4 else 'bins_5_16' if diameter <= 16 else 'bins_17_127')
    if changed and initial != bytes(s.telemetry[0])[:12]:
        groups.append('activated')
    if changed and fired:
        groups.append('arrow_fired')
    if changed and not any(x & 14 for x in buttons):
        groups.append('no_ability_button')
    results, coverage, count = endpoints(root, branch, acts, start, wires, s, fired)
    stats['coverage'].update(coverage)
    if count is not None:
        stats['all_neutral_exact_direction_count'][str(count)] += 1
    if changed and fired:
        stats['arrow_fired']['visible'] += bool(projectiles(s))
    for group in groups:
        row = stats[group]
        row['n'] += 1
        for method, (wire, trace, pos, tel, shot) in results.items():
            assert trace >= wire >= max(pos > 0, tel, shot)
            if method == 'mask_oracle' and group != 'neutral_transition':
                continue
            if group == 'arrow_fired':
                row[method+'_projectiles'] += shot
            row[method+'_end'] += wire
            row[method+'_path'] += trace
            row[method+'_xy'] += pos > 0
            row[method+'_xy_gt_0.01'] += pos > .01
            row[method+'_xy_gt_0.1'] += pos > .1
            row[method+'_telemetry'] += tel
            row[method+'_early_end'] += not math.isfinite(pos)
            if group in ('all_neutral', 'changed') or method == 'mask_oracle':
                errors[method].append(pos)
    assert wires[-1] == c.state_bytes(w.state)


def trial(game, receipt, stats, errors):
    m, packets = c.decode(c.JOURNAL.parent/Path(game['replay']).name)
    assert m['sha256'] == game['replay_sha256'] and game['agent_index'] == 1 and not game['failed']
    assert m['level'] == receipt['map'] and game['round'] == receipt['round']
    assert [p['keyboard'] for p in m['players']] == [False, False]
    assert [p['agent'] for p in game['players']] == [False, True]
    assert game['decisions'] == (game['ticks']+3)//4
    assert game['ticks'] == len(packets)-240 == receipt['state_pairs']-1
    assert game['warmup_ticks'] == 240 and not packets[:240]['angle'].any() and not packets[:240]['buttons'].any()
    assert not (packets['buttons'] > 15).any()
    digest = hashlib.sha256()
    inputs = packets[240:]
    with c.ReplayWorld(m, '/dev/null', game=Q32, limit=2160000, warmup_ticks=240,
                       check_identity=False) as w, clones(w) as (root, branch):
        digest.update(c.state_bytes(w.state))
        for start in range(0,len(inputs),4):
            window(w, root, branch, inputs[start:start+4], start, digest, stats, errors)
        assert w.ended and digest.hexdigest() == receipt['wire_sha256']


def main():
    audit = json.loads(AUDIT.read_text())
    files = [c.JOURNAL, c.RESEARCH, Q32, AUDIT, Path(c.__file__), Path(__file__),
             c.ROOT/'eval/replay_data.py', c.ROOT/'eval/agent_shim.py', c.ROOT/'eval/environment.py']
    pin = {p.name: c.digest(p) for p in files}
    for p in files:
        if p.name in audit['sha256'] and p != Q32:
            assert pin[p.name] == audit['sha256'][p.name]
    assert pin[Q32.name] == '4a955ebe9fa1cf50a8dbc12112f7c4b82e35dcf65cad092246c4ed89094f34da'
    games = list(map(json.loads, c.JOURNAL.read_text().splitlines()))
    assert len(games) == len(audit['rounds']) == 14
    stats, errors = defaultdict(Counter), defaultdict(list)
    for game, receipt in zip(games, audit['rounds']):
        trial(game, receipt, stats, errors)
    assert stats['coverage']['byte_floor'] == 4066 and stats['coverage']['ticks'] == 16543
    assert stats['coverage']['windows'] == 4144
    assert stats['changed']['n'] == sum(stats[k]['n'] for k in (
        'neutral_transition', 'bins_1_4', 'bins_5_16', 'bins_17_127'))
    assert stats['neutral_transition']['n'] + stats['all_neutral']['n'] <= stats['coverage']['full']
    assert stats['coverage']['nonzero_trials'] == stats['all_neutral']['n'] * 255
    assert stats['all_neutral_exact_direction_count']['0'] == stats['all_neutral']['direction_oracle_path']
    assert pin == {p.name: c.digest(p) for p in files}
    quantiles = {k: np.quantile(v,[.5,.9,.95,.99],method='lower').tolist() for k,v in errors.items()}
    print(json.dumps(dict(sha256=pin, stats=stats, xy_p50_p90_p95_p99=quantiles),
                     indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
