"""Private CPU worker. Receives only reset data, never archived actions, for play."""
from contextlib import contextmanager
import ctypes as C
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

from run import CHUNK, OUT, read_closed, validate, HERE, MODEL, WEIGHTS, SIDECAR, META, CAP, guard, canonical, digest, sha, guard_inputs

guard()
guard_inputs()
sys.path.insert(0, str(HERE.parent/'script_reference'))
import check as ref  # limits each worker to 180 CPU seconds, sets q32 ABI, host and file guards
import numpy as np
import layout


def manifest(labels):
    report = json.loads((ref.HERE/'report.json').read_text())
    assert report['hashes'] == ref.INITIAL and report['groups']['all']['full_check_exact'] == 65
    games = list(ref.select(ref.Counter()))
    ids = hashlib.sha256()
    tasks, outcomes, sessions = [], [], {}
    for g in games:
        guard()
        ref.guard()
        m, _ = ref.load(g)
        ids.update(bytes.fromhex(m['sha256']))
        # Reset only, no policy and no step. Freeze the actual exported initial state.
        with ref.world(m) as (h, _):
            start = digest(ref.state_bytes(ref.state(h, 0)))
        seeds = [int.from_bytes(hashlib.sha256(f"SC01/P1/{m['sha256']}/{i}".encode()).digest()[:4], 'big')
                 for i in range(4)]
        tasks.append(dict(id=m['sha256'], session=sessions.setdefault(g['session'], len(sessions)+1),
                          script=g['agent'], revision=g['library_sha256'], p2_seed=g['seed'], p1_seeds=seeds,
                          reset={k:m[k] for k in ('seed','level','mode','stocks','players')}, start=start))
        assert 0 < g['ticks'] < CAP and g['outcome'] in ('a', 'b')
        outcomes.append(dict(id=m['sha256'], ticks=g['ticks'], winner=g['outcome']))
    assert ids.hexdigest() == report['replay_id_digest'] and len(tasks) == 65
    assert len({t['id'] for t in tasks}) == len({t['reset']['seed'] for t in tasks}) == 65
    assert len({seed for t in tasks for seed in t['p1_seeds']}) == 260
    assert len(sessions) == 3 and len({t['reset']['level'] for t in tasks}) == 51
    assert ref.hashes() == ref.INITIAL
    data = dict(tasks=tasks, labels_digest=digest(canonical(outcomes)))
    if labels:
        data['labels'] = outcomes
    return data


def policy_meta():
    assert sha(MODEL) == WEIGHTS and sha(SIDECAR) == META
    m = json.loads(SIDECAR.read_text())
    c = m['config']
    assert c['observation_delay_ticks'] == c['learner_delay_ticks'] == 9
    assert c['episode_ticks'] == CAP and m['v4_shape']['ablate'] == 112 and m['aim_ar'] == 1
    assert not any(k in c for k in ('ability1','ability2','ability3'))
    c.update(observation_delay_ticks=0, learner_delay_ticks=0, ability1=4, ability2=14, ability3=2)
    return canonical(m)


@contextmanager
def staged():
    with tempfile.TemporaryDirectory(dir=HERE, prefix='.scratch') as folder:
        path = Path(folder)/MODEL.name
        shutil.copyfile(MODEL, path)
        side = Path(str(path)+'.json')
        side.write_bytes(policy_meta())
        assert sha(path) == WEIGHTS and sha(side) == digest(policy_meta())
        yield path
        assert sha(path) == WEIGHTS and sha(side) == digest(policy_meta())


def play(path, task, seed):
    m = task['reset']
    guard()
    ref.guard()
    with ref.world(m) as (h, cfg), ref.Agent(path, players=2, player=0) as a, \
            ref.Agent(task['script'], players=2, player=1) as b:
        cfg.max_episode_ticks = CAP
        assert ref.api.bopl_rl_reset(h, C.byref(cfg)) == 0
        assert digest(ref.state_bytes(ref.state(h, 0))) == task['start']
        a.lib.bopl_agent_set_map.argtypes = [C.c_void_p, C.c_uint32]
        a.lib.bopl_agent_set_map.restype = None
        a.lib.bopl_agent_set_map(a.handle, m['level'])
        a.reset(seed)
        assert a.is_policy and a.id == 'policy:'+WEIGHTS and a.decisions == 0
        assert a.abilities == ref.KITS[0] and a.observation_delay == 0 and a.max_episode_ticks == CAP
        assert a.warmup_ticks == ref.WARMUP and a.lib.bopl_agent_repeat(a.handle) == ref.REPEAT
        ref.reset_agent(b, dict(b='bot:'+task['script'], seed=task['p2_seed']), m)
        trace = hashlib.sha256()
        for e in range(CAP+1):
            if not e % 512:
                guard()
                ref.guard()
            s = ref.api.bopl_rl_state(h).contents
            hdr = s.header
            assert hdr.player_count == 2 and hdr.warmup_ticks == ref.WARMUP and not hdr.flags & 8
            assert hdr.tick == ref.WARMUP+e and hdr.episode_ticks == e
            assert bool(hdr.flags & 2) == (e == CAP)
            wire = ref.state_bytes(s)
            trace.update(wire)
            if hdr.flags & 1:
                assert e > 0 and a.tick(wire)[0] == b.tick(wire)[0] == 1
                assert a.decisions == b.decisions == (e + 3)//4
                wins = [bool(p.flags & 2) for p in s.players[:2]]
                assert not all(wins)
                return dict(id=task['id'], seed=seed, ticks=e, flags=hdr.flags, wins=wins,
                            decisions=a.decisions, trace=trace.hexdigest())
            assert e < CAP
            sa, aa = a.tick(wire)
            sb, ab = b.tick(wire)
            assert sa == sb == 0 and a.decisions == b.decisions == e//4+1
            if e % 4 == 0:
                if not e:
                    lo, width = layout.V4_SLOT_OFFSET, layout.V4_SLOT_FEATURES
                    slots = a.observation[lo:lo+layout.V4_SLOTS*width].reshape(-1, width)
                    actual = sorted((v[1], v[3], v[layout.V4_SLOT_ABILITY_ID]) for v in slots if v[0])
                    expected = sorted((1-i, j/2, v) for i, kit in enumerate(ref.KITS) for j, v in enumerate(kit))
                    assert actual == expected
                held = aa, ab
                assert np.isfinite(a.observation).all() and np.isfinite(a.logits).all()
            assert (aa, ab) == held
            actions = ref.action_array([aa, ab])
            trace.update(bytes(actions))
            assert ref.api.bopl_rl_step(h, actions, 2, 1) == 0, ref.api.bopl_rl_error(h)
    raise AssertionError('unclosed game')


def smoke(panel):
    # Fully synthetic resets on two maps. No panel world seed or actual archived script seed.
    worlds = {t['reset']['seed'] for t in panel}
    samples = {s for t in panel for s in t['p1_seeds']}
    scripts = {t['p2_seed'] for t in panel}
    ticks, start_time = 0, time.process_time()
    with staged() as path:
        for i, name in enumerate(('archer-hard', 'mixed-v2-hard')):
            m = dict(seed=432172100+i, level=i, mode=0, stocks=0,
                     players=[dict(id=j+1, team=j, color=j, keyboard=False, abilities=kit)
                              for j, kit in enumerate(ref.KITS)])
            p1, p2 = 846243401+4*i, 733981010+i
            seeds = list(range(p1,p1+4))
            assert m['seed'] not in worlds and not samples.intersection(seeds) and p2 not in scripts
            with ref.world(m) as (h, _):
                start = digest(ref.state_bytes(ref.state(h, 0)))
            task = dict(id='smoke', reset=m, script=name, p2_seed=p2, start=start)
            rows = [play(path, task, seed) for seed in seeds]
            validate([{**task, 'p1_seeds': seeds}], rows)
            assert play(path, task, p1) == rows[0]
            ticks += sum(r['ticks'] for r in rows) + rows[0]['ticks']
    return dict(nonpanel_games=10, active_ticks=ticks, cpu_seconds=round(time.process_time()-start_time, 3))


def main():
    cmd = sys.argv[1]
    if cmd == 'labels':
        plan = (OUT/'plan.json').read_bytes()
        tasks = json.loads((OUT/'fixtures.json').read_bytes())
        assert len(tasks) == 65
        read_closed(OUT, digest(plan), json.loads(plan), tasks)
    if cmd in ('manifest', 'labels'):
        output = manifest(cmd == 'labels')
        output['sidecar_d0'] = digest(policy_meta())
    elif cmd == 'smoke':
        output = smoke(json.load(sys.stdin))
    elif cmd == 'play':
        data = json.load(sys.stdin)
        assert not sys.stdout.isatty() and not (OUT/"closed.json").exists()
        plan = (OUT/"plan.json").read_bytes()
        fixtures = (OUT/"fixtures.json").read_bytes()
        assert digest(plan) == data["pin"] and digest(fixtures) == json.loads(plan)["fixtures"]
        i = data["index"]
        assert i in range(0,65,CHUNK) and data["tasks"] == json.loads(fixtures)[i:i+CHUNK]
        with staged() as path:
            output = [play(path, task, seed) for task in data["tasks"] for seed in task['p1_seeds']]
    else:
        raise ValueError(cmd)
    guard()
    guard_inputs()
    assert ref.hashes() == ref.INITIAL
    sys.stdout.buffer.write(canonical(output))


if __name__ == '__main__':
    main()
