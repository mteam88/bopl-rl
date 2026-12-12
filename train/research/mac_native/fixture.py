"""Regenerate *synthetic* gamepad packet streams from seat_runtime hashes; Linux only."""
import ctypes as C
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT / 'native/artifacts/rl'
MODEL = ART / 'renew_ab/direct_12401/checkpoints/policy-032768000.bin'
SIDECAR = MODEL.with_suffix('.bin.json')
SIM = ROOT / 'native/target-q32/release/libbopl_sim.so'
RESEARCH = ART / 'libbopl_research.so'
STAGE = Path(sys.argv[1]).resolve()
LIB = STAGE.parent / 'linux/libbopl_agent.so'
assert __debug__ and os.sched_getaffinity(0) == {10} and os.nice(0) >= 15
assert not any(k.startswith('BOPL_') for k in os.environ)
os.environ.update(BOPL_SIM_EXPORT=str(ROOT), BOPL_RESEARCH_LIBRARY=str(RESEARCH), BOPL_RL_FORM_BODY='0',
                  BOPL_RL_NO_RECORD='0', BOPL_RL_ABILITY_SPAWNS='0', BOPL_AGENT_LIBRARY=str(LIB))
sys.path[:0] = [str(ROOT / 'eval'), str(ROOT)]
from agent_shim import Agent, state_bytes
from replay_data import ReplayWorld


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def fixture(row, kit):
    seat = row['bot_seat'] - 1
    ps = [dict(team=team, color=int(i == seat), keyboard=False, abilities=kit if i == seat else [4, 14, 2])
          for i, team in enumerate((1, 5))]
    reset = dict(seed=25117179, level=0, stocks=0, mode=0, players=ps)
    n = row['packets']
    file = STAGE / f'kit{kit[0]}-seat{seat + 1}.wire'
    trace = sha256()
    with ReplayWorld(reset, '/dev/null', game=SIM, limit=2160000, warmup_ticks=240, check_identity=False) as w, \
            Agent(MODEL, player=seat) as a, file.open('xb') as f:
        a.lib.bopl_agent_set_map.argtypes = [C.c_void_p, C.c_uint32]
        a.lib.bopl_agent_set_map(a.handle, 0)
        a.reset(1234)
        assert a.is_policy and a.observation_delay == 0 and a.warmup_ticks == 240
        assert a.lib.bopl_agent_repeat(a.handle) == 4 and a.abilities == [2, 4, 14]
        assert a.observation.shape == (4836,) and a.logits.shape == (278,) and a.mask.shape == (277,)
        for e in range(n + 1):
            s = w.state
            assert s.header.episode_ticks == e and w.ended == (e == n) and not s.header.flags & (2 | 8)
            wire = state_bytes(s)
            status, packet = a.tick(wire)
            assert status == int(e == n)
            f.write(struct.pack('<IBBH', len(wire), status, *packet))
            f.write(wire)
            if status:
                assert packet == (0, 0)
                break
            assert a.decisions == e // 4 + 1
            trace.update(f'{e} {seat} {a.decisions} {e // 4 * 4} {packet[0]} {packet[1]}\n'.encode())
            if e % 4 == 0:
                f.write(bytes(a.decision))
                f.write(a.mask.tobytes())
                f.write(a.observation.tobytes())
                f.write(a.logits.tobytes())
            # Exactly SeatProbe.cs gamepad path; no human or candidate input.
            actions = [(1, 1) if e < 20 else (128, 0)] * 2
            actions[seat] = packet
            w.step(actions)
        assert a.decisions == row['decisions']
    assert trace.hexdigest() == row['trace_sha256'], (file.name, trace.hexdigest())
    return dict(file=file.name, sha256=sha(file), trace_sha256=trace.hexdigest(), seat=seat + 1,
                kit=kit, packets=n, decisions=row['decisions'])


def main():
    meta = json.loads(SIDECAR.read_bytes())
    config = meta['config']
    assert config['learner_delay_ticks'] == config['observation_delay_ticks'] == 0
    assert config['renewable_hold'] == config['single_slot_only'] == 1
    legs = []
    for name, kit in [('report', [2, 4, 14]), ('roll-beam-platform', [16, 28, 14])]:
        ref = json.loads((HERE.parent / 'seat_runtime' / f'{name}.json').read_bytes())
        assert sha(MODEL) == ref['weights_sha256'] == meta['weights_sha256']
        assert sha(SIDECAR) == ref['sidecar_sha256'] and sha(SIM) == ref['sim_sha256']
        assert (ref['synthetic'], ref['world_seed'], ref['sampler_seed'], ref['map'], ref['warmup_ticks'], ref['repeat']) == (
            True, 25117179, 1234, 0, 240, 4)
        rows = [r for r in ref['legs'] if r['synthetic_device'] == 'pad' and r['delay_ticks'] == 0]
        assert [r['bot_seat'] for r in rows] == [1, 2]
        for row in rows:
            legs.append(fixture(row, kit))
    shutil.copyfile(MODEL, STAGE / 'policy.bin')
    shutil.copyfile(SIDECAR, STAGE / 'policy.bin.json')
    sources = {str(p.relative_to(STAGE)): sha(p) for p in sorted(STAGE.rglob('*'))
               if p.is_file() and not p.name.endswith(('.wire', '.bin', '.bin.json'))}
    data = dict(legs=legs, weights_sha256=sha(MODEL), sidecar_sha256=sha(SIDECAR), sim_sha256=sha(SIM),
                research_sha256=sha(RESEARCH), linux_shim_sha256=sha(LIB), sources=sources,
                linux_harness_sha256=sha(Path(__file__)))
    (STAGE / 'receipt.json').write_text(json.dumps(data))


if __name__ == '__main__':
    main()
