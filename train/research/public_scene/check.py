"""CPU/D0 differential re-encode on visibility/probe.py's scripted fixtures."""
import ctypes as C
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT / 'native/artifacts/rl'
os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', RAYON_NUM_THREADS='1', BOPL_RL_BACKEND='rust',
                  BOPL_RL_ABILITY_SPAWNS='0', BOPL_RL_NO_RECORD='1',
                  BOPL_QUIET_OVERFLOW='1', BOPL_RESEARCH_LIBRARY=str(ART / 'libbopl_research.so'))
sys.path.insert(0, str(ROOT / 'eval'))
import environment as ne
import layout as L
import numpy as np


def build(tmp):
    lib = Path(tmp) / 'scene.so'
    subprocess.run(['cc', '-O2', '-std=c11', '-Wall', '-Wextra', '-Werror', '-Wno-unused-function',
                    '-fPIC', '-shared', '-Itrain', '-Isim/abi', HERE / 'scene.c', 'sim/abi/bopl_rl.c',
                    '-lm', '-lpthread', '-ldl', '-Wl,-z,defs', '-o', lib], check=True, cwd=ROOT)
    fn = C.CDLL(str(lib)).witness_row
    fn.argtypes = [C.POINTER(ne.State), C.c_int, C.c_int, C.c_void_p, C.c_void_p, C.c_size_t, C.c_size_t]
    fn.restype = C.c_int

    def encode(state, seat, filtered):
        row = np.empty(L.OBS_STRIDE, dtype=np.float32)
        mask = np.empty(L.LOGITS, dtype=np.uint8)
        hidden = fn(C.byref(state), seat, filtered, row.ctypes.data, mask.ctypes.data, row.size, mask.size)
        assert hidden in (0, 1) and np.isfinite(row).all()
        return row, mask, hidden
    return encode


def compare(a, b):
    if a.tobytes() != b.tobytes():
        diffs = np.flatnonzero(a.view('u4') != b.view('u4'))
        raise AssertionError((len(diffs), [(i, a[i], b[i]) for i in diffs[:8]]))


Q = 1 << 32
RAYS = slice(L.V4_RAY_OFFSET, L.V4_PLAYER_OFFSET)


def slots(row, own):
    a = row[L.V4_SLOT_OFFSET:L.V4_ENTITY_OFFSET].reshape(-1, L.V4_SLOT_FEATURES)
    return a[(a[:, 0] == 1) & (a[:, 1] == own)]


def entities(row):
    return row[L.V4_ENTITY_OFFSET:L.V4_SLIME_OFFSET].reshape(-1, L.V4_ENTITY_FEATURES)


def clone(s, extra=()):
    out = ne.State.from_buffer_copy(s)
    out.header.entity_count += len(extra)
    out.entities = (ne.Entity*out.header.entity_count)(*s.entities[:s.header.entity_count], *extra)
    out.slimes = (ne.Slime*s.header.slime_count)(*s.slimes[:s.header.slime_count])
    return out


def snapshot(s):
    return bytes(s), C.string_at(s.entities, C.sizeof(ne.Entity)*s.header.entity_count), \
        C.string_at(s.slimes, C.sizeof(ne.Slime)*s.header.slime_count)


def perturb(encode, s, observer, kit, raw, filtered, mask):
    """Counterfactual ABI inputs, intentionally not physics rollouts."""
    def check(changed):
        row, m, hidden = encode(changed, observer, True)
        assert hidden and np.array_equal(mask, m)
        compare(row, filtered)
        control, _, _ = encode(changed, observer, False)
        assert not np.array_equal(raw, control)
        return control

    twin = clone(s)
    rival = twin.players[1-observer]
    rival.x += Q * 7
    rival.y -= Q * 3
    rival.flags ^= 8
    rival.alive_bodies += 1
    rival.invisible_time, rival.ability_time = 3*Q, 2*Q
    for body in twin.slimes[:twin.header.slime_count]:
        if body.owner == rival.id:
            body.x += Q * 7
            body.vx -= Q * 8
            body.abilities[0], body.timers[2], body.ability_flags[1] = 3, 0, 1
    control = check(twin)
    assert not np.array_equal(slots(raw, False), slots(control, False))
    if kit[1] != 26:
        return

    hits = [e for e in s.entities[:s.header.entity_count]
            if e.owner == rival.id and e.flags & 4096 and e.layer == 18]
    assert len(hits) == 3 and all(e.reserved0 == 0 for e in hits)
    # Synthetic massive collider near the observer, then saturate nearest-k.
    # Real Drill hitboxes do not have to be ray-visible for the leak to matter.
    shape = ne.Entity.from_buffer_copy(hits[0])
    shape.inverse_mass, shape.radius, shape.reserved0 = Q, Q//2, 26
    shape.x, shape.y = s.players[observer].x + Q, s.players[observer].y
    control = check(clone(s, [shape]))
    assert control[14+25] > raw[14+25] and control[4] > raw[4]
    assert not np.array_equal(control[RAYS], raw[RAYS])
    crowded = check(clone(s, [shape] * L.V4_ENTITIES))
    assert crowded[5] > raw[5]
    # A separately marked projectile, even on this same layer, must survive.
    shape.flags |= 256
    retained, _, _ = encode(clone(s, [shape]), observer, True)
    assert retained[4] > filtered[4] and not np.array_equal(retained[RAYS], filtered[RAYS])


def witness(s, observer, kit, raw, filtered):
    p = s.players[1-observer]
    assert p.flags & 4 and Q < p.invisible_time < 4*Q and p.ability_time > Q
    assert not raw[L.V4_OPPONENT_OFFSET+16] and not filtered[L.V4_OPPONENT_OFFSET+16]
    other = slots(raw, False)
    assert other[:, L.V4_SLOT_ABILITY_ID].tolist() == kit and other[1, 8] == 1
    assert not len(slots(filtered, False))
    if kit[1] == 4:
        assert other[1, 9] == 1 and 0 < other[2, 4] < 1
        return f'charge={other[1,9]:.0f} progress={other[2,4]:.3f} -> no rival slots'

    def hit_count(row):
        a = entities(row)
        return np.count_nonzero((a[:, 8] == 1) & (a[:, 30] == 1) & (a[:, 21]*32 == 18))
    assert hit_count(raw) == 3 and not hit_count(filtered)
    assert np.isclose((raw[4]-filtered[4])*L.V4_ENTITIES, 3)
    return 'hits=3 -> 0, active count -3, synthetic ray + overflow checks passed'


def probe(encode, caster, kit, fade, hold, stop):
    observer = 1 - caster
    loadouts = dict(fixed=kit, lineups=[], pool=[], mirror_share=0, no_dup=False)
    with ne.Environment(seed=17440071, map_id=0, delay=0, limit=10800, loadouts=loadouts) as env:
        for seat in (0, 1):
            env.set_layout(seat, 4, 112)
            env.set_actflags(seat, 7)
        hides = 0
        end = 59 if kit[1] == 4 else stop
        for d in range(end+1):
            if d:
                commands = [[0, 0, 0], [0, 0, 0]]
                commands[caster][1] = 2 if d-1 == fade else 4 if hold <= d-1 < stop else 0
                env.step(commands)
            s = env.state
            assert s.header.episode_ticks == d * 4
            original = snapshot(s)
            raw, mask, hidden = encode(s, observer, False)
            filtered, fm, fh = encode(s, observer, True)
            stock = env.rows[observer].copy()
            stock[L.V4_PRIVILEGED_OFFSET:L.V4_OBS_GEO_OFFSET] = 0
            compare(stock, raw)
            assert np.array_equal(mask, env.mask[observer]) and np.array_equal(mask, fm) and hidden == fh
            if not hidden:
                compare(filtered, raw)
            else:
                hides += 1
                compare(slots(raw, True), slots(filtered, True))
                assert not len(slots(filtered, False))
            if d == stop:
                assert hidden
                detail = witness(s, observer, kit, raw, filtered)
                perturb(encode, s, observer, kit, raw, filtered, mask)
            if d == 59 and kit[1] == 4:
                assert hidden
                a = entities(filtered)
                projectiles = a[(a[:, 8] == 1) & (a[:, 26] == 1) & (a[:, -1] == 4)]
                assert len(projectiles) == 1
                compare(entities(raw), entities(filtered))
                detail += ', real projectile retained at tick 236'
            assert snapshot(s) == original
        assert hides == (21 if kit[1] == 4 else 10)
        print(f'caster={caster} tick={4*stop} hidden={hides}/{end+1} {detail}')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Checks require Python assertions')
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        os.environ['TMPDIR'] = tmp
        encode = build(tmp)
        for form, sim in [('1', ART/'libbopl_sim.so'), ('0', ROOT/'native/target-q32/release/libbopl_sim.so')]:
            os.environ['BOPL_RL_FORM_BODY'] = form
            print(f'{sim.relative_to(ROOT)} FORM_BODY={form}')
            ne.configure(tmp, sim)
            for seat in (0, 1):
                probe(encode, seat, [19, 4, 14], fade=8, hold=31, stop=48)
                probe(encode, seat, [19, 26, 2], fade=72, hold=84, stop=102)
