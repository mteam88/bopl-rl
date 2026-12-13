"""Post hoc P2 sensitivity at level 122; synthetic wire interventions, never simulated."""
import ctypes as C
from itertools import combinations
import json
from pathlib import Path
import resource
from tempfile import TemporaryDirectory

import measure as m
from measure import c, f
from environment import Header, Player, Entity, Slime, Telemetry

FIELDS = ('x', 'y', 'vx', 'vy')


def platform(data):
    h = Header.from_buffer_copy(data)
    assert (h.tick, h.episode_ticks, h.warmup_ticks) == (240, 0, 240)
    assert (h.player_count, h.slime_count, h.entity_count) == (2, 2, 14)
    offset = C.sizeof(Header) + 2*C.sizeof(Player)
    assert len(data) == offset + 14*C.sizeof(Entity) + 2*(C.sizeof(Slime)+C.sizeof(Telemetry))
    entities = (Entity*14).from_buffer(data, offset)
    assert [e.id for e in entities] == list(range(1, 15))
    e = entities[13]
    assert (e.kind, e.layer) == (2, 11) and e.flags & 1
    return e


def transplant(base, donor, fields):
    out = bytearray(base)
    a, b = platform(out), platform(bytearray(donor))
    assert all(getattr(a, k) == getattr(b, k) for k, _ in Entity._fields_[:8])
    assert len(set(fields)) == len(fields) and set(fields) <= set(FIELDS)
    for key in fields:
        setattr(a, key, getattr(b, key))
    return bytes(out)


def measure(actor, row):
    m.guard()
    meta, x = c.decode(m.ARCH / Path(row['replay']).name)
    m.validate(row, meta, x)
    assert meta['level'] == 122
    wires = [m.wire(meta, c.SIMS[k])[0] for k in ('q32', 'training')]
    def read(data):
        return m.first(actor, row['seed'], 122, data)
    originals = list(map(read, wires))
    changed = originals[0][3] != originals[1][3]
    motion = [[getattr(platform(bytearray(data)), key) for key in FIELDS] for data in wires]
    cells = {}
    for side, label in enumerate(('q32', 'training')):
        for n in range(5):
            for fields in combinations(FIELDS, n):
                patched = transplant(wires[side], wires[1-side], fields)
                result = read(patched)
                if not fields:
                    assert patched == wires[side]
                    m.duplicate(originals[side], result)
                assert result[3][1:] == originals[0][3][1:] == originals[1][3][1:]
                gap = m.compare(result, originals[1-side])
                assert not gap['mask_fields']
                cells[label+':'+','.join(fields)] = dict(
                    differs_from_donor=gap['decision'], differs_from_base=result[3] != originals[side][3],
                    aim_gap=gap['aim_shared_uniform_gap'], entity_gap=gap['entities_obs_max'])
        m.duplicate(originals[side], read(wires[side]))
    return motion, changed, cells


def main():
    resource.setrlimit(resource.RLIMIT_CPU, (105,105))
    rows = [r for r in m.prefix() if r['map'] == 122]
    assert len(rows) == len({r['replay_sha256'] for r in rows}) == 5
    with TemporaryDirectory() as tmp:
        path, digest = f.zero(c.MODEL, Path(tmp))
        with c.Agent(path, players=2, player=1) as actor:
            assert actor.is_policy and actor.id == 'policy:'+digest
            actor.lib.bopl_agent_set_map.argtypes = [C.c_void_p, C.c_uint32]
            actor.lib.bopl_agent_set_map.restype = None
            results = [measure(actor, row) for row in rows]
    motion = results[0][0]
    assert all(r[0] == motion for r in results)
    assert m.FROZEN == m.pins() and rows == [r for r in m.prefix() if r['map'] == 122]
    m.guard()
    totals = {}
    for key in results[0][2]:
        group = [cells[key] for _, _, cells in results]
        totals[key] = dict(changed_vs_base=sum(g['differs_from_base'] for g in group),
                           changed_vs_donor=sum(g['differs_from_donor'] for g in group),
                           aim_gap_sum_vs_donor=sum(g['aim_gap'] for g in group),
                           entity_max_vs_donor=max(g['entity_gap'] for g in group))
    print(json.dumps(dict(fields=FIELDS, q32_raw=motion[0], training_raw=motion[1], starts=len(rows),
                          flips=sum(r[1] for r in results), cells=totals, inputs=m.FROZEN,
                          script=c.digest(Path(__file__)), prefix=m.PREFIX), indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
