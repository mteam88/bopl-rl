"""Off-schedule q32 ABI test, no scores. Compare uninterrupted BB/RR with two live shims."""
from contextlib import ExitStack
import ctypes as C
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import struct
import tempfile
from unittest.mock import patch

import numpy as np
if __package__:
    from . import probe as p
else:
    import probe as p


def guard():
    assert os.sched_getaffinity(0) == {8} and os.nice(0) == 19
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['PYTHONNOUSERSITE'] == '1'
    assert all(os.environ[k+'_NUM_THREADS'] == '1' for k in ('OPENBLAS','MKL','OMP','RAYON','NUMEXPR'))
    for d in (p.ROOT, p.HERE, p.HERE.parent, p.ART, p.ART/'dc01', p.ART/'response01'):
        assert not os.path.lexists(d/'PAUSE'), d
    assert shutil.disk_usage(p.ART).free > 28*2**30
    assert int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0]) > 5*2**20


def d0_copy(tmp):
    src = Path(str(p.BASE)+'.json')
    data = src.read_bytes()
    assert sha256(data).hexdigest() == p.PINS[src]
    meta = json.loads(data)
    for key in ('learner_delay_ticks', 'observation_delay_ticks'):
        assert meta['config'][key] == 9
        meta['config'][key] = 0
    dst = tmp/'base.bin'
    shutil.copyfile(p.BASE, dst)
    assert sha256(dst.read_bytes()).hexdigest() == meta['weights_sha256']
    Path(str(dst)+'.json').write_text(json.dumps(meta))
    return dst


def id_offsets(state):
    # state_bytes serializes occupied players/entities/slimes, NOT the pointers.
    h = state.header
    cursor = C.sizeof(h) + h.player_count*C.sizeof(state.players[0])
    for rows, count in ((state.entities, h.entity_count), (state.slimes, h.slime_count)):
        for j in range(count):
            row = rows[j]
            yield cursor + type(row).id.offset
            cursor += C.sizeof(row)


class Publications:
    """Compare observer-local names at shared clocks, never edit the actual state."""
    def __init__(self):
        self.frames = []
        self.index = self.renamed = 0
        self.forward, self.reverse = {0: 0}, {0: 0}

    def record(self, packet, offsets):
        ids = {i: struct.unpack_from('<I', packet, i)[0] for i in offsets}
        self.frames.append((sha256(packet).digest(), ids))
        return packet

    def compare(self, packet, offsets):
        expected, ids = self.frames[self.index]
        self.index += 1
        normalized = bytearray(packet)
        assert list(offsets) == list(ids), 'publication shape drift'
        for i, old in ids.items():
            new, = struct.unpack_from('<I', packet, i)
            assert self.forward.setdefault(old, new) == new, 'object renamed mid-leg'
            assert self.reverse.setdefault(new, old) == old, 'distinct objects merged'
            struct.pack_into('<I', normalized, i, old)
        assert sha256(normalized).digest() == expected, ('non-ID wire drift', self.index-1)
        self.renamed += int(normalized != packet)
        return bytes(normalized)


def record(leg, pubs):
    def reference(env, nets, side, sampler, arm, guard, wire):
        if arm not in pubs:
            return leg(env, nets, side, sampler, arm, guard, wire)
        return leg(env, nets, side, sampler, arm, guard,
                   lambda state: pubs[arm].record(wire(state), id_offsets(state)))
    return reference


def crosscheck(leg, base, case, stats, pubs):
    from agent_shim import Agent, library
    lib = library()
    assert Path(lib._name).resolve() == p.SHIM.resolve()
    lib.bopl_agent_set_map.argtypes = [C.c_void_p, C.c_uint32]
    lib.bopl_agent_set_map.restype = None
    lib.bopl_agent_repeat.argtypes = [C.c_void_p]

    def checked(env, nets, side, sampler, arm, guard, wire):
        if arm not in ('BB','RR'):
            return leg(env, nets, side, sampler, arm, guard, wire)
        paths = [base, base]
        if arm == 'RR':
            paths[side] = p.RESPONDERS[case['responder']]
        with ExitStack() as stack:
            agents = [stack.enter_context(Agent(path, player=i)) for i, path in enumerate(paths)]
            for a, path in zip(agents, paths):
                assert a.id == 'policy:'+sha256(path.read_bytes()).hexdigest()
                assert (a.observation_delay, lib.bopl_agent_repeat(a.handle), a.warmup_ticks,
                        a.max_episode_ticks) == (0, 4, 240, p.LIMIT)
                lib.bopl_agent_set_map(a.handle, case['level'])
                a.reset(sampler)
            current = [a.tick(env.state) for a in agents]

            def step(actions):
                tick = env.state.header.episode_ticks
                for i, a in enumerate(agents):
                    assert a.decisions == 1 + tick//4
                    assert current[i] == (0, tuple(actions[i,:2])) and a.decision == tuple(actions[i]), (arm,i,tick)
                    ref = a.observation.copy()
                    ref[p.TRUTH] = 0
                    net = nets[int(arm == 'RR') if i == side else 2]
                    assert np.array_equal(ref, net.obs[0]), ('actor', arm,i,tick)
                    assert np.array_equal(a.mask, env.mask[i]), ('mask',arm,i,tick)
                    assert np.array_equal(net.logits[0], a.logits[:p.layout.LOGITS]), ('logits', arm,i,tick)
                    stats['latched_rows'] += int(not a.mask[273])
                    stats['actor_rows'] += 1
                # The shim consumes every intervening state. Don't jump e by four.
                for left in env.step_ticks(actions):
                    for i,a in enumerate(agents):
                        assert current[i] == (0, tuple(actions[i,:2]))
                        stats['packets'] += 1
                        current[i] = a.tick(env.state)
                        if left:
                            assert a.decisions == 1 + tick//4
            pub = pubs[arm]
            with patch.object(env, 'step', step):
                row = leg(env, nets, side, sampler, arm, guard,
                          lambda state: pub.compare(wire(state), id_offsets(state)))
            assert pub.index == len(pub.frames)
            stats['wire_frames'] += pub.index
            stats['renumbered_frames'] += pub.renamed
            assert all(status == 1 for status, _ in current)
            stats['shim_legs'] += 1
            return row
    return checked


def main():
    if not __debug__:
        raise RuntimeError('assertions required')
    guard()
    cap = min([90]+[n for n in resource.getrlimit(resource.RLIMIT_CPU) if n >= 0])
    resource.setrlimit(resource.RLIMIT_CPU, (cap, cap))
    signal.alarm(3*cap)
    stats = dict(shim_legs=0, actor_rows=0, packets=0, latched_rows=0, post_cut_pairs=0,
                 wire_frames=0, renumbered_frames=0)
    with tempfile.TemporaryDirectory() as tmp:
        quartet = p.setup(Path(tmp), guard)
        base = d0_copy(Path(tmp))
        for side, responder in enumerate(p.RESPONDERS):
            case = dict(responder=responder, side=side, level=0, world=814+side, sampler=81471+side,
                        mine=[16,28,14], theirs=[16,28,14])
            pubs = {k: Publications() for k in ('BB', 'RR')}
            with patch.object(p, 'leg', record(p.leg, pubs)):
                ref = quartet(**case)
            with patch.object(p, 'leg', crosscheck(p.leg, base, case, stats, pubs)):
                assert ref == quartet(**case), 'step vs step_ticks trace drift'
            stats['post_cut_pairs'] += sum(ref[k]['boundary'] is not None for k in ('BB','RR'))
        guard()
    assert stats['shim_legs'] == 4 and stats['post_cut_pairs'] > 0
    print(json.dumps(stats, sort_keys=True))


if __name__ == '__main__':
    main()
