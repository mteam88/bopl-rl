"""Off-panel first-interval perturbation smoke. No scoring, training or deployment."""
import ctypes as C
from contextlib import ExitStack
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'form_screen'))
import screen as f
from screen import c, layout, np

os.environ['BOPL_RL_FORM_BODY'] = '0'
DIRECT = c.ART / 'renew_ab/direct_12401/checkpoints/policy-032768000.bin'
DIRECT_META = 'b4330480f2d9913d517a518d5a9548c60340806a001aacfa800dbda4696c82b2'
SMOKE = dict(level=0, world=0xCE100CEA, sampler=0xFC11B713, kits=[[2, 4, 14], [4, 14, 2]])


def build(tmp):
    """Use the repo's native agent recipe, without writing into OUT or the checkout."""
    shutil.copy2(c.ROOT / 'Makefile', tmp)
    shutil.copytree(c.ROOT / 'sim/abi', tmp / 'sim/abi')
    (tmp / 'train').mkdir()
    for pattern in ('*.h', '*.c'):
        for src in (c.ROOT / 'train').glob(pattern):
            shutil.copy2(src, tmp / 'train')
    src = tmp / 'train/bopl_agent.c'
    src.rename(src.with_name('base.c'))
    wrapper = (HERE / 'phase.c').read_text()
    assert wrapper.count('#include "bopl_agent.c"') == 1
    src.write_text(wrapper.replace('#include "bopl_agent.c"', '#include "base.c"'))
    puff, = (c.ART / 'dependencies').glob('Puff*/src')
    subprocess.run(['make', '-s', '-j1', 'OUT=bin', f'PUFFERLIB={puff}',
                    'AGENT_EVAL_CPU=', 'AGENT_EVAL_FAST=', 'agent'],
                   cwd=tmp, check=True, stdout=sys.stderr)
    spec = importlib.util.spec_from_file_location('private_phase', c.ROOT / 'eval/agent_shim.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.LIBRARY = tmp / 'bin/libbopl_agent.so'
    lib = mod.library()
    lib.phase_tick.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.POINTER(mod.Action), C.c_int, C.c_int]
    lib.phase_tick.restype = C.c_int
    lib.phase_rng.argtypes = lib.phase_left.argtypes = [C.c_void_p]
    lib.phase_rng.restype = C.c_uint64
    lib.phase_left.restype = C.c_int
    lib.bopl_agent_set_map.argtypes = [C.c_void_p, C.c_uint32]
    lib.bopl_agent_set_map.restype = None
    return mod


def zero(path, tmp):
    """Change only the shim delay keys on a disposable copy, preserving action rules."""
    meta = json.loads(Path(str(path) + '.json').read_text())
    cfg = meta['config']
    env = cfg['native']['env']
    assert (meta['architecture'], meta['obs_size'], meta['action_sizes'], meta['precision'],
            meta['hidden'], meta['num_layers'], meta['aim_ar'], meta['aim_fourier']) == (
                layout.V4_ARCHITECTURE, 4836, [256, 16, 5], 'float32', 512, 1, 1, 4)
    shape = meta['v4_shape']
    assert cfg['v4_shape'] == shape and layout.check_writer_bits(shape['ablate']) == 112
    assert path.stat().st_size == 4 * layout.policy_v4_weights(512, 1, aim_ar=1, aim_fourier=4, **shape)
    assert [env[k] for k in ('players', 'warmup_ticks', 'action_repeat', 'max_episode_ticks',
                             'slots', 'mode', 'stocks')] == [2, 240, 4, f.LIMIT, 3, 0, 0]
    assert layout.action_flags(cfg) == layout.action_flags(env) in (0, 5)
    cfg.update(learner_delay_ticks=0, observation_delay_ticks=0)
    digest = meta['weights_sha256']
    copy = tmp / (digest + '.bin')
    shutil.copyfile(path, copy)
    assert c.digest(copy) == digest == c.digest(path)
    Path(str(copy) + '.json').write_text(json.dumps(meta))
    return (copy, digest), layout.action_flags(cfg)


def count(e, first):
    return 1 if e < first else 2 + (e - first) // 4


def force(agent, decision):
    fn = agent.lib.bopl_agent_force
    fn.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int]
    fn.restype = None
    fn(agent.handle, *decision)


class Clock:
    def __init__(self, stack, mod, policy, row, seat, first):
        spec, self.flags = policy
        self.mod, self.first = mod, first
        a = self.agent = stack.enter_context(mod.Agent(spec[0], players=2, player=seat))
        a.lib.bopl_agent_set_map(a.handle, row['level'])
        a.reset(row['sampler'])
        assert a.is_policy and a.id == 'policy:' + spec[1] and a.observation_delay == 0
        assert a.warmup_ticks == 240 and a.max_episode_ticks == f.LIMIT and not a.decisions
        self.rng = row['sampler'] * 7 + seat
        self.left, self.runs, self.packet = 0, [0]*4, (0, 0)

    def tick(self, wire, e, forced=None):
        a = self.agent
        out = self.mod.Action()
        fresh = e == 0 or (e >= self.first and (e - self.first) % 4 == 0)
        if forced is not None:
            assert fresh
            force(a, forced)
        assert a.lib.phase_tick(a.handle, wire, len(wire), C.byref(out), self.first, self.flags) == 0
        assert a.decisions == count(e, self.first)
        packet = out.angle, out.buttons
        if fresh:
            angle, buttons, hold = a.decision
            assert packet == (angle, buttons)
            assert a.mask[angle] and a.mask[256 + buttons] and a.mask[272 + hold]
            assert np.isfinite(a.observation).all() and np.isfinite(a.logits[:277]).all()
            assert a.observation[2] == np.float32(e / f.LIMIT)
            p = layout.V4_PREVIOUS_OFFSET
            assert list(a.observation[p+3:p+12]) == [
                *((self.packet[1] >> bit) & 1 for bit in range(4)), self.left / 16,
                *(min(1, run / 16) for run in self.runs)]
            assert list(a.mask[272:277]) == [1] + [int(not (self.left or self.flags))]*4
            if self.left:
                assert np.flatnonzero(a.mask[256:272]).tolist() == [self.packet[1]]
                self.left -= 1
            else:
                if self.flags:
                    assert np.flatnonzero(a.mask[256:272]).tolist() == [0, 1, 2, 3, 4, 5, 8, 9]
                self.left = layout.HOLD_LENGTHS[hold] - 1
            self.runs = [(run + 1 if buttons & (1 << i) else 0) for i, run in enumerate(self.runs)]
            if forced is None:
                self.rng = (self.rng + 3 * 0x9E3779B97F4A7C15) % 2**64
            self.packet = packet
        assert a.lib.phase_rng(a.handle) == self.rng and a.lib.phase_left(a.handle) == self.left
        assert packet == self.packet
        return packet


def prefix(mod, policies, seat, first, latch=False):
    digest = sha256()
    with ExitStack() as stack:
        world = f.world(stack, SMOKE, seat, False)
        clocks = [Clock(stack, mod, policy, SMOKE, seat ^ i, d)
                  for i, (policy, d) in enumerate(zip(policies, (4, first)))]
        refs = [f.agent(stack, policy[0], SMOKE, seat ^ i) if d == 4 else None
                for i, (policy, d) in enumerate(zip(policies, (4, first)))]
        for e in range(32 if latch else 96):
            state = world.state
            assert e == state.header.episode_ticks and not state.header.flags & (1 | 2 | 8)
            wire = c.state_bytes(state)
            digest.update(wire)
            packets = []
            for i, (clock, ref) in enumerate(zip(clocks, refs)):
                forced = None
                if latch and i == 1:
                    # Bow in slot zero. Request a four-decision hold, then release.
                    forced = {0: (31, 2, 2), first+12: (77, 0, 0)}.get(e)
                packet = clock.tick(wire, e, forced)
                a = clock.agent
                if ref:
                    if forced is not None:
                        force(ref, forced)
                    assert ref.tick(wire) == (0, packet) and ref.decisions == a.decisions
                    if e % 4 == 0:
                        assert ref.decision == a.decision and ref.mask.tobytes() == a.mask.tobytes()
                        assert ref.observation.tobytes() == a.observation.tobytes()
                        assert ref.logits[:277].tobytes() == a.logits[:277].tobytes()
                if latch and i == 1:
                    if e < first + 12:
                        assert packet[1] == 2
                    elif e == first + 12:
                        assert packet == (77, 0) and not a.mask[258]
                packets.append(packet)
                digest.update(struct.pack('<BHH', *packet, a.decisions))
            world.step(packets[::-1] if seat else packets)
        return digest.hexdigest(), [cl.agent.decisions for cl in clocks]


def main():
    assert os.environ["BOPL_RL_FORM_BODY"] == "0"
    assert os.nice(0) >= 15 and len(os.sched_getaffinity(0)) == 1
    f.check_pins()
    assert c.digest(Path(str(DIRECT)+'.json')) == DIRECT_META
    with TemporaryDirectory() as name:
        tmp = Path(name)
        mod = build(tmp)
        legacy, direct, rival = [zero(path, tmp) for path in (c.MODEL, DIRECT, f.S2)]
        assert [legacy[1], direct[1], rival[1]] == [0, 5, 0]
        results = {}
        for seat in (0, 1):
            for first in (3, 4, 5):
                for policy in (legacy, direct):
                    args = mod, (policy, rival), seat, first
                    trace = prefix(*args)
                    assert trace == prefix(*args)
                    results[f'{policy[1]}/{seat}/{first}'] = trace
                prefix(mod, (direct, rival), seat, first, latch=True)
        print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
