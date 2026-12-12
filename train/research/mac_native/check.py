"""Stdlib-only consumer of Linux fixtures on either platform. Never starts a world."""
import ctypes as C
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import struct
import subprocess
import sys
from time import perf_counter_ns

assert __debug__ and sys.byteorder == 'little' and os.getpriority(os.PRIO_PROCESS, 0) >= 15
MAC = sys.platform == 'darwin'
if MAC:
    assert platform.machine() == 'arm64'
else:
    assert os.sched_getaffinity(0) == {10}
LIB = Path(sys.argv[1]).resolve()
L = C.CDLL(str(LIB))
P, I, U, S = C.c_void_p, C.c_int, C.c_uint32, C.c_char_p
for name, result, args in [
        ('open', P, [S, I, I, S, C.c_size_t]), ('id', S, [P]), ('set_map', None, [P, U]),
        ('reset', None, [P, U]), ('close', None, [P]), ('tick_bytes', I, [P, P, C.c_size_t, P]),
        ('decision', None, [P, C.POINTER(I)]), ('abi_version', U, []), ('logits_size', I, []),
        *[(k, P, [P]) for k in ('mask', 'observation', 'logits')],
        *[(k, I, [P]) for k in ('is_policy', 'decisions', 'repeat', 'warmup_ticks', 'observation_delay',
                               'observation_size', 'max_episode_ticks', 'search_active')]]:
    fn = getattr(L, 'bopl_agent_' + name)
    fn.restype, fn.argtypes = result, args
assert L.bopl_agent_abi_version() == 1 and L.bopl_agent_logits_size() == 277


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def command(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, input='').strip()


def hardware():
    native = '-mcpu=native' if MAC else '-march=native'
    flags = ['-O3', '-std=gnu11', native, '-ffast-math', '-fPIC']
    macros = command('cc', *flags, '-dM', '-E', '-x', 'c', '-')
    keys = ('__FAST_MATH__', '__FINITE_MATH_ONLY__', '__AVX2__', '__AVX512F__', '__FMA__',
            '__ARM_NEON', '__ARM_FEATURE_FMA', '__ARM_FEATURE_FP16_VECTOR_ARITHMETIC')
    features = {k: v for k, v in re.findall(r'^#define (\w+) (\d+)$', macros, re.M) if k in keys}
    assert features['__FAST_MATH__'] == '1'
    assert '__FAST_MATH__' not in command('cc', '-O3', '-std=gnu11', '-dM', '-E', '-x', 'c', '-')
    if MAC:
        cpu = command('sysctl', '-n', 'machdep.cpu.brand_string')
        assert 'AC Power' in command('pmset', '-g', 'batt')
        cmd = shlex.split(command('cc', *flags, '-###', '-c', '-x', 'c', '-'))
        target = cmd[cmd.index('-target-cpu') + 1]
        contract = [s for s in cmd if s.startswith('-ffp-contract=')]
    else:
        cpu = re.search(r'^model name\s+: (.+)$', Path('/proc/cpuinfo').read_text(), re.M)[1]
        target = re.search(r'-march=\s+(\w+)', command('cc', *flags, '-Q', '--help=target'))[1]
        contract = ['-ffp-contract=' + re.search(r'-ffp-contract=\S+\s+(\w+)', command(
            'cc', *flags, '-Q', '--help=optimizers'))[1]]
    return dict(cpu=cpu, arch=platform.machine(), compiler=command('cc', '--version').splitlines()[0],
                evaluator_flags=flags, evaluator_target=target, evaluator_contraction=contract,
                evaluator_macros=features, shim_fast_math=False, nice=os.getpriority(os.PRIO_PROCESS, 0))


def delta(left, right):
    # Check finiteness even on bitwise matches; count signed zeros separately via raw equality.
    a = memoryview(left).cast('f')
    assert all(map(math.isfinite, a))
    if left == right:
        return 0.0
    b = memoryview(right).cast('f')
    assert all(map(math.isfinite, b))
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def test(leg, weight, durations, wrong=False):
    seat = leg['seat'] - 1
    if wrong:
        seat = 1 - seat
    error = C.create_string_buffer(1024)
    a = L.bopl_agent_open(b'policy.bin', 2, seat, error, len(error))
    assert a, error.value
    try:
        assert L.bopl_agent_is_policy(a) and L.bopl_agent_id(a).decode() == 'policy:' + weight
        assert (L.bopl_agent_repeat(a), L.bopl_agent_warmup_ticks(a), L.bopl_agent_observation_delay(a),
                L.bopl_agent_observation_size(a), L.bopl_agent_max_episode_ticks(a)) == (4, 240, 0, 4836, 10800)
        L.bopl_agent_set_map(a, 0)
        L.bopl_agent_reset(a, 1234)
        assert not L.bopl_agent_search_active(a)
        action, decision = C.create_string_buffer(4), (I * 3)()
        bad = dict(packets=0, decisions=0, masks=0, observation_rows=0, decoder_rows=0)
        first = {}
        maxima = dict(observation_rows=0., decoder_rows=0.)
        trace = sha256()
        n = leg['packets']
        with open(leg['file'], 'rb') as f:
            for e in range(n + 1):
                size, expected, angle, buttons = struct.unpack('<IBBH', f.read(8))
                wire = f.read(size)
                assert len(wire) == size and expected == (e == n)
                if e == 0:
                    assert L.bopl_agent_tick_bytes(a, wire, size - 1, action) == -2
                t = perf_counter_ns()
                status = L.bopl_agent_tick_bytes(a, wire, size, action)
                elapsed = perf_counter_ns() - t
                assert status == expected
                actual, reserved, btn = struct.unpack('<BBH', action.raw)
                assert reserved == 0
                if status:
                    assert actual == btn == 0 and L.bopl_agent_decisions(a) == leg['decisions']
                    assert not f.read(1)
                    break
                if wrong:
                    if (actual, btn) != (angle, buttons):
                        return e
                else:
                    durations[e % 4 == 0].append(elapsed)
                count = L.bopl_agent_decisions(a)
                assert count == e // 4 + 1 and (btn & 14).bit_count() <= 1
                trace.update(f'{e} {seat} {count} {e // 4 * 4} {actual} {btn}\n'.encode())
                if (actual, btn) != (angle, buttons):
                    bad['packets'] += 1
                    first.setdefault('packets', e)
                if e % 4 == 0:
                    L.bopl_agent_decision(a, decision)
                    for key, got in [('decisions', bytes(tuple(decision))), ('masks', C.string_at(L.bopl_agent_mask(a), 277)),
                                     ('observation_rows', C.string_at(L.bopl_agent_observation(a), 4836 * 4)),
                                     ('decoder_rows', C.string_at(L.bopl_agent_logits(a), 278 * 4))]:
                        ref = f.read(len(got))
                        assert len(ref) == len(got)
                        if key in maxima:
                            maxima[key] = max(maxima[key], delta(got, ref))
                        if got != ref:
                            bad[key] += 1
                            first.setdefault(key, e)
        assert not wrong, 'seat swap not detected'
        assert (trace.hexdigest() == leg['trace_sha256']) == (bad['packets'] == 0)
        return dict(seat=seat + 1, kit=leg['kit'], mismatches=bad, first_mismatch_tick=first,
                    max_abs=maxima, reconstructed_trace_sha256=trace.hexdigest())
    finally:
        L.bopl_agent_close(a)


def timing(samples):
    s = sorted(samples)
    return dict(n=len(s), **{f'p{p}_us': s[math.ceil(len(s) * p / 100) - 1] / 1000 for p in (50, 95, 99, 100)})


def main():
    host = hardware()
    data = json.loads(Path('receipt.json').read_bytes())
    for name, h in data['sources'].items():
        assert sha(name) == h
    assert sha('policy.bin') == data['weights_sha256'] and sha('policy.bin.json') == data['sidecar_sha256']
    times = {True: [], False: []}
    rows = []
    for leg in data['legs']:
        assert sha(leg['file']) == leg['sha256']
        row = test(leg, data['weights_sha256'], times)
        row['wrong_seat_first_packet_difference'] = test(leg, data['weights_sha256'], times, wrong=True)
        rows.append(row)
    assert MAC or not any(any(r['mismatches'].values()) for r in rows)
    print(json.dumps(dict(host=host, shim_sha256=sha(LIB), receipt_sha256=sha('receipt.json'),
                          decision=timing(times[True]), repeat=timing(times[False]), legs=rows)))


if __name__ == '__main__':
    main()
