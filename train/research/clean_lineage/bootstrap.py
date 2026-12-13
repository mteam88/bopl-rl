"""Does the pinned in-process ABI consult the nominal bootstrap? Linux CPU only."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ABI = ROOT/'sim/abi'
RL = ROOT/'native/artifacts/rl'
LIB = RL/'libbopl_sim.so'
OBJ = RL/'exposure01-fp32-build/native/artifacts/rl/bopl_rl.o'
PINS = {
    LIB: '26d86e6a698d32fd6a5f290c3e21257ba121bac2acff5c59c3be02ddf084614a',
    OBJ: 'a59812c54dd46f9080fe4a0a6490d7713af8aa932c64ac6fe7da5422c04f608c',
    ABI/'bopl_rl.c': '4e15c58762627f4d86740ac80c08c4df7985656d83005e330cd1b270eab3b319',
    ABI/'bopl_rl.h': '0f613699dc53eeb403cec84646a778d6c5b0bf44627c554bd5b02e40ab35562b',
}
SYSTEM = {'/etc/ld.so.preload', '/etc/ld.so.cache', '/lib64/libc.so.6',
          '/lib64/libgcc_s.so.1', '/lib64/libm.so.6'}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def guard():
    for d in (ROOT, ROOT/'train', HERE.parent, HERE, ROOT/'native', RL.parent, RL, OBJ.parents[3]):
        require(not os.path.lexists(d/'PAUSE'), f'paused: {d}')
    for p, h in PINS.items():
        require(p.is_file() and p.resolve() == p and digest(p) == h, f'input drift: {p}')


def inspect(text, exe, control, bootstrap, expected=None):
    """Strict local strace dialect: fail on extra paths, split calls or unknown events."""
    opened, exits, attempts = [], set(), []
    lines = text.splitlines()
    require(lines and lines[0].split()[1].startswith('execve('), 'missing exec')
    pid = lines[0].split()[0]
    for i, line in enumerate(lines):
        tid, event = line.split(maxsplit=1)
        require(tid.isdecimal() and tid not in exits, 'bad thread id')
        if event == '+++ exited with 0 +++':
            exits.add(tid)
            continue
        require(tid == pid and ('<' not in event) and '"...' not in event, 'unparsed syscall')
        if not i:
            require(event.startswith(f'execve("{exe}", ["{exe}"], ') and event.endswith('= 0'), 'wrong exec')
            continue
        call = re.fullmatch(r'(openat|access|newfstatat)\((?:AT_FDCWD, )?"([^"\\]+)", ([^"]+)\)\s+= (.+)', event)
        require(call, 'unexpected syscall: '+event)
        name, path, args, rc = call.groups()
        if path == str(bootstrap):
            require(expected is not None and name == 'openat' and args == 'O_RDONLY', 'bootstrap access')
            require(rc.isdecimal() or rc.startswith('-1 ENOENT '), 'unexpected calibration result')
            attempts.append(rc.isdecimal())
        else:
            require(path in SYSTEM | {str(control), str(LIB)}, 'unregistered path: '+path)
            if name == 'openat':
                require(rc.isdecimal() and args in ('O_RDONLY', 'O_RDONLY|O_CLOEXEC'), 'unexpected open')
                opened.append(path)
    require(len(exits) == 125 and pid in exits and lines[-1].split()[0] == pid, 'incomplete trace')
    require(opened.count(str(control)) == opened.count(str(LIB)) == 1, 'control or library missing')
    require(attempts == ([] if expected is None else [expected]), 'calibration mismatch')
    return len(lines)-len(exits)


def run(folder):
    env = dict(HOME=str(folder), PATH='/usr/bin:/bin', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
               RAYON_NUM_THREADS='1', BOPL_RL_FORM_BODY='1', BOPL_RL_ABILITY_SPAWNS='0',
               BOPL_RL_GAME=str(LIB), BOPL_RL_LOG_DIR=str(folder), BOPL_RL_NO_RECORD='1')
    control = folder/'control'
    control.write_bytes(b'!')
    results = {}
    for build, source in [('object', OBJ), ('source', ABI/'bopl_rl.c')]:
        guard()
        exe = folder/build
        subprocess.run(['/usr/bin/cc','-O2','-Wall','-Wextra','-Werror','-I',ABI,HERE/'bootstrap.c',source,
                        '-ldl','-pthread','-o',exe], check=True, cwd=folder, env=env, timeout=30)
        for present in (False, True):
            boot = folder/(build+('.bad.rep' if present else '.absent.rep'))
            if present:
                boot.write_bytes(b'?not a replay')
            for calibrate in (False, True):
                guard()
                key = f'{boot.name}.{"calibrate" if calibrate else "test"}'
                trace, states = folder/(key+'.trace'), folder/(key+'.bin')
                flags = dict(env, PROBE_CONTROL=str(control), PROBE_LOG=str(folder/'world.log'),
                             BOPL_RL_BOOTSTRAP=str(boot))
                if calibrate:
                    flags['PROBE_CALIBRATE'] = '1'
                with states.open('xb') as out:
                    subprocess.run(['/usr/bin/strace','-f','-s','4096','-e','trace=%file','-o',trace,exe],
                                   check=True, cwd=folder, env=flags, stdout=out, timeout=30)
                text = trace.read_text()
                calls = inspect(text, exe, control, boot, present if calibrate else None)
                if calibrate:
                    try:
                        inspect(text, exe, control, boot)
                    except ValueError as exc:
                        require(str(exc) == 'bootstrap access', 'wrong refusal')
                    else:
                        raise ValueError('detector missed intentional bootstrap open')
                require((boot.read_bytes() == b'?not a replay') if present else not os.path.lexists(boot), 'bootstrap drift')
                results[key] = dict(calls=calls, trace=digest(trace), size=states.stat().st_size, state=digest(states))
    guard()
    require(len({r['state'] for r in results.values()}) == 1 and results[key]['size'] > 0, 'state drift')
    return dict(folder=str(folder), runs=results, inputs={str(p.relative_to(ROOT)):digest(p)
                for p in [*PINS,HERE/'bootstrap.c',HERE/'bootstrap.py']})


if __name__ == '__main__':
    require(sys.dont_write_bytecode and os.sched_getaffinity(0) == {8} and os.getpriority(os.PRIO_PROCESS,0) == 19
            and os.getenv('CUDA_VISIBLE_DEVICES') == '' and not any(k.startswith('BOPL') for k in os.environ),
            'use CPU8 nice 19 -B CUDA hidden without BOPL overrides')
    guard()
    path = Path(tempfile.mkdtemp(dir='/tmp',prefix='bopl-bootstrap-'))
    print(path, file=sys.stderr)
    report = json.dumps(run(path), sort_keys=True, indent=2)+'\n'
    (path/'report.json').write_text(report)
    print(report, end='')
