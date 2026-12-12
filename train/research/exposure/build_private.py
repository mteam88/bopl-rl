"""Build one disposable, audited binding. Never write to the installed trainer."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
A = ROOT / 'native/artifacts/rl'
BUILD = A / 'exposure01-fp32-build'
UPSTREAM, = (A / 'dependencies').glob('PufferLib-*')
PRIVATE = BUILD / 'dependency'
PATCH = HERE / 'readback.patch'
WEIGHTS = HERE.parent / 'response_debug/weights.patch'
ROLLOUT = ('bopl_rollout.cu', 'bopl_rollout_v4.cu')


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def inputs():
    paths = [Path(__file__).resolve(), PATCH, WEIGHTS, UPSTREAM/'ocean/nethack/glyph_map.h', ROOT/'train/build.py', ROOT/'train/bopl.ini']
    for d in [ROOT/'sim/abi', ROOT/'train']:
        paths += [p for p in d.iterdir() if p.suffix in {'.patch', '.cu', '.cuh', '.c', '.h'} and p.is_file()]
    for d in ['src', 'pufferlib', 'config']:
        paths += [p for p in (UPSTREAM/d).rglob('*') if p.is_file() and p.suffix not in {'.pyc', '.so'}]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def receipt():
    binding, = (PRIVATE/'pufferlib').glob('_C.*.so')
    overlay = BUILD/'native/artifacts/rl/puffer-overlay'
    sources = inputs()
    for rel, expected in sources.items():
        src = ROOT/rel
        if src.is_relative_to(UPSTREAM):
            copied = src.relative_to(UPSTREAM)
            if copied == Path('config/bopl.ini'):
                expected = sources['train/bopl.ini']
            if digest(PRIVATE/copied) != expected:
                raise RuntimeError('copied dependency drift: '+rel)
    return dict(inputs=sources, binary=digest(binding), arch='sm_120',
                patched={f: digest(BUILD/'train'/f) for f in ROLLOUT},
                overlay={f: digest(overlay/f) for f in ['bindings.cu', 'pufferlib.cu']},
                python=sys.version, device_tested=False)


def main():
    if os.getenv('CUDA_VISIBLE_DEVICES') != '' or Path(sys.prefix) != A/'venv':
        raise SystemExit("use CUDA_VISIBLE_DEVICES='' native/artifacts/rl/venv/bin/python -B")
    record = BUILD/'receipt.json'
    if sys.argv[1:] == ['--verify']:
        if receipt() != json.loads(record.read_bytes()):
            raise RuntimeError('private binding drift')
    elif not sys.argv[1:]:
        start = inputs()
        BUILD.mkdir(mode=0o700, exist_ok=False)
        for name in start:
            path = ROOT/name
            if path.is_relative_to(UPSTREAM):
                target = PRIVATE/path.relative_to(UPSTREAM)
            elif path.parent in (ROOT/'train', ROOT/'sim/abi'):
                target = BUILD/name
            else:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        # Fix both rollout sources in the private tree. The bank readback patch
        # instead targets the generated PufferLib overlay, after the Bopl patches.
        subprocess.run(['patch', '--fuzz=0', '-p1', '-i', str(WEIGHTS)], cwd=BUILD, check=True)
        script = BUILD/'train/build.py'
        marker = '# binding.c holds the observation writer'
        text = script.read_text()
        if text.count(marker) != 1:
            raise RuntimeError('inspect new build.py')
        hook = f'subprocess.run(["patch", "--fuzz=0", "-p1", "-i", {str(PATCH)!r}], cwd=overlay, check=True)\n'
        script.write_text(text.replace(marker, hook+marker))
        subprocess.run([sys.executable, '-B', str(script), '--device', 'cuda', '--cuda-arch', 'sm_120',
                        '--puffer', str(PRIVATE)], cwd=BUILD, check=True)
        data = receipt()
        if data['inputs'] != start:
            raise RuntimeError('inputs changed while compiling')
        record.write_text(json.dumps(data, indent=2, sort_keys=True)+'\n')
    else:
        raise SystemExit('usage: build_private.py [--verify]')
    print('build receipt', digest(record))


if __name__ == '__main__':
    main()
