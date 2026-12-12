"""Private single-core, offline same-source control. Run with run.sh."""
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess
import tempfile
import tomllib
from audit import HERE, ROOT, guard

NATIVE = ROOT/'native'
OUT = HERE/'.paired'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def source_digest():
    files = [*sorted((NATIVE/'src').rglob('*.rs')), NATIVE/'Cargo.lock', NATIVE/'Cargo.toml', NATIVE/'build.rs']
    data = re.findall(r'"((?:data|fixtures)/[^"\n]+)"', (NATIVE/'build.rs').read_text())
    assert len(data) == 12
    files.extend(ROOT/'game/native'/name for name in data)
    table = {str(p.relative_to(ROOT)):sha(p) for p in files}
    return hashlib.sha256(json.dumps(table, sort_keys=True).encode()).hexdigest()


def stage_cache(home):
    # Copy just these dependencies, not the user's cargo settings, global DB or credentials.
    prefix = 'index.crates.io-1949cf8c6b5b557f'
    cache = Path.home()/'.cargo/registry'
    def copy(rel):
        to = home/'registry'/rel
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cache/rel, to)
    copy(f'index/{prefix}/config.json')
    for pkg in tomllib.loads((NATIVE/'Cargo.lock').read_text())['package']:
        if 'source' not in pkg:
            continue
        name = pkg['name']
        sub = f'3/{name[0]}' if len(name) == 3 else f'{name[:2]}/{name[2:4]}'
        copy(f'index/{prefix}/.cache/{sub}/{name}')
        copy(f'cache/{prefix}/{name}-{pkg["version"]}.crate')


def cpu_used():
    stat = resource.getrusage(resource.RUSAGE_CHILDREN)
    return stat.ru_utime + stat.ru_stime


def main():
    guard()
    assert not OUT.exists()
    digest = source_digest()
    env = {k:v for k,v in os.environ.items() if not k.startswith(('BOPL_', 'CARGO_', 'RUSTC_'))}
    flags = '-C link-arg=-fuse-ld=bfd'
    with tempfile.TemporaryDirectory(dir=HERE) as scratch:
        tmp = Path(scratch)
        stage_cache(tmp/'cargo')
        env.update(CARGO_HOME=str(tmp/'cargo'), CARGO_NET_OFFLINE='true', BOPL_GAME_DATA=str(ROOT/'game/native'),
                   CARGO_BUILD_JOBS='1', RUSTFLAGS=f'{flags} --remap-path-prefix={tmp}=/archive-pair', TMPDIR=scratch)
        target = tmp/'target'
        result = tmp/'result'
        result.mkdir()
        receipt = dict(source_sha256=digest, script_sha256=sha(Path(__file__)), rustflags=flags,
                       compiler=subprocess.check_output(['rustc', '--version'], env=env, text=True).strip())
        for mode in ('f64', 'q32'):
            guard()
            cmd = ['cargo', 'build', '--locked', '--offline', '--release', '--lib', '-j1',
                   '--manifest-path', str(NATIVE/'Cargo.toml'), '--target-dir', str(target)]
            if mode == 'q32':
                cmd.extend(['--features', 'q32'])
            proc = subprocess.Popen(cmd, env=env, start_new_session=True)
            try:
                while proc.poll() is None:
                    guard()
                    # Parent cargo process plus its completed children and active descendants on this core.
                    ticks = 0
                    for p in Path('/proc').glob('[0-9]*/stat'):
                        try:
                            fields = p.read_text().rsplit(')', 1)[1].split()
                        except (FileNotFoundError, ProcessLookupError, PermissionError):
                            continue
                        if int(fields[2]) == proc.pid:
                            ticks += sum(map(int,fields[11:15]))
                    assert cpu_used()+ticks/os.sysconf('SC_CLK_TCK') < 295, 'build CPU limit'
                    assert sum(p.stat().st_size for p in tmp.rglob('*') if p.is_file() and p.exists()) < 900_000_000
                    try:
                        proc.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        pass
                assert proc.returncode == 0
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            lib = result/(mode+'.so')
            shutil.copyfile(target/'release/libbopl_sim.so', lib)
            receipt[mode] = sha(lib)
            print(mode, receipt[mode], 'cumulative build CPU s', cpu_used(), flush=True)
        assert receipt['q32'] != receipt['f64'] and source_digest() == digest
        (result/'receipt.json').write_text(json.dumps(receipt, sort_keys=True, indent=2)+'\n')
        result.rename(OUT)


if __name__ == '__main__':
    main()
