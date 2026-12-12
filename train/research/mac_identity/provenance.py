"""Recompute both resource labels and inventory the actual resolved inputs separately."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile

if not __debug__:
    raise RuntimeError('Integrity assertions require non-optimized Python')
assert len(os.sched_getaffinity(0)) == 1 and os.nice(0) >= 15
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD, GAME = ROOT.parent/'ExportedProject', ROOT/'game'
UNSPLIT = '9ace50827d90b8b1e60e3e494843966eb87b7e6d'
SPLIT = '4447af16fde2ec5ac83fd9add7e16f46f423a0ec'
UNITY = ('Assets', 'Packages', 'ProjectSettings')
REFERENCE = 'Assets/Resources/SimulationReference.txt'
SIM = ('sim/Gameplay', 'sim/Native', 'sim/Export', 'sim/UnityShim', 'sim/Host')


def sha(stream):
    return hashlib.file_digest(stream, 'sha256').hexdigest()


def file_sha(p):
    with p.open('rb') as f:
        return sha(f)


def receipt(files):
    data = json.dumps(files, sort_keys=True, separators=(',', ':')).encode()
    return dict(files=len(files), content_sha256=hashlib.sha256(data).hexdigest())


def archive(repo, commit, paths):
    files = {}
    with subprocess.Popen(['git','archive',commit,*paths], cwd=repo, stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode='r|') as tar:
            for entry in tar:
                if entry.isfile():
                    assert entry.name not in files
                    files[entry.name] = sha(tar.extractfile(entry))
                else:
                    assert entry.isdir(), entry.name
        assert proc.wait() == 0
    return files


def inventory(base, paths):
    out = {}
    for path in paths:
        for directory, dirs, names in os.walk(base/path):
            if path in SIM:
                dirs[:] = [d for d in dirs if d not in ('bin', 'obj')]
            for name in names:
                file = Path(directory)/name
                out[str(file.relative_to(base))] = file_sha(file)
    return out


def manifest(repo, anchor, commit):
    manifest = json.loads(subprocess.check_output(['git','show',f'{anchor}:native/data/full-reference.json'], cwd=repo))
    files = archive(repo, commit, UNITY)
    digest = receipt(files)['content_sha256']
    assert manifest == dict(schema='bopl-source-pin-v1', commit=commit, content_sha256=digest, files=files)
    assert subprocess.check_output(['git','show',f'{anchor}:{REFERENCE}'], cwd=repo, text=True).strip() == digest
    return files


def delta(a,b):
    return dict(removed=sorted(a.keys()-b.keys()), added=sorted(b.keys()-a.keys()),
                changed=sorted(k for k in a.keys() & b.keys() if a[k] != b[k]))


def main(tmp):
    older = 'c5b73bb0e17f2a87a7c19d3de24d78403a910e77'
    newer = 'b3816cc9f444af44b5ac36bff9279de7271b8c31'
    old = manifest(OLD, UNSPLIT, older)
    new = manifest(GAME, SPLIT, newer)
    assert json.loads((ROOT/'native/data/full-reference.json').read_text())['files'] == new
    assert (GAME/REFERENCE).read_text().strip() == receipt(new)['content_sha256']
    header = (ROOT/'train/bopl_shadow.h').read_text()
    assert re.findall(r'^#define BOPL_SHADOW_RUST_SOURCE "([0-9a-f]{64})"', header, re.M) == [receipt(old)['content_sha256']]
    diff = delta(old,new)
    assert (len(old),len(new),len(diff['removed'])) == (5199,5181,18) and not diff['added'] and not diff['changed']
    prior = archive(OLD, UNSPLIT, [*UNITY,'native/reference-export','sim/Gameplay'])
    unity = {k:v for k,v in prior.items() if k.startswith(('Assets/','Packages/','ProjectSettings/'))}
    assert (GAME/'Assets/Bridge').resolve(strict=True) == ROOT/'bridge'
    current = inventory(GAME, UNITY)  # walk the one bridge directory link explicitly below
    bridge = inventory(ROOT, ['bridge'])
    for path, value in bridge.items():
        rel = path.removeprefix('bridge/')
        key = ('Assets/' if rel.startswith('Editor/') else 'Assets/Scripts/Assembly-CSharp/') + rel
        assert key not in current
        current[key] = value
    assert all(unity[k] == current[k] for k in diff['removed'])
    exports = inventory(ROOT,['native/reference-export'])
    assert len(exports) == 131 and exports == {k:v for k,v in prior.items() if k.startswith('native/reference-export/')}
    compiler = inventory(ROOT,SIM)
    assert compiler == inventory(tmp,SIM) and file_sha(ROOT/'Makefile') == file_sha(tmp/'Makefile')
    sim_diff = delta(*({k:v for k,v in source.items() if k.startswith('sim/Gameplay/')} for source in (prior,compiler)))
    rust = inventory(ROOT,['native/src'])
    for filename in ['native/Cargo.toml','native/Cargo.lock','native/build.rs']:
        rust[filename] = file_sha(ROOT/filename)
    embedded = re.findall(r'\("BOPL_\w+", "([^"]+)"\)', (ROOT/'native/build.rs').read_text())
    data = {'game/native/'+s:file_sha(GAME/'native'/s) for s in embedded}
    assert len(data) == 12 and hashlib.sha256(b'').hexdigest() not in data.values()
    release = tmp/'q32/release'
    # Cargo's top-level .d is shared by all crate types. The rustc .d for
    # the cdylib distinguishes release inputs from the three test fixtures.
    deps, = release.rglob('bopl_sim.d')
    targets, = [line.split(': ',1) for line in deps.read_text().splitlines() if 'libbopl_sim.so: ' in line]
    assert Path(targets[0]).samefile(release/'libbopl_sim.so')
    used = {str((ROOT/'native'/p).relative_to(ROOT)) for p in targets[1].split()}
    assert used == {p for p in rust if p.startswith('native/src/') and '/bin/' not in p and p != 'native/src/fixed.rs'} | {p for p in data if '/data/' in p}
    version = lambda *cmd: subprocess.check_output(cmd, text=True).strip()
    assert version('git','-C',str(GAME),'rev-parse','HEAD') == SPLIT
    report = dict(old_pin=dict(commit=older, **receipt(old)), new_pin=dict(commit=newer, **receipt(new)),
        removed_but_now_in_bridge=diff['removed'],
        changed_since_old_pin=sorted(k for k in diff['removed'] if old[k]!=current[k]),
        relocated_unchanged_since_unsplit=len(diff['removed']), unsplit_commit=UNSPLIT, game_commit=SPLIT,
        unsplit_unity=receipt(unity), resolved_unity_at_original_paths=receipt(current), bridge=receipt(bridge),
        unity_delta_since_unsplit=delta(unity,current), sim_gameplay_delta_since_unsplit=sim_diff,
        reference_exports_unchanged=receipt(exports), dotnet_source_snapshot=receipt(compiler),
        rust_sources=receipt(rust), rust_compiled=receipt({p:rust[p] for p in rust if p in used}), build_data=receipt(data), embedded_data=receipt({p:data[p] for p in data if p in used}),
        versions=dict(dotnet=version('dotnet','--version'), cargo=version('cargo','--version'), rustc=version('rustc','--version')),
        verifier_hashes={p.name:file_sha(p) for p in HERE.iterdir() if p.suffix in ('.py','.sh')},
        roots={p:file_sha(ROOT/p) for p in ('train/bopl_shadow.h','train/bopl_shadow.c','game/'+REFERENCE,
            'native/data/full-reference.json','sim/Export/settings.json','bridge/RlObservation.cs','sim/Gameplay/RlObservation.cs')})
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
