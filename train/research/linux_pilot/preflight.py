"""Static inventory for two local, rendered, map-0 Linux calibration legs. Never runs Unity or reads input events."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'Tools'))
from play_vs_agent_results import assembly_path, freeze_launch, map_set, sha256

CALIBRATION = ROOT / 'native/artifacts/rl/renew_ab/direct_12401/checkpoints/policy-032768000.bin'
KIT = '16,28,14'


def pads():
    # Metadata only. js* also contains mice. Even a readable joystick can be a keyboard receiver.
    for device in sorted(Path('/sys/class/input').glob('event*')):
        try:
            node = (device / 'dev').read_text().strip()
            props = Path('/run/udev/data', 'c' + node).read_text().splitlines()
            if 'E:ID_INPUT_JOYSTICK=1' in props:
                yield dict(name=' '.join((device / 'device/name').read_text().split()),
                           virtual_path='virtual' in device.resolve().parts,
                           readable=os.access(Path('/dev/input', device.name), os.R_OK))
        except OSError:
            continue  # Unknown or unplugged; never counted as usable.


def inspect(build, model):
    game = build / 'BoplBattle.x86_64'
    data = build / 'BoplBattle_Data'
    plugins = data / 'Plugins/x86_64'
    lib = plugins / 'libbopl_agent.so'
    q32 = plugins / 'libbopl_sim_q32.so'
    launcher = ROOT / 'Tools/play-vs-agent.sh'
    assembly = assembly_path(game)
    sidecar = Path(str(model) + '.json')
    files = dict(game=game, assembly=assembly, library=lib, shadow_library=q32,
                 resources=data / 'resources.assets', launcher=launcher, model=model, sidecar=sidecar)
    hashes = {key: sha256(p) if p.is_file() else None for key, p in files.items()}
    blockers = [f'missing {key}' for key, value in hashes.items() if value is None]
    if not os.access(game, os.X_OK):
        blockers.append('player not executable')
    managed = assembly.read_bytes() if assembly.is_file() else b''
    for word in ('BOPL_LEVEL_SET', 'bopl_agent_set_map', 'RlDuelSeats', 'BOPL_AGENT_SEAT',
                 'TryLaunchKit', 'PolicyClock', 'bopl_agent_observation_delay', 'RlFrameStream',
                 'BOPL_AGENT_FRAMES', 'ShadowBegin'):
        key = word.encode('utf-16le' if word.startswith('BOPL_') else 'ascii')
        if key not in managed:
            blockers.append('assembly lacks ' + word)
    script = launcher.read_text() if launcher.is_file() else ''
    for arg in ('--seat', '--no-picker', '--maps', '--frames', '--freeze-launch', '--verify-launch', '--shadow-library'):
        if arg not in script:
            blockers.append('launcher lacks ' + arg)
    if lib.is_file():
        try:
            names = subprocess.check_output(['nm', '-D', '--defined-only', str(lib)], text=True)
            exports = {line.split()[-1] for line in names.splitlines() if line.strip()}
            for symbol in ('bopl_agent_set_map', 'bopl_agent_observation_delay', 'bopl_agent_repeat',
                           'bopl_agent_warmup_ticks', 'bopl_shadow_begin', 'bopl_shadow_check_bytes'):
                if symbol not in exports:
                    blockers.append('shim lacks export ' + symbol)
        except (OSError, subprocess.CalledProcessError):
            blockers.append('shim exports unreadable')
    config = {}
    try:
        cfg = json.loads(sidecar.read_text())['config']
        shim = lib.read_bytes() if lib.is_file() else b''
        for key in ('learner_delay_ticks', 'observation_delay_ticks', 'single_slot_only', 'renewable_hold',
                    'action_repeat', 'warmup_ticks'):
            config[key] = cfg.get(key)
            if key in cfg and key.encode() not in shim:
                blockers.append('shim lacks marker ' + key)
        for key, expected in [('action_repeat', 4), ('warmup_ticks', 240)]:
            if key in cfg and (type(cfg[key]) is not int or cfg[key] != expected):
                blockers.append(f'{key} must be {expected}')
        if not str(model).endswith('.bin'):
            raise ValueError('requires direct .bin')
        # Exercise the production fixed-policy SHA, kit pool, and strict integer D0 checks.
        # Use the actual installed paths; test the rest even when optional q32 is absent.
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            for seat in ('1', '2'):
                args = argparse.Namespace(game=game, library=lib, shadow_library=q32 if q32.is_file() else None,
                                          results=out / 'results', roster_log=None, player_log=None, out=out,
                                          catalog=None, agent=str(model), seat=seat, kit=KIT, frames=True)
                manifest = out / seat
                freeze_launch(args, manifest, seat)
                frozen = json.loads(manifest.read_text())['files']
                if any(f['sha256'] != hashes[key] for key, f in frozen.items()):
                    raise ValueError('file changed during preflight')
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as error:
        blockers.append('fixed launch: ' + str(error))
    devices = list(pads())
    if not any(p['readable'] and not p['virtual_path'] for p in devices):
        blockers.append('no readable nonvirtual-path udev joystick candidate')
    return dict(scope='static only; no loaded code, pilot, or physical input verified',
                requested=dict(bot_seats=[1, 2], kit=KIT, rl_map=0, unity_level=map_set.levels()[0], frames=True),
                sha256=hashes, config=config, joystick_candidates=devices, static_blockers=blockers)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, default=ROOT / 'Builds/Linux')
    parser.add_argument('--model', type=Path, default=CALIBRATION)
    args = parser.parse_args()
    report = inspect(args.build.resolve(), args.model.resolve())
    print(json.dumps(report, indent=2, sort_keys=True))
    sys.exit(1 if report['static_blockers'] else 0)
