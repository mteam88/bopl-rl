"""Read-only inventory of a Mac Bopl install. Does not load binaries or run the game."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def inventory(root, policy):
    contents = root / 'Builds/macOS/BoplBattle.app/Contents'
    data = contents / 'Resources/Data'
    plugins = contents / 'Plugins'
    paths = dict(game=contents / 'MacOS/BoplBattle', assembly=data / 'Managed/Assembly-CSharp.dll',
                 assets=data / 'resources.assets', installed=plugins / 'libbopl_agent.dylib',
                 staged=root / 'native/artifacts/rl/libbopl_agent.dylib', q32=plugins / 'libbopl_sim_q32.dylib',
                 launcher=root / 'Tools/play-vs-agent-mac.sh', native=root / 'train/bopl_agent.c',
                 bridge=root / 'Assets/Bridge/RlAgent.cs', pin=root / 'train/bopl_shadow.h',
                 reference=root / 'Assets/Resources/SimulationReference.txt',
                 model=policy, sidecar=Path(str(policy) + '.json'))
    raw = {k: p.read_bytes() if p.is_file() else b'' for k, p in paths.items()}
    hashes = {k: hashlib.sha256(v).hexdigest() if v else None for k, v in raw.items()}
    config = json.loads(raw['sidecar'] or b'{}')
    fields = ('observation_delay_ticks', 'learner_delay_ticks', 'action_repeat', 'warmup_ticks', 'renewable_hold')
    clocks = {k: config.get('config', {}).get(k) for k in fields}
    ref = raw['reference'].strip()
    pin = re.search(rb'#define BOPL_SHADOW_RUST_SOURCE "([0-9a-f]{64})"', raw['pin'])
    pin = pin[1] if pin else b''
    markers = {
        'assembly': ['PolicyClock', 'bopl_agent_observation_delay', 'bopl_agent_set_map', 'ShadowBegin'],
        'installed': ['learner_delay_ticks', 'observation_delay_ticks', 'renewable_hold'],
        'launcher': ['--seat', 'BOPL_AGENT_SEAT', 'BOPL_AGENT_SHADOW'],
    }
    symbols = {k: {word: word.encode() in raw[k] for word in words} for k, words in markers.items()}
    checks = dict(model_hash_matches=bool(hashes['model'] and hashes['model'] == config.get('weights_sha256')),
                  explicit_zero_sidecar=clocks['observation_delay_ticks'] == clocks['learner_delay_ticks'] == 0,
                  assets_contain_reference=bool(ref and ref in raw['assets']),
                  shim_contains_source_pin=bool(pin and pin in raw['installed']),
                  shim_pin_matches_reference=bool(pin and pin == ref),
                  q32_installed=bool(hashes['q32']),
                  **{k+'_markers': all(v.values()) for k, v in symbols.items()})
    return dict(sha256=hashes, config=clocks, markers=symbols, checks=checks,
                source=ref.decode(), shim_source_pin=pin.decode())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('policy', type=Path, help='path to the direct .bin, relative to project root or absolute')
    args = parser.parse_args()
    print(json.dumps(inventory(Path.cwd(), args.policy), sort_keys=True, indent=2))
