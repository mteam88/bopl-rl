"""R02 prospective panel and input lock. No native code or trial outputs loaded."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
R01 = HERE.parent/'rank_next'
A = ROOT/'native/artifacts/rl'
SOURCE = A/'rank01/rank.so'
FREEZE = SOURCE.parent/'freeze.json'
FROZEN = 'd8264c8d56d83e9b034abbdd184d40afedb94882096ea3d856487aeda3b8a931'
BINDING = 'e99de62111b6ea5dd600cc2241bcfd09735240120898c93a9ea43728d94a3d3a'
BASE = 81452000
CAP = 14400
ARMS = 'RUD'
TRACKS = ('generalist', 'stress')
MAPS, DRAWS = 124, 2
GAMES = MAPS * DRAWS * len(TRACKS) * 2 * len(ARMS)
CONCRETE = [a for a in range(2, 39) if a not in (12, 15)]
MIX = ROOT/'native/data/lineups-human-mix.txt'
POOL = ROOT/'league/train_pool_v5_h512.json'
SPECIALISTS = ('close-brawl', 'magnet-pull', 'missile-curve')
MEMBERS = {m['name']: m for m in json.loads(POOL.read_bytes())['members']}
W4 = {name: MEMBERS[f'v5-exp-{name}-w4-d9'] for name in SPECIALISTS}
KITS = {name: m['loadouts']['kits'] for name, m in W4.items()}
MODELS = {'candidate': A/'v5_h512_142b/v5-142b-ema.bin',
          'generalist': A/'v5_h512_s2/run/checkpoints/policy-16418930688-ema.bin',
          **{name: ROOT/m['path'] for name, m in W4.items()}}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixtures():
    rng = np.random.Generator(np.random.PCG64(BASE))
    lineups = [[int(n) for n in row.split(',')] for line in MIX.read_text().splitlines()
               if (row := line.partition('#')[0].strip())]
    assert len({tuple(sorted(k)) for k in lineups}) == len(lineups) == 21
    assert all(len(k) == 3 and set(k) <= set(CONCRETE) for k in lineups + sum(KITS.values(), []))

    def cycle(items):
        while True:
            for i in rng.permutation(len(items)):
                yield items[i]

    def asymmetric():
        while True:
            x = rng.permutation(len(lineups))
            y = rng.permutation(len(lineups))
            while (x == y).any():
                y = rng.permutation(len(lineups))
            for i, j in zip(x, y):
                yield rng.permutation(lineups[i]).tolist(), rng.permutation(lineups[j]).tolist()

    pairs, rivals = asymmetric(), cycle(SPECIALISTS)
    own = {name: cycle(kits) for name, kits in KITS.items()}
    for i, level in enumerate(rng.permutation(MAPS).tolist()):
        for draw in range(DRAWS):
            seed = BASE + 2*(i*DRAWS+draw)
            mine, theirs = next(pairs)
            yield dict(seed=seed, level=level, draw=draw, track='generalist', opponent='generalist',
                       mine=mine, theirs=theirs)
            rival = next(rivals)
            yield dict(seed=seed+1, level=level, draw=draw, track='stress', opponent=rival,
                       mine=rng.choice(CONCRETE, 3, replace=True).tolist(), theirs=next(own[rival]))


def provenance():
    if not __debug__:
        raise RuntimeError('requires assertions')
    assert digest(FREEZE) == FROZEN and digest(SOURCE) == BINDING
    frozen = json.loads(FREEZE.read_bytes())
    assert frozen['binding'] == BINDING and frozen['inputs']['numpy'] == np.__version__
    pilot = R01.parent/'rank_retest/pilot.json'
    targets = dict(frozen['inputs']['sha256'])
    for k, v in json.loads(pilot.read_bytes())['sha256'].items():
        assert targets.setdefault(k, v) == v
    expected = {'generalist': ('fdd5252efd8236cfce95f2d99437fb3175e8032a29a59cd5def0a028ec8f6c0a',
                               'e3c2785f6f63a539953ba172f07bf9f1a21009d9a3af577b1f4185133789f171'),
                **{name: (m['id'], m['metadata_sha256']) for name, m in W4.items()}}
    for name, (weights, metadata) in expected.items():
        key = str(MODELS[name].relative_to(ROOT))
        targets[key], targets[key+'.json'] = weights, metadata
    for k, v in targets.items():
        assert digest(ROOT/k) == v, k
    for name, path in MODELS.items():
        meta = json.loads(Path(f'{path}.json').read_bytes())
        assert meta['weights_sha256'] == targets[str(path.relative_to(ROOT))], name
        assert meta['v4_shape']['ablate'] == 112 and meta['action_sizes'] == [256,16,5] and meta['aim_ar']
        assert not any(meta['config'].get(k) for k in ('single_slot_only', 'no_idle_hold', 'renewable_hold'))
    for path in [FREEZE, SOURCE, pilot, HERE/'PROTOCOL.md', HERE/'run.sh', *sorted(HERE.glob('*.py'))]:
        targets[str(path.relative_to(ROOT))] = digest(path)
    return dict(sha256=targets, python=sys.version, numpy=np.__version__)


def lock():
    return dict(inputs=provenance(), fixtures=list(fixtures()), binding=BINDING)


def pin(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


if __name__ == '__main__':
    print(pin(lock()))
