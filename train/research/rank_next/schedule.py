"""R01: immutable world assignments; the arm key is separate from the fixture generator."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
A = ROOT/'native/artifacts/rl'
BASE = 81383000
MIX = ROOT/'native/data/lineups-human-mix.txt'
POOL = ROOT/'league/train_pool_v5_h512.json'
SPECIALISTS = 'blink-plat bow-zoning close-brawl drill-pin kickoff-blitz magnet-pull shrink-eat'.split()
W5 = {m['name']: m for m in json.loads(POOL.read_bytes())['members']}
MODELS = {'candidate': A/'v5_h512_142b/v5-142b-ema.bin', 'generalist': A/'v5_h512_70b_elastic/v5_h512_70b_ema.bin'}
IDS = {'candidate': 'b6b0a6a1cec4583362f06882bb050e659df44fb906c8c564279be111e09c2e1e',
       'generalist': '11b48c0ddbcb1d51cd4296fe15feb1e23dab44c86d880960a760d2e82e85e2cb'}
KITS = {}
for name in SPECIALISTS:
    member = W5[f'v5-exp-{name}-w5-d9']
    MODELS[name] = ROOT/member['path']
    IDS[name] = member['id']
    KITS[name] = member['loadouts']['kits']


def fixtures():
    rng = np.random.default_rng(BASE)
    levels = rng.permutation(124).tolist()
    lineups = [[int(n) for n in row.split(',')] for line in MIX.read_text().splitlines()
               if (row := line.partition('#')[0].strip())]
    pool = [n for n in range(1, 39) if n not in (12, 15)]

    def cycle(items):
        while True:
            for index in rng.permutation(len(items)):
                yield items[index]

    regular, stress = cycle(lineups), cycle(SPECIALISTS)
    for idx, level in enumerate(levels):
        seed = BASE + 2*idx
        kit = next(regular)
        yield dict(seed=seed, level=level, track='generalist', opponent='generalist',
                   mine=rng.permutation(kit).tolist(), theirs=rng.permutation(kit).tolist())
        rival = next(stress)
        yield dict(seed=seed+1, level=level, track='stress', opponent=rival,
                   mine=rng.choice(pool, 3).tolist(), theirs=KITS[rival][rng.integers(len(KITS[rival]))])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance():
    files = [MIX, POOL, ROOT/'native/target/release/libbopl_sim.so', ROOT/'native/fixtures/movement.rep',
             A/'libbopl_policy_eval.so']
    for name, path in MODELS.items():
        assert digest(path) == IDS[name], name
        sidecar = Path(f'{path}.json')
        if name in SPECIALISTS:
            assert digest(sidecar) == W5[f'v5-exp-{name}-w5-d9']['metadata_sha256']
        files.extend([path, sidecar])
    files += [ROOT/p for p in ('train/eval_binding.c', 'train/policy_eval.c', 'sim/abi/bopl_rl.c',
                                'eval/environment.py', 'eval/search_policy.py', 'eval/layout.py',
                                'eval/telemetry.py', 'eval/evaluation_protocol.py', 'eval/elo_ladder.py', 'native/tools/reference.py',
                                'eval/kill_credit.py', 'eval/native_policy.py', 'league/games.py', 'league/registry.py',
                                'train/research/proposals/probe.c', 'train/research/rank_retest/rank.c')]
    files += sorted((ROOT/'train').glob('*.h')) + sorted((ROOT/'sim/abi').glob('*.h'))
    files += [HERE/p for p in ('PROTOCOL.md', 'DESIGN.md', 'schedule.py', 'gate.py', 'build.sh',
                                'run.sh', 'play.py', 'score.py', 'preflight.py', 'preflight.sh')]
    files += sorted(HERE.glob('*.c'))
    return dict(numpy=np.__version__, sha256={str(f.relative_to(ROOT)): digest(f) for f in files})
