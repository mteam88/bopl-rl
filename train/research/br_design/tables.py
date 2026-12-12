"""BR01 pure table generator for the isolated training interpreter."""
import random
from dc_train import plan as training
from response import run as rsp
from response.run import require

# First seven distinct high blocks of Random('BR01:replication:unit:1').sample(range(18000,40000),12).
SEEDS = (27579, 30518, 38969, 30381, 38067, 38683)
CANARY = 38315


def draw(seed, used):
    """Carry exclusions across historical draws only; do not condition new units on each other."""
    rng = random.Random(f'response01-{seed}')
    defenders = []
    while len(defenders) < 256:
        kit = rng.choices(rsp.IDS, k=3)
        key = tuple(sorted(kit))
        if key not in used:
            defenders.append(kit)
            used.add(key)
    original = [k + d for k, d in zip(rsp.pins()['kits'][training.FAMILY]*64, defenders, strict=True)]
    rng.shuffle(original)
    learner = random.Random(f'DC01:{seed}')
    return original, [learner.choices(rsp.IDS, k=3) + r[3:] for r in original]


def lineups(seed):
    require(type(seed) is int and seed in (*SEEDS, CANARY), 'unexpected training unit')
    return draw(seed, set())[1]
