"""D01 proposed training contract. No launch path or mutation of the installed trainer."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location('response_recipe', HERE.parent / 'response/run.py')
rsp = module_from_spec(spec)
spec.loader.exec_module(rsp)
FAMILY = 'close-brawl'
SEEDS = tuple(41017 + 256*i for i in range(8))
UPDATES = 16000
LEARNER, PHYSICAL = 24576, 32768
STEPS = UPDATES * LEARNER


def arguments(pair, directory, arm, dest, seed):
    if arm not in ('plain', 'w4', 's3') or seed not in SEEDS:
        raise ValueError('unknown arm or seed')
    bank = pair.bank_args(directory, arm) if arm != 'plain' else [
        '--opponents', 'self', '--min-games', str(pair.FREEZE), '--snapshot-interval', str(pair.FREEZE),
        '--opponent-timeout', str(pair.FREEZE)]
    return ['--output', str(dest), '--init-weights', str(pair.ROOT / rsp.pins()['models']['142b']['path']),
            '--game', str(rsp.GAME), '--steps', str(STEPS), '--schedule-steps', str(STEPS),
            '--checkpoint-every', str(STEPS), '--metrics-every', str(rsp.METRICS), '--seed', str(seed),
            *'--learner-delay 0 --workers 128 --buffers 4 --banks 4 --historical-every 2 --loadout-pool all-1'.split(),
            *rsp.common_args(), *bank]
