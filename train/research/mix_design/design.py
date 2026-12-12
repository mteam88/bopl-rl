"""Counterfactual F/M configurations only. Never dispatch a trainer or allocate a study."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dc_run import study as dc
from response import run as r
from response.run import require


@dataclass(frozen=True)
class Arm:
    workers: int
    every: int

    @property
    def historical(self):
        return self.workers // self.every

    @property
    def padded(self):
        return 2*self.workers + self.historical  # one idle bank slot per historical worker

    def bank(self, i):
        require(0 <= i < self.workers, 'worker index')
        return (i // self.every) % 2 if (i+1) % self.every == 0 else -1

    def slots(self, i):
        """Physical rows in native slot order for worker i, sans unused -1 tail."""
        bank = self.bank(i)
        per_buffer = self.historical // 4
        buffer, worker = divmod(i, self.workers // 4)
        base = buffer * (self.padded // 4)
        group = worker // self.every
        first = base + group * (2*self.every - 1)
        if bank == -1:
            return first, first+1
        live = base + 48 + bank * (per_buffer // 2) + group // 2
        idle = base + 48 + per_buffer + group
        return first + 2*(self.every-1), *((idle, live) if bank else (live, idle))

    def clocks(self, updates):
        require(type(updates) is int and 0 <= updates <= 10000, 'update count')
        steps = 128*updates
        return dict(learner_steps=192*steps, game_steps=2*self.workers*steps,
                    opponent_game_decisions=self.historical*steps, padded=self.padded*steps,
                    self_play_learner=2*(self.workers-self.historical)*steps)


ARMS = {'F': Arm(192, 1), 'M': Arm(128, 2)}


def command(arm, seed, dest, *, short=False):
    a = ARMS[arm]
    parent = r.ROOT / r.pins()['models']['142b']['path']
    cmd = r.command(seed, dest, parent)
    j = cmd.index('--loadout-set')
    require(cmd[j:j+3] == ['--loadout-set', str(dest/'lineups.txt'), '--loadout-learner-first'], 'table flags')
    cmd[j:j+3] = ['--loadout-pool', 'all-1']
    for flag, value in [('--workers', a.workers), ('--historical-every', a.every),
                        ('--steps', r.METRICS if short else r.STEPS),
                        ('--checkpoint-every', r.METRICS if short else r.STEPS)]:
        require(cmd.count(flag) == 1, 'ambiguous CLI option')
        cmd[cmd.index(flag)+1] = str(value)
    return cmd


def expected(arm, seed, *, short=False):
    """Predict the complete config from the closed D01 reference, not from a probe."""
    a = ARMS[arm]
    cfg = r.read(dc.reference(r.SEEDS[0]))
    n = cfg['native']
    clocks = a.clocks(100 if short else 10000)
    for sub in (cfg, cfg['selfplay'], n, n['env'], n['train']):
        require(sub['seed'] == r.SEEDS[0], 'seed location')
        sub['seed'] = seed
    cfg.update(steps=clocks['game_steps'], learner_steps=clocks['learner_steps'], workers=a.workers,
               historical_every=a.every, evaluation_baseline=None, evaluation_baseline_identity=None,
               loadouts=dict(mode='pool', fixed=[2,4,14], pool=r.IDS, lineups=[], set_file=None,
                             no_dup=False, mirror_share=0.0))
    cfg['selfplay'].update(historical_games_per_bank=a.historical//2,
                           native_steps_per_learner_decision=a.padded/192)
    n['vec'].update(total_agents=a.padded, num_threads=a.workers,
                    frozen_bank_pct=(a.historical//8 + .000001)/(a.padded//4))
    # Round in native float32, not Python double. C truncates the minibatch count.
    ratio = np.nextafter(np.float32(192/a.padded), np.float32(np.inf))
    n['train'].update(replay_ratio=float(ratio), total_timesteps=clocks['padded'])
    require(int(ratio*np.float32(a.padded*128)/np.float32(n['train']['minibatch_size'])) == 2,
            'minibatch count')
    mask = sum(1 << k for k in r.IDS)
    del n['env']['loadout_learner_first']
    n['env'].update(historical_every=a.every, loadout_pool=mask & 0x7fffffff, loadout_pool_hi=mask >> 31)
    return cfg
