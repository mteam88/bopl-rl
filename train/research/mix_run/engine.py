"""FM01 worker hooks. Library only; no binding import, command line or release path."""
import ctypes as C
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

from mix_design import deals, design, units
from mix_run import packing
from response import run as r
from response.run import canonical, expect, read, require


@dataclass(frozen=True)
class Job:
    arm: str
    seed: int
    short: bool
    dest: Path

    def __post_init__(self):
        require(type(self.short) is bool and type(self.seed) is int and
                (self.arm, self.seed) in units.jobs(self.short), 'unassigned arm, seed or duration')
        require(self.dest == self.dest.resolve() and self.dest.name == self.key, 'wrong job path')

    @property
    def key(self):
        return f'{self.arm.lower()}_{self.seed}'

    @property
    def geometry(self):
        return design.ARMS[self.arm]

    @property
    def updates(self):
        return 100 if self.short else 10000

    @property
    def clocks(self):
        return self.geometry.clocks(self.updates)

    @property
    def initial(self):
        return str(self.dest/'train'/r.INITIAL)

    @property
    def final(self):
        return str(self.dest/'train'/units.checkpoint(self.arm, self.short))

    def config(self):
        return design.expected(self.arm, self.seed, short=self.short)

    def contract(self):
        cfg = self.config()
        parent = r.pins()['models']['142b']
        expect(parent, **cfg['init_weights'])
        return dict(arm=self.arm, seed=self.seed, updates=self.updates, name=self.key,
                    clocks=self.clocks, initial=self.initial, endpoint=self.final,
                    argv=design.command(self.arm, self.seed, self.dest, short=self.short),
                    config_sha256=sha256(canonical(cfg)).hexdigest(), parent=cfg['init_weights'])

    def audit(self):
        return deals.Audit(self.arm, self.seed, self.config()['training_maps'], self.updates)


def inputs(t, job, contract):
    require(canonical(contract) == canonical(job.contract()) and sys.argv == contract['argv'][3:],
            'contract or CLI drift')
    a = t.arguments()
    cfg = job.config()
    g = job.geometry
    require(a.output.resolve() == job.dest/'train' and a.seed == a.pool_seed == job.seed
            and a.steps == a.checkpoint_every == job.clocks['learner_steps'] and a.schedule_steps == r.STEPS
            and a.metrics_every == r.METRICS and a.minibatch_div == 2 and a.no_eval and a.no_in_run_rating
            and not (a.resume or a.sync_server or a.sync_rank or a.dump_rows or a.ema_decay or a.kl_reference)
            and a.gpus == 1 and a.ddp_rank < 0 and a.world_size in (0, 1) and a.sync_world == 1,
            'fresh local single-device training only')
    require((a.workers, a.buffers, a.banks, a.historical_every, a.horizon, a.team_every) ==
            (g.workers, 4, 2, g.every, 128, 0) and a.learner_delay == 0 and a.v4_ablate == 112
            and not (a.single_slot_only or a.no_idle_hold or a.renewable_hold), 'geometry or D0 settings')
    require(a.v4_full_rows == '0' and a.v4_row_budget == ','.join(map(str, packing.BUDGET))
            and cfg['native']['train']['minibatch_size'] == packing.SAMPLES, 'packing mode')
    require(a.opponents == 'self' and a.pool_size == 1 and not (a.n_scripted or a.pinned_bank or a.pinned_mirror
            or a.bank_kits or a.pinned_opponents or a.opponents_file or a.bot_kit or a.bank_groups)
            and a.min_games == a.snapshot_interval == a.opponent_timeout == r.STEPS + 1, 'opponent drift')
    require(a.loadout_set is None and a.loadouts == cfg['loadouts'] and not a.mirror_share
            and a.training_maps == cfg['training_maps'], 'pool or map drift')
    require(a.init_weights.resolve() == r.ROOT/r.pins()['models']['142b']['path'] and
            t.checkpoint_identity(a.init_weights) == contract['parent'], 'wrong bootstrap')
    return a


def bank_views(lib):
    require(C.c_int.in_dll(lib, 'bopl_loadout_set_count').value == 0 and
            C.c_int.in_dll(lib, 'bopl_loadout_kit_count').value == 0 and
            not any((C.c_uint16*64).in_dll(lib, 'bopl_loadout_weights')), 'native loadout overrides')
    return tuple((C.c_int*2).in_dll(lib, 'bopl_bank_'+k) for k in ('delay', 'actflags', 'ablate'))


def check_pool(job, pool):
    limit = round((r.STEPS+1)*(job.geometry.padded/192))
    expect(pool, num_banks=2, picks=[], max_size=1, min_games=r.STEPS+1, last_snapshot_step=0,
           snapshot_interval=limit, opp_timeout_steps=limit,
           pool=[dict(path=job.initial, name='self@0', permanent=False)])
    require(len(pool['banks']) == 2 and limit > job.clocks['padded'], 'pool size or timeout')
    for b in pool['banks']:
        expect(b, group='all', cur_opp_path=job.initial, pending_opp_path=None,
               num_hist_envs=job.geometry.historical//2, opp_started_step=0)
    return [b['hist_n'] for b in pool['banks']]


def train(t, job, contract):
    """Called only with a supplied trainer. The caller must bind the runtime and lock."""
    a = inputs(t, job, contract)
    audit = job.audit()
    sp = t.native_selfplay
    state, step = sp.state, sp.step
    loads = []
    pool = None
    updates = 0
    ledger_games = None
    install = t.install_loadout_weights
    installed = False

    def uniform(module, weights):
        # binding.c copies all three tables into each environment at creation.
        # A reset-time check alone would miss a stale override copied earlier.
        nonlocal installed
        require(not installed and not weights and not loads, 'unexpected pool initialization')
        install(module, weights)
        bank_views(t.bank_kits.library(module))
        installed = True

    class Banks(sp.CheckedBackend):
        def load_frozen_bank(self, trainer, bank, path):
            require(installed and pool is None and bank == len(loads) < 2 and path == job.initial, 'unexpected bank load')
            require(t.registry.sha256_file(path) == contract['parent']['sha256'] and
                    t.registry.trained_delay(path) == t.registry.action_flags(path) == 0 and
                    t.registry.writer_ablate(path) == 112, 'wrong step-zero bank')
            super().load_frozen_bank(trainer, bank, path)
            loads.append(path)

        def save_weights(self, trainer, path):
            raise ValueError('unexpected pool snapshot')

    def preload(*args, **kwargs):
        nonlocal pool
        require(pool is None and loads == [job.initial]*2, 'expected two bank loads before pool')
        pool = state(*args, **kwargs)
        check_pool(job, pool)
        return pool

    def checked_step(trainer, backend, p, ledger, epoch):
        nonlocal updates, ledger_games
        require(p is pool and epoch == updates < job.updates and audit.n == min(epoch+2, job.updates)
                and trainer.global_step == job.geometry.clocks(epoch+1)['padded'], 'overlap clock')
        # Credit follows collection, one ahead of the optimizer until the last update.
        hist = [audit.groups[f'bank{i}']['games'] for i in range(2)]
        require(check_pool(job, p) == hist and list(ledger) == [job.initial] and
                ledger[job.initial]['games'] == sum(hist), 'historical credit')
        step(trainer, backend, p, ledger, epoch)
        ledger_games = ledger[job.initial]['games']
        require(check_pool(job, p) == hist and sum(hist) == ledger_games, 'pool changed at step')
        updates += 1

    class Vector(t.NativeVector):
        def reset(self):
            require(audit.n == -1 and pool is not None, 'missing pool or extra reset')
            check_pool(job, pool)
            super().reset()
            require(canonical(read(job.dest/'train/config.json')) == canonical(job.config()), 'device config drift')
            self.bank_lib = t.bank_kits.library(self.backend)
            self.live = bank_views(self.bank_lib)
            self.record(super().snapshot())

        def snapshot(self):
            counts = super().snapshot()
            if counts['learner_steps']:
                self.record(counts)
            return counts

        def record(self, counts):
            rows = t.bank_kits.read(self.bank_lib, self.gpu_obs_ptr, self.workers)
            audit.record(*rows, counts, self.live, trace, counters)

    accumulate = t.accumulate_overflow

    def observed(total, raw):
        # Reuse the already captured counters. No extra device reads or changes
        # to the order of the two minibatches, trainer log or optimizer.
        packing.validate(raw)
        rows.write(packing.ROW.pack(*raw))
        return accumulate(total, raw)

    with (job.dest/'packing.bin').open('xb') as rows, patch.object(t, 'accumulate_overflow', observed), \
            (job.dest/'deals.bin').open('xb') as trace, (job.dest/'counts.jsonl').open('xb') as counters, \
            patch.object(t, 'install_loadout_weights', uniform), \
            patch.object(t, 'arguments', lambda: a), patch.object(t, 'NativeVector', Vector), \
            patch.object(sp, 'CheckedBackend', Banks), patch.object(sp, 'state', preload), patch.object(sp, 'step', checked_step):
        t.main()
        expect(read(job.dest/'train/result.json'), status='complete', learner_steps=a.steps,
               step=job.clocks['game_steps'], checkpoint=job.final)
        require(updates == job.updates and rows.tell() == updates*packing.ROW.size, 'incomplete training')
        exposure = audit.finish(check_pool(job, pool), ledger_games)
    with (job.dest/'witness.json').open('xb') as witness:
        witness.write(canonical(dict(loads=loads, updates=updates, exposure=exposure)))
