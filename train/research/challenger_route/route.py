"""BR01 Step 3: learner starts at B, both frozen banks hold the assigned defender.

Library only. No launcher, no plan, no reservation: this is a feasibility
study, not a release. Trainer and binding are untouched; like dc_run.engine and
exposure.preload this wraps the trainer's Python seams.

The trainer's two step-zero calls load_frozen_bank(bank, initial) are passed
down with the defender's path instead. Everything under CheckedBackend reads
the sidecar of the path it is given, so the defender's own clock, action flags
and writer are installed, and the bytes go to the bank before the post-routing
reset and before the first rollout. The pool is NOT relabelled: see README.

`defender=None` is the B arm. The banks then keep the step-zero snapshot, which
holds B's bytes under a zero-delay sidecar. B's pinned file is refused as a
target: its sidecar is nine-tick, and the bank would play at nine ticks.
"""
import ctypes as C
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

BANKS = 2
INITIAL = 'checkpoints/policy-000000000.bin'
# binding.c stores value+1; zero inherits. Delay 0 and flags 0 are explicit,
# writer 112 equals the run's and is stored as inherit.
LIVE = ([1, 1], [1, 1], [0, 0])


def require(ok, msg):
    if not ok:
        raise RuntimeError(f'challenger route: {msg}')


def tables(lib):
    """Live views of the host tables the environment consults. Never installs."""
    return tuple((C.c_int * BANKS).in_dll(lib, 'bopl_bank_' + name) for name in ('delay', 'actflags', 'ablate'))


def inputs(a):
    require(not a.resume and a.gpus == 1 and a.ddp_rank < 0 and a.world_size in (0, 1)
            and not a.sync_server and a.sync_world == 1 and not a.sync_rank and not a.ema_decay
            and not a.kl_reference and a.no_eval and a.no_in_run_rating and a.dump_rows is None,
            'fresh local single-device training only')
    require((a.workers, a.buffers, a.banks, a.historical_every, a.horizon, a.team_every) == (192, 4, BANKS, 1, 128, 0)
            and a.learner_delay == 0 and not (a.single_slot_only or a.no_idle_hold or a.renewable_hold)
            and a.encoder == 'v4' and a.v4_ablate == 112, 'wrong geometry, delay, action flags or writer')
    # With `self` the only candidate is the step-zero snapshot. A bank that
    # ever redraws would therefore load B, not the defender.
    require(a.opponents == 'self' and a.pool_size == 1 and not (a.n_scripted or a.pinned_bank or a.pinned_mirror
            or a.bank_kits or a.pinned_opponents or a.opponents_file or a.bot_kit or a.bank_groups)
            and a.min_games == a.snapshot_interval == a.opponent_timeout > max(a.steps, a.schedule_steps),
            'pool can redraw')
    require(a.init_weights is not None, 'no initial weights')


def run(t, a, defender, parent_sha, defender_sha):
    """Train once. Check both load calls before rollout; device readback is optional."""
    inputs(a)
    output = a.output.resolve()
    initial = str(output/INITIAL)
    target = initial if defender is None else str(Path(defender).resolve())
    require(t.registry.sha256_file(a.init_weights) == parent_sha, 'wrong initial weights')
    sp = t.native_selfplay
    state, step = sp.state, sp.step
    total = a.steps // (192 * 128)
    loads, device, seen = [], [], []
    pool = None
    updates = rollouts = resets = 0

    def readback(module, trainer, bank):
        """Master bank parameters. Only the exposure binding exports this."""
        read = getattr(module, 'frozen_bank_bytes', None)
        if read is None:
            return None
        data = read(trainer, bank)
        got = sha256(data).hexdigest() if isinstance(data, bytes) else None
        require(got == defender_sha, f'bank {bank}: device weights differ from the defender')
        return got

    class Banks(sp.CheckedBackend):
        def load_frozen_bank(self, trainer, bank, path):
            require(pool is None and bank == len(loads) < BANKS and path == initial, 'unexpected bank load or swap')
            # The snapshot is the learner as loaded, saved by the device.
            require(t.registry.sha256_file(initial) == parent_sha, 'learner did not start at the parent')
            require(t.registry.sha256_file(target) == defender_sha and t.registry.trained_delay(target) == 0
                    and t.registry.action_flags(target) == 0 and t.registry.writer_ablate(target) == 112,
                    f'bank {bank}: wrong defender weights or runtime settings')
            super().load_frozen_bank(trainer, bank, target)   # size check, then delay, flags, writer, weights
            device.append(readback(self.module, trainer, bank))
            loads.append(target)

        def save_weights(self, trainer, path):
            raise RuntimeError('challenger route: unexpected pool snapshot')

    def check_pool(p):
        # The pool keeps naming `initial`. Rewriting it to the defender makes
        # credit() fail, or step() reload B: test_route.py shows both.
        require(p is not None and p is pool and loads == [target]*BANKS and p['num_banks'] == len(p['banks']) == BANKS
                and not p['picks'] and p['pool'] == [dict(path=initial, name='self@0', permanent=False)]
                and all(b['group'] == 'all' and b['cur_opp_path'] == initial and b['pending_opp_path'] is None
                        and b['num_hist_envs'] == 96 for b in p['banks']), 'pool drift or pending swap')

    def preload(*args, **kwargs):
        nonlocal pool
        require(pool is None and loads == [target]*BANKS, 'expected two bank loads before pool setup')
        pool = state(*args, **kwargs)
        check_pool(pool)
        return pool

    def checked_step(trainer, backend, p, ledger, epoch):
        nonlocal updates
        require(epoch == updates < total and updates + 1 <= rollouts <= updates + 2, 'update or rollout out of order')
        check_pool(p)
        step(trainer, backend, p, ledger, epoch)
        check_pool(p)
        updates += 1
        if updates == total:
            device.extend(readback(backend, trainer, b) for b in range(BANKS))

    class Vector(t.NativeVector):
        def reset(self):
            nonlocal resets
            require(not resets, 'extra vector reset')
            check_pool(pool)
            super().reset()
            self.live = tables(t.bank_kits.library(self.backend))
            self.witness()
            resets += 1

        def witness(self):
            live = tuple(list(v) for v in self.live)
            require(live == LIVE, f'live bank delay, flags or writer drift: {live}')
            seen.append(live)

        def snapshot(self):
            nonlocal rollouts
            counts = super().snapshot()
            # Overlap collects batch one before update zero and none in the last.
            if counts['learner_steps'] > rollouts * 192 * 128:
                rollouts += 1
                require(resets == 1 and counts['learner_steps'] == rollouts * 192 * 128, 'wrong rollout counters')
                self.witness()
            return counts

    with patch.object(t, 'arguments', lambda: a), patch.object(t, 'NativeVector', Vector), \
            patch.object(sp, 'CheckedBackend', Banks), patch.object(sp, 'state', preload), patch.object(sp, 'step', checked_step):
        t.main()
    check_pool(pool)
    require(updates == rollouts == total and resets == 1 and len(seen) == 1 + total, 'incomplete training')
    require(t.registry.sha256_file(target) == defender_sha and t.registry.sha256_file(initial) == parent_sha,
            'weights changed on disk during training')
    return dict(parent_sha256=parent_sha, defender_sha256=defender_sha, redirected=defender is not None,
                loads=loads, updates=updates, table_checks=len(seen), live=[list(v) for v in LIVE],
                # None on the training binding: it has no device readback.
                device_sha256=device if any(device) else None)
