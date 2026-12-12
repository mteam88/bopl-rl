"""D01: preload exact frozen opponents before the first post-routing reset.

Library only; no student launcher. Single-process only.
This wraps the trainer's public Python seams, not its native kernels. The pool
must agree with the four actual load calls at step zero and never redraw. At
reset and EVERY rollout barrier we read the exported bank tables and each
live environment's routing, counters, pin provenance and current dealt kit.
Even plain uses the native kit path: four empty, generation-one bank tables
keep side selection and reset timing matched, without overriding any kits.
The private FP32 binding reads back bank parameters at load and after the last
update, not packed actor caches or every intra-rollout reset.
"""
import ctypes as C
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
import recipe
from recipe import LEARNER, PHYSICAL


def require(ok, msg):
    if not ok:
        raise RuntimeError(f'D01: {msg}')


def inputs(t, a, arm):
    # Import only AFTER the trainer: the offline probe mocks the native import
    # in its own copy of train.py. Never use that copy to train.
    import pufferlib
    import pufferlib.selfplay as selfplay
    native = vars(pufferlib).get('_C')
    backend = selfplay._C
    with patch.object(sys, 'path', sys.path.copy()):
        import registry_pair as pair
    require(Path(pair.__file__).resolve() == Path(__file__).resolve().with_name('registry_pair.py')
            and vars(pufferlib).get('_C') is native and selfplay._C is backend
            and t.native_selfplay is pair.sp is sys.modules['native_selfplay'], 'trainer imports changed')
    require(arm in (*pair.ARMS, 'plain'), 'unknown arm')
    require(not a.resume and a.gpus == 1 and a.ddp_rank < 0 and a.world_size in (0, 1)
            and not a.sync_server and a.sync_world == 1 and not a.sync_rank
            and a.no_eval and a.no_in_run_rating and a.dump_rows is None, 'need fresh single-process training only')
    require((a.workers, a.buffers, a.banks, a.historical_every, a.horizon, a.team_every) == (128, 4, 4, 2, 128, 0)
            and a.steps == recipe.STEPS == recipe.UPDATES * LEARNER < pair.FREEZE
            and a.minibatch_div == 2 and a.seed in recipe.SEEDS and a.pool_seed == a.seed, 'unexpected geometry or partial update')
    require(a.learner_delay == 0 and not (a.single_slot_only or a.no_idle_hold or a.renewable_hold)
            and a.encoder == 'v4' and a.v4_ablate == 112, 'need D0, original action flags and writer')
    require(not (a.n_scripted or a.pinned_bank or a.pinned_mirror or a.mirror_share)
            and a.loadouts == t.resolve_loadouts(pool=t.loadout_pool('all-1')),
            'need all-1 pool without scripts, mirrors or pin overrides')
    require(a.min_games == a.snapshot_interval == a.opponent_timeout == pair.FREEZE, 'unfrozen pool')
    require(t.registry.sha256_file(pair.PINS) == pair.PIN_SHA, 'source pins changed')
    init = json.loads(pair.PINS.read_text())['models']['142b']
    require(a.init_weights and a.init_weights.resolve() == (ROOT / init['path']).resolve()
            and t.registry.sha256_file(a.init_weights) == init['sha256']
            and t.registry.sha256_file(str(a.init_weights) + '.json') == init['metadata_sha256'], 'wrong 142b init')
    directory = a.opponents_file.resolve().parent.parent if a.opponents_file else None
    require(sys.argv[1:] == recipe.arguments(pair, directory, arm, a.output.resolve(), a.seed),
            'unexpected arguments; use the exact D01 recipe')
    if arm == 'plain':
        require(a.opponents == 'self' and not (a.opponents_file or a.bank_kits or a.pinned_opponents)
                and a.bank_groups in ('', 'all,all,all,all'), 'plain must be self only')
        # Enable only after checking the CLI did not supply any pins. PinnedBackend
        # will install zero rows in each bank, using the same C path as the teachers.
        a.bank_kits = True
        return None, None, [], [init['sha256']] * 4
    require(a.opponents == 'teacher' and a.opponents_file and a.pinned_opponents == ['auto']
            and a.bank_kits and a.bank_groups == ','.join(pair.GROUPS), 'expected one exclusive pinned bank')
    directory = a.opponents_file.resolve().parent
    require(directory.name == arm and a.opponents_file.resolve() == directory / 'registry.json', 'wrong registry arm')
    receipt = json.loads((directory.parent / 'receipt.json').read_text())
    family = receipt['family']
    require(family == recipe.FAMILY, 'wrong teacher family')
    selected, kits = pair.sources(family)
    require(receipt['schema'] == 1 and receipt['sources'] == selected and receipt['kits'] == kits
            and receipt['pins_sha256'] == pair.PIN_SHA
            and receipt['arms'][arm] == pair.stage(directory, selected[arm], kits, create=False), 'registry mismatch')
    return family, str(directory / 'teacher.bin'), kits, [init['sha256']] * 3 + [selected[arm]['sha256']]


def tables(lib):
    """Live views, not copies. See binding.c bopl_bank_{delay,kits}_install."""
    return ((C.c_int * 4).in_dll(lib, 'bopl_bank_delay'),
            (C.c_int * 4).in_dll(lib, 'bopl_bank_actflags'),
            (C.c_int * 4).in_dll(lib, 'bopl_bank_ablate'),
            (C.c_int * 4).in_dll(lib, 'bopl_bank_kit_gen'),
            (C.c_int * 2 * 4).in_dll(lib, 'bopl_bank_kit_count'),
            (C.c_uint8 * 6 * 64 * 2 * 4).in_dll(lib, 'bopl_bank_kit_rows'))


def run(t, arm):
    a = t.arguments()
    family, teacher, kits, hashes = inputs(t, a, arm)
    output = a.output.resolve()
    initial = str(output / 'checkpoints/policy-000000000.bin')
    paths = [initial] * 3 + [teacher or initial]
    groups = ['all'] * 3 + ['pinned' if teacher else 'all']
    sp = t.native_selfplay
    state, step = sp.state, sp.step
    loads = []
    pool = None
    updates = rollouts = resets = teacher_steps = 0
    total = a.steps // LEARNER

    loaded, final = [], []

    def verify_bank(module, trainer, bank):
        read = getattr(module, 'frozen_bank_bytes', None)
        require(callable(read), 'missing frozen_bank_bytes: need the private binding')
        data = read(trainer, bank)
        digest = sha256(data).hexdigest() if isinstance(data, bytes) else None
        require(digest == hashes[bank], f'bank {bank}: device weight mismatch')
        return digest

    class Banks(sp.CheckedBackend):
        def load_frozen_bank(self, trainer, bank, path):
            require(pool is None and bank == len(loads) < 4 and path == initial, 'unexpected bank load or swap')
            target = paths[bank]
            require(t.registry.sha256_file(target) == hashes[bank] and t.registry.trained_delay(target) == 0
                    and t.registry.action_flags(target) == 0 and t.registry.writer_ablate(target) == 112,
                    f'bank {bank}: wrong weights or runtime settings')
            super().load_frozen_bank(trainer, bank, target)
            loaded.append(verify_bank(self.module, trainer, bank))
            loads.append(target)

        def save_weights(self, trainer, path):
            raise RuntimeError('D01: unexpected pool snapshot')

    def check_pool(p):
        require(p is pool and loads == paths and p['num_banks'] == 4 and not p['picks']
                and [b['group'] for b in p['banks']] == groups
                and [b['cur_opp_path'] for b in p['banks']] == paths
                and all(b['pending_opp_path'] is None and b['num_hist_envs'] == 16 for b in p['banks'])
                and [m['path'] for m in sp.candidates(p, 'all')] == [initial]
                and [m['path'] for m in sp.candidates(p, 'pinned')] == ([teacher] if teacher else []),
                'pool changed, swapped or armed a swap')

    def preload(*args, **kwargs):
        nonlocal pool
        require(pool is None and loads == paths, 'pool initialized before loading all four banks')
        pool = state(*args, **kwargs)
        require([b['cur_opp_path'] for b in pool['banks']] == [initial] * 4, 'unexpected pool bootstrap')
        pool['banks'][3]['cur_opp_path'] = paths[3]
        check_pool(pool)
        return pool

    def checked_step(trainer, backend, p, ledger, epoch):
        nonlocal updates
        require(epoch == updates and updates < total and updates + 1 <= rollouts <= updates + 2,
                'unexpected update or missing rollout check')
        check_pool(p)
        step(trainer, backend, p, ledger, epoch)
        check_pool(p)
        updates += 1
        if updates == total:
            final.extend(verify_bank(backend, trainer, b) for b in range(4))

    class Vector(t.NativeVector):
        def reset(self):
            nonlocal resets
            require(not resets and pool is not None, 'unexpected vector reset')
            check_pool(pool)
            env = json.loads((output / 'config.json').read_text())['native']['env']
            require(env['learner_delay'] == 0 and env['observation_delay'] == 9
                    and env.get('bank_kits', 0) == 1 and not env['scripted_kinds'], 'wrong native config')
            self.kit_lib = t.bank_kits.library(self.backend)
            self.banks_live = tables(self.kit_lib)
            self.expected = np.asarray(self.expected_layout())
            super().reset()
            self.check(0)
            resets += 1

        def check(self, n):
            nonlocal teacher_steps
            delays, flags, writers, gen, counts, rows = self.banks_live
            # Zero in this array means *inherit D9*, not zero ticks.
            require(list(delays) == [1] * 4, f'rollout {n}: non-D0 frozen bank')
            # Stored as value+1. Writer -1 inherits the fixed student writer.
            require(list(flags) == [1]*4 and list(writers) == [0]*4, f'rollout {n}: bank action or writer drift')
            require(list(gen) == [1] * 4, f'rollout {n}: kit table generation changed')
            for b in range(4):
                expected = [k + [0, 0, 0] for k in kits] if b == 3 else []
                slot = gen[b] & 1
                require(counts[b][slot] == len(expected)
                        and [list(row) for row in rows[b][slot][:len(expected)]] == expected,
                        f'rollout {n}: bank {b} kit table changed')
            lay, dealt, pins = t.bank_kits.read(self.kit_lib, self.gpu_obs_ptr, self.workers)
            require(np.array_equal(lay[:, [0, 1, 2, 3, 5]], self.expected) and np.all(lay[:, 7] == n * a.horizon),
                    f'rollout {n}: routing or per-environment decisions changed')
            frozen = lay[:, 2] != 0
            pinned = (lay[:, 5] == 3) & bool(teacher)
            require(not pins[:, 1].any() and np.array_equal(pins[:, 2], pinned)
                    and np.array_equal(pins[:, 3], frozen)
                    and np.isin(lay[frozen, 4], (0, 1)).all(), f'rollout {n}: missing, stale or extra pin or bot')
            if teacher:
                frozen_kits = dealt.reshape(-1, 2, 3)[pinned, 1 - lay[pinned, 4]]
                require(len(frozen_kits) == 16 and all(k in kits for k in frozen_kits.tolist()),
                        f'rollout {n}: off-kit teacher')
                teacher_steps = int(lay[pinned, 7].sum())

        def snapshot(self):
            nonlocal rollouts
            c = super().snapshot()
            if c['learner_steps']:
                # In overlap mode the first batch precedes update 0. Audit here,
                # not at selfplay.step, which sees batch 2 twice in a 2-update run.
                rollouts += 1
                require(resets == 1 and rollouts <= total and c['learner_steps'] == rollouts * LEARNER
                        and c['game_steps'] == rollouts * PHYSICAL
                        and c['opponent_game_decisions'] == rollouts * (PHYSICAL - LEARNER), 'wrong rollout counters')
                self.check(rollouts)
            return c

    with patch.object(t, 'arguments', lambda: a), patch.object(t, 'NativeVector', Vector), \
            patch.object(sp, 'CheckedBackend', Banks), patch.object(sp, 'state', preload), patch.object(sp, 'step', checked_step):
        t.main()
    result = json.loads((output / 'result.json').read_text())
    require(result['status'] == 'complete' and total == updates == rollouts and resets == 1
            and result['learner_steps'] == a.steps and result['step'] == total * PHYSICAL,
            'incomplete training; no exposure receipt')
    check_pool(pool)
    require(loaded == final == hashes and teacher_steps == (2048 * total if teacher else 0),
            'missing device readbacks or wrong exposure')
    receipt = dict(schema=2, device_load_sha256=loaded, device_final_sha256=final,
                   seed=a.seed, config_sha256=t.registry.sha256_file(output / 'config.json'),
                   endpoint=t.checkpoint_identity(Path(result['checkpoint'])), status='complete', arm=arm, family=family, updates=updates, rollout_checks=rollouts,
                   reset_checks=resets, learner_steps=a.steps, game_steps=result['step'], teacher_steps=teacher_steps,
                   bank_delay_ticks=[0] * 4, learner_delay_ticks=0, bank_weights_sha256=hashes,
                   pinned_envs=[0, 0, 0, 16 if teacher else 0], off_kit=0, swaps=0, checkpoint=result['checkpoint'])
    t.atomic_json(output / 'exposure.json', receipt)
    return receipt
