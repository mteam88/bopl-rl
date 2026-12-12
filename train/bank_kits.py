"""Kit pinning for frozen opponents (train.py --pinned-opponents; docs/LEAGUE.md "Kit pinning").

A frozen bank's opponent normally plays whatever kit the run deals its seat, so
an exploiter or specialist with kits of its own is handed the learner's draw and
plays off-kit. With pinning, a bank environment deals its frozen seat one of the
rows installed for the member currently loaded in its bank: [member kit |
learner kit], where a learner half of 0,0,0 keeps the learner's own draw. A
scripted bot on such a bank plays its own kit and never a space map (that match
goes to the bank's frozen weights). The C side is bopl_puffer.h
bopl_bank_kit_rows; this module installs rows and audits what was dealt.
"""
import ctypes
from collections import Counter

import numpy as np

ROWS_MAX = 64          # BOPL_BANK_KITS_MAX
LAYOUT_STRIDE = 22     # bopl_vec_layout: 8 + BOPL_MAX_SLOTS


def library(module):
    lib = ctypes.CDLL(module.__file__)
    lib.bopl_bank_kits_install.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.bopl_bank_kits_install.restype = ctypes.c_int
    lib.bopl_bot_kit_install.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.bopl_bot_kit_install.restype = ctypes.c_int
    lib.bopl_bank_kit_redraw_count.restype = ctypes.c_ulong
    lib.bopl_bank_ablate_install.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.bopl_bank_ablate_install.restype = ctypes.c_int
    lib.bopl_bank_delay_install.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.bopl_bank_delay_install.restype = ctypes.c_int
    lib.bopl_bank_actflags_install.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.bopl_bank_actflags_install.restype = ctypes.c_int
    for name in ('bopl_vec_layout', 'bopl_vec_kits', 'bopl_vec_pins'):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int], ctypes.c_int
    return lib


def member_rows(kits, mirror=False):
    """A member's declared kits (registry.kits) as rows.

    Default: [kit | 0,0,0] (frozen seat pinned, learner keeps its own draw).
    With mirror=True: emits both [kit | 0,0,0] and [kit | kit] so bopl_pin_apply
    deals 50% cross-kit defense and 50% identical-kit mirror sparring.
    """
    rows = []
    for kit in kits:
        k = [int(x) for x in kit]
        rows.append(k + [0, 0, 0])
        if mirror:
            rows.append(k + k)
    if not 1 <= len(rows) <= ROWS_MAX or any(len(r) != 6 for r in rows):
        raise ValueError(f'a pinned member needs 1..{ROWS_MAX} rows (got {len(rows)} from {kits})')
    return rows


def install(lib, bank, rows):
    """Install bank `bank`'s rows ([] = the run's own draw); returns the table generation."""
    flat = (ctypes.c_int * max(1, 6 * len(rows)))(*[int(x) for row in rows for x in row])
    gen = lib.bopl_bank_kits_install(bank, flat, len(rows))
    if gen < 0:
        raise ValueError(f'bopl_bank_kits_install refused bank {bank} rows {rows}')
    return gen


def install_bot_kit(lib, kit):
    if lib.bopl_bot_kit_install((ctypes.c_int * 3)(*[int(x) for x in kit])):
        raise ValueError(f'bopl_bot_kit_install refused {kit}')


class PinnedBackend:
    """The trainer backend native_selfplay swaps banks through, with kit pinning.

    load_frozen_bank installs the bank's rows for the member it is about to load
    (rows_by_path; any other checkpoint gets none) and then loads the weights,
    both between rollouts. Everything else is the module's.
    """
    def __init__(self, module, lib, rows_by_path):
        self.module, self.lib, self.rows_by_path = module, lib, dict(rows_by_path)
        self.loaded, self.gen = {}, {}

    def load_frozen_bank(self, trainer, bank, path):
        self.gen[bank] = install(self.lib, bank, self.rows_by_path.get(str(path), []))
        self.loaded[bank] = str(path)
        return self.module.load_frozen_bank(trainer, bank, path)

    def __getattr__(self, name):
        return getattr(self.module, name)


class WriterBackend:
    """The trainer backend, loading each frozen member with its own v4 writer bits.

    A member whose sidecar records other writer bits than the run's (a v4.1
    member in a v4.2 run, registry.WRITER_REVISIONS) keeps writing its own
    rows: load_frozen_bank installs them for the bank (bopl_bank_ablate) before
    the weights. A checkpoint without a sidecar runs the run's. Everything else
    is the wrapped backend's.
    """
    def __init__(self, module, lib, run_ablate):
        self.module, self.lib, self.run_ablate = module, lib, int(run_ablate or 0)

    def load_frozen_bank(self, trainer, bank, path):
        from league import registry
        mask = registry.writer_ablate(path)
        if self.lib.bopl_bank_ablate_install(bank, -1 if mask is None or mask == self.run_ablate else mask):
            raise ValueError(f'bank {bank}: bad writer bits {mask} for {path}')
        return self.module.load_frozen_bank(trainer, bank, path)

    def __getattr__(self, name):
        return getattr(self.module, name)


class DelayBackend:
    """Install each frozen member's trained observation delay (0|1|5|9 ticks) on bank swap.

    Sidecar-less self-play snapshots (including non-master initial weights)
    use the current learner's delay. Legacy league members keep nine ticks.
    Pass -1 to inherit the environment ring's default, not the learner's.
    """
    def __init__(self, module, lib, run_delay=9, snapshot_delay=9):
        self.module, self.lib, self.run_delay = module, lib, int(run_delay)
        self.snapshot_delay = int(snapshot_delay)

    def load_frozen_bank(self, trainer, bank, path):
        from league import registry
        delay = registry.trained_delay(path)
        if delay is None:
            delay = self.snapshot_delay
        install_val = -1 if delay == self.run_delay else int(delay)
        if self.lib.bopl_bank_delay_install(bank, install_val):
            raise ValueError(f'bank {bank}: bad delay {delay} for {path}')
        return self.module.load_frozen_bank(trainer, bank, path)

    def __getattr__(self, name):
        return getattr(self.module, name)


class ActionFlagsBackend:
    """Install each frozen member's trained action constraints (single_slot_only / no_idle_hold).

    Members with a sidecar pass their exact bitmask (0 for legacy 16-button bots,
    1/2/3 for constrained bots); sidecar-less snapshots from the current run pass
    -1 so the bank inherits the current run's learner_actflags.
    """
    def __init__(self, module, lib):
        self.module, self.lib = module, lib

    def load_frozen_bank(self, trainer, bank, path):
        from league import registry
        flags = registry.action_flags(path)
        install_val = -1 if flags is None else int(flags)
        if self.lib.bopl_bank_actflags_install(bank, install_val):
            raise ValueError(f'bank {bank}: bad actflags {flags} for {path}')
        return self.module.load_frozen_bank(trainer, bank, path)

    def __getattr__(self, name):
        return getattr(self.module, name)


def read(lib, obs_ptr, envs):
    """(layout, kits, pins) of every environment, as bopl_vec_layout / _kits / _pins arrays."""
    lay = np.empty((envs, LAYOUT_STRIDE), dtype=np.int32)
    kits = np.empty((envs, 6), dtype=np.int32)
    pins = np.empty((envs, 4), dtype=np.int32)
    p = ctypes.c_void_p(obs_ptr)
    for fn, arr in ((lib.bopl_vec_layout, lay), (lib.bopl_vec_kits, kits), (lib.bopl_vec_pins, pins)):
        if fn(p, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), arr.size) != envs:
            raise RuntimeError(f'{fn.__name__}: environment count changed')
    return lay, kits, pins


def frozen_matches(lay, kits, pins):
    """Per bank environment: (env, bank, match, side, learner kit, frozen kit, map, bot kind, pin src, pin gen)."""
    out = []
    for i in np.nonzero(lay[:, 2])[0]:
        side = int(lay[i, 4])
        out.append((int(i), int(lay[i, 5]), int(lay[i, 6]), side,
                    tuple(int(x) for x in kits[i, side * 3:side * 3 + 3]),
                    tuple(int(x) for x in kits[i, (1 - side) * 3:(1 - side) * 3 + 3]),
                    int(pins[i, 0]), int(pins[i, 1]), int(pins[i, 2]), int(pins[i, 3])))
    return out


class Audit:
    """The kits each bank's frozen seat holds, read between rollouts (no env thread runs).

    Per bank: the member loaded, how many of its environments' current matches
    were pinned under the current table (member), dealt a bot kit (bot), started
    before the last swap (earlier), and how many broke the rule (off_kit: a
    current-table match whose frozen kit is not the member's, or a bot match off
    the bot kit or on a space map). off_kit must stay 0.
    """
    def __init__(self, lib, obs_ptr, envs, backend, kits_by_path, names_by_path, bot_kit, space_maps):
        self.lib, self.obs_ptr, self.envs, self.backend = lib, obs_ptr, envs, backend
        self.kits = {path: {tuple(k) for k in kits} for path, kits in kits_by_path.items()}
        self.names, self.bot_kit, self.space = names_by_path, tuple(bot_kit) if bot_kit else None, set(space_maps)

    def __call__(self):
        lay, kits, pins = read(self.lib, self.obs_ptr, self.envs)
        banks = {}
        for _, bank, _, _, _, frozen, map_id, bot, src, gen in frozen_matches(lay, kits, pins):
            path = self.backend.loaded.get(bank)
            row = banks.setdefault(bank, dict(member=self.names.get(path, path and path.rsplit('/', 1)[-1]),
                                              pinned=path in self.kits, member_matches=0, bot=0, earlier=0,
                                              unpinned=0, off_kit=0, kits=Counter()))
            if bot:
                row['bot'] += 1
                row['off_kit'] += (self.bot_kit is not None and frozen != self.bot_kit) or map_id in self.space
            elif gen != self.backend.gen.get(bank):
                row['earlier'] += 1
            elif path in self.kits:
                row['member_matches'] += 1
                row['off_kit'] += frozen not in self.kits[path] or src != 1
            else:
                row['unpinned'] += 1
                row['off_kit'] += src != 0
            row['kits']['-'.join(map(str, frozen))] += 1
        for row in banks.values():
            row['kits'] = dict(row['kits'].most_common(6))
        return dict(banks={str(b): banks[b] for b in sorted(banks)},
                    redraws=int(self.lib.bopl_bank_kit_redraw_count()))
