"""Replay the all-1 draw and native counters. No run trace reads or CUDA imports."""
from collections import Counter
import json

import numpy as np
from operator import index
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dc_train.deals import xorshift, MASK, require
from mix_design.design import ARMS
from dc_run.engine import count_record
from response.run import canonical

IDS = tuple(i for i in range(2,39) if i not in (12,15))


def stream(seed, i, maps, historical):
    """First yield = identity reset, second = routed reset. Slots are physical, never swapped."""
    main = ((i ^ seed)*747796405 + 2891336453) & MASK
    side = ((i*2654435761) & MASK) ^ seed ^ 0x9e3779b9
    require(main and side, 'degenerate RNG')
    maps = sorted(maps)
    while True:
        world = xorshift(main)
        main = xorshift(world)
        arena = maps[main % len(maps)]
        slots = []
        for _ in range(6):
            main = xorshift(main)
            slots.append(IDS[main % len(IDS)])
        if historical:
            side = xorshift(side)
        yield world, arena, side & 1 if historical else 0, *slots


def enriched(counts, live):
    """Produce the *one* record observed and serialized. Native snapshot lacks bank settings."""
    telemetry = counts['telemetry']
    require(len(telemetry) == 16, 'telemetry width')
    episodes = telemetry[12]  # BOPL_EPISODES sums terminals over learner seats, not matches.
    require(type(episodes) in (float, int) and 0 <= episodes <= 245760000 and int(episodes) == episodes,
            'noninteger learner terminals')
    return dict(count_record(counts, live), learner_terminals=int(episodes))


class Audit:
    """Consume the post-routing reset and every rollout, never an optimizer callback."""
    def __init__(self, arm, seed, maps, updates):
        self.a = ARMS[arm]
        require(type(seed) is int and 0 < seed < 2**31 and len(set(maps)) == len(maps) == 111
                and all(type(m) is int and 0 <= m < 124 for m in maps), 'bad seed/maps')
        require(type(updates) is int and 0 < updates <= 10000, 'bad duration')
        self.updates = updates
        self.n = -1
        self.failed = False
        self.streams = [stream(seed, i, maps, self.a.bank(i) != -1) for i in range(self.a.workers)]
        for rng in self.streams:
            next(rng)
        self.current = [next(rng) for rng in self.streams]
        self.ordinal = [2] * self.a.workers
        self.latest_reset = [0] * self.a.workers
        self.maps = Counter()
        self.groups = {k: Counter() for k in ('self','bank0','bank1')}
        self.kits = {k: Counter() for k in ('self','historical_learner','frozen')}

    def complete(self, i, bank, observed):
        _, arena, seat, *ids = self.current[i]
        self.maps[str(arena)] += 1
        group = self.groups['self' if bank == -1 else f'bank{bank}']
        group['games'] += 1
        group['boundary_witnessed' if observed else 'reconstruction_only'] += 1
        if bank == -1:
            self.kits['self'].update(ids)
        else:
            group[f'learner_seat_{seat}'] += 1
            self.kits['historical_learner'].update(ids[3*seat:3*seat+3])
            self.kits['frozen'].update(ids[3*(1-seat):3*(1-seat)+3])
        self.current[i] = next(self.streams[i])

    def record(self, layout, kits, pins, counts, live, trace, counters):
        record = enriched(counts, live)
        self.observe(layout, kits, pins, record)
        trace.write(np.column_stack((layout, kits, pins)).astype('<i4', copy=False).tobytes())
        counters.write(canonical(record))

    def observe(self, layout, kits, pins, counts):
        require(not self.failed, 'invalidated audit')
        self.failed = True
        n = self.n + 1
        require(n <= self.updates and len(layout) == len(kits) == len(pins) == self.a.workers, 'wrong boundary')
        expected = self.a.clocks(n)
        for key, target in (("delays", [1,1]), ("flags", [1,1]), ("writers", [0,0])):
            require(counts.get(key) == target and all(type(v) is int for v in counts[key]), "bank "+key)
        for k in ('learner_steps','game_steps','opponent_game_decisions'):
            require(type(counts[k]) is int and counts[k] == expected[k], 'clock: '+k)
        for i, row in enumerate(layout):
            bank = self.a.bank(i)
            route = tuple(map(index, row))
            require(len(route) == 22, 'layout width')
            ordinal = route[6]
            delta = ordinal - self.ordinal[i]
            require(0 <= delta <= (128 if n else 0), 'reset count')
            # An active episode must be younger than 10,800 ticks / repeat 4.
            # Don't credit a reset at the boundary if the previous episode had
            # to end earlier. Propagate the latest feasible reset decision.
            self.latest_reset[i] = min(128*n, self.latest_reset[i] + delta*2700)
            require(128*n - self.latest_reset[i] < 2700, 'impossible reset gap')
            for j in range(delta):
                self.complete(i, bank, j == 0)
            self.ordinal[i] = ordinal
            _, arena, seat, *ids = self.current[i]
            slots = self.a.slots(i)
            require(route == (len(slots), 2, 0 if bank == -1 else 2, bank+1, seat, bank,
                              ordinal, 128*n, *slots, *([-1]*(14-len(slots)))), 'route or seat')
            require(tuple(map(index, pins[i])) == (arena,0,0,0), 'map, bot or pin')
            require(list(map(index, kits[i])) == ids, 'physical slots')
        require(type(counts['matches']) is int and counts['matches'] == self.maps.total() and
                counts['map_matches'] == dict(self.maps) and all(type(v) is int for v in counts['map_matches'].values()),
                'completed map ledger')
        require(type(counts['learner_terminals']) is int and counts['learner_terminals'] ==
                counts['matches'] + self.groups['self']['games'], 'learner terminal ledger')
        self.n = n
        self.failed = False

    def finish(self, bank_games, ledger_games):
        require(not self.failed and self.n == self.updates, 'incomplete trace')
        by_bank = [self.groups[f'bank{i}']['games'] for i in range(2)]
        bank_games = list(bank_games)
        require(bank_games == by_bank and all(type(v) is int for v in bank_games), 'bank ledger')
        hist = sum(by_bank)
        require(type(ledger_games) is int and hist == ledger_games, 'historical ledger')
        if self.updates == 10000:
            require(len(self.maps) == 111 and all(self.groups[f'bank{b}'][f'learner_seat_{seat}'] > 0
                                                  for b in (0,1) for seat in (0,1)), 'full coverage')
        own = self.groups['self']['games']
        require(own+hist == self.maps.total() and self.kits['historical_learner'].total() ==
                self.kits['frozen'].total() == 3*hist and self.kits['self'].total() == 6*own, 'role totals')
        return dict(clocks=self.a.clocks(self.n), matches=self.maps.total(), maps_seen=len(self.maps),
                    by_route={k:dict(g) for k,g in self.groups.items()},
                    slots_by_ability={k:{str(x):c[x] for x in IDS} for k,c in self.kits.items()})


def replay(arm, seed, maps, updates, trace, counters, bank_games, ledger_games):
    """Read exactly the files emitted by Audit.record; never infer live settings from defaults."""
    audit = Audit(arm, seed, maps, updates)
    size = audit.a.workers * 32 * 4
    for _ in range(updates + 1):
        data = trace.read(size)
        require(len(data) == size, 'short boundary trace')
        rows = np.frombuffer(data, '<i4').reshape(audit.a.workers, 32)
        line = counters.readline()
        counts = json.loads(line)
        live = [counts[k] for k in ('delays', 'flags', 'writers')]
        expected = dict(count_record(counts, live), learner_terminals=counts['learner_terminals'])
        require(line == canonical(expected), 'noncanonical counters')
        audit.observe(rows[:, :22], rows[:, 22:28], rows[:, 28:], counts)
    require(not counters.read(1) and not trace.read(1), 'extra boundary data')
    return audit.finish(bank_games, ledger_games)
