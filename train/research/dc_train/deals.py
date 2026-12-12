"""Offline audit of copied bank_kits.read + counters.snapshot arrays. No trainer hooks."""
from collections import Counter
from operator import index


MASK = (1 << 32) - 1
WORKERS, HORIZON, ROLLOUTS = 192, 128, 10000


def xorshift(x):
    x ^= (x << 13) & MASK
    x ^= x >> 17
    return x ^ ((x << 5) & MASK)


def reset_stream(seed, worker, maps):
    """Yield (world seed, map, table index, learner seat) in activation order, incl. setup."""
    maps = sorted(maps)
    main = ((worker ^ seed) * 747796405 + 2891336453) & MASK
    side = ((worker * 2654435761) & MASK) ^ seed ^ 0x9e3779b9 or 1
    while True:
        world = xorshift(main)
        pick = xorshift(world)
        main = xorshift(pick)
        side = xorshift(side)
        yield world, maps[pick % len(maps)], main % 256, side & 1


def slots(i):
    """Compact [48 primary | 24 bank0 | 24 bank1 | 48 idle] in each of four buffers."""
    buff, j = divmod(i, 48)
    base = buff * 144
    live = base + 48 + 24 * (j % 2) + j // 2
    idle = base + 96 + j
    return (base+j, *((idle, live) if j % 2 else (live, idle)), *([-1]*11))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


class BoundaryAudit:
    """Feed a verified recipe and one snapshot at setup and after each finished rollout.

    Count *completed* episodes only. A completed deal is witnessed iff it was the
    active config of that worker at an earlier sampled boundary. Never infer that
    a just-reset config has already received a learner decision.
    """
    def __init__(self, seed, rows, maps):
        self.rows = [tuple(map(index, r)) for r in rows]
        require(len(self.rows) == 256 and all(len(r) == 6 for r in self.rows), 'table shape')
        require(len(maps) == len(set(maps)) == 111, 'map shape')
        self.streams = [reset_stream(seed, i, maps) for i in range(WORKERS)]
        for stream in self.streams:
            next(stream)  # create_pufferl identity reset; no decisions
        self.current = [next(stream) for stream in self.streams]  # post-permutation reset
        self.ordinal = [2] * WORKERS
        self.witnessed = Counter()
        self.reconstructed = Counter()
        self.completed_maps = Counter()
        self.n = -1
        self.failed = False

    def observe(self, layout, kits, pins, counts):
        require(not self.failed, 'invalidated audit')
        self.failed = True  # never reuse a partially advanced stream after any error
        n = self.n + 1
        require(n <= ROLLOUTS and len(layout) == len(kits) == len(pins) == WORKERS, 'boundary shape')
        steps = n * HORIZON
        total = WORKERS * steps
        require((counts['learner_steps'], counts['game_steps'], counts['opponent_game_decisions']) ==
                (total, 2*total, total), 'missing or extra rollout')
        for i, row in enumerate(layout):
            route = tuple(map(index, row))
            require(len(route) == 22, 'layout width')
            ordinal = route[6]
            delta = ordinal - self.ordinal[i]
            require(0 <= delta <= (HORIZON if n else 0), f'worker {i}: impossible reset count')
            for k in range(delta):
                _, arena, deal, seat = self.current[i]
                self.completed_maps[str(arena)] += 1
                (self.reconstructed if k else self.witnessed)[deal, seat] += 1
                self.current[i] = next(self.streams[i])
            self.ordinal[i] = ordinal
            _, arena, deal, seat = self.current[i]
            bank = i % 2
            require(route == (3, 2, 2, 1+bank, seat, bank, ordinal, steps, *slots(i)),
                    f'worker {i}: routing, seat or steps')
            require(tuple(map(index, pins[i])) == (arena, 0, 0, 0), f'worker {i}: map, bot or pin')
            expected = self.rows[deal]
            physical = expected[3:] + expected[:3] if seat else expected
            require(tuple(map(index, kits[i])) == physical, f'worker {i}: table row or slot order')
        require(counts['matches'] == self.completed_maps.total() and
                counts['map_matches'] == dict(self.completed_maps), 'completed matches by map')
        self.n = n
        self.failed = False

    def check_setup_slots(self, host_slots):
        """Optional cross-check of *initial* dense v4 host slices only (not packed steps)."""
        require(not self.failed and self.n == 0, 'setup slots only before first rollout')
        self.failed = True
        require(len(host_slots) == 576, 'host row count')
        for i, (_, _, deal, _) in enumerate(self.current):
            learner, *banks = slots(i)
            kit = self.rows[deal]
            for phys, ids in ((learner, kit), (banks[i%2], kit[3:]+kit[:3])):
                block = host_slots[phys]
                require(len(block) == 24 and all(len(r) == 18 and r[0] in (0, 1) for r in block),
                        'v4 slot layout')
                actual = sorted((r[1], r[3], r[17]) for r in block if r[0])
                expected = sorted((int(j < 3), (j % 3)/2, ability) for j, ability in enumerate(ids))
                require(actual == expected, f'worker {i}: initial v4 slot IDs or ownership')
        self.failed = False

    def finish(self):
        require(not self.failed and self.n == ROLLOUTS, 'incomplete audit')
        return {k: [[c[r, 0], c[r, 1]] for r in range(256)] for k, c in
                [('boundary_witnessed', self.witnessed), ('reconstruction_only', self.reconstructed)]}
