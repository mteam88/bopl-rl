"""Paired finite tables and offline exposure accounting. No trainer or trial entry point."""
from collections import Counter
from operator import index
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dc_train.deals import reset_stream, require
from mirror_train.deals import WORKERS, HORIZON, IDS
from response.run import pins


def tables(seed):
    """Shuffle design labels, independently draw all six control cells, overwrite only marked triples."""
    family = pins()['kits']['close-brawl']
    require(len(family) == 4 and len(set(map(tuple, family))) == 4, 'family changed')
    labels = [(side, k) for side in range(2) for k in range(4) for _ in range(16)] + [None]*128
    random.Random(f'GF01:positions:{seed}').shuffle(labels)
    rng = random.Random(f'GF01:broad:{seed}')
    w = [rng.choices(IDS, k=6) for _ in labels]
    gf = [row.copy() for row in w]
    for row, label in zip(gf, labels, strict=True):
        if label is not None:
            side, k = label
            row[3*side:3*side+3] = family[k]
    return {'W': w, 'GF': gf}, labels


def draw(seed, worker, maps):
    # SET without learner-first: no swaps. Only historical workers sample learner seat.
    for world, arena, row, side in reset_stream(seed, worker, maps):
        yield world, arena, row, side if worker % 2 else 0


def slots(i):
    # [48 learner | 4 x 4 live | 48 idle] per buffer, three learner rows per pair.
    buf, group = divmod(i//2, 16)
    base = 112*buf
    if i%2 == 0:
        return (base+3*group, base+3*group+1, *([-1]*12))
    bank = group%4
    assigned = [base+64+3*group+j for j in range(3)]
    assigned.insert(bank, base+48+4*bank+group//4)
    return (base+3*group+2, *assigned, *([-1]*9))


def exposure(label, historical, side):
    """Marked attacker, its defender, and all other learner decisions per step."""
    if label is None:
        return (0, 0, 1 if historical else 2)
    if not historical:
        return (1, 1, 0)
    return (1, 0, 0) if label[0] == side else (0, 1, 0)


def bounds(roles, horizon=HORIZON):
    # One step for each completed episode, possibly zero for the new active deal.
    # Allocate all remaining steps to one compatible deal to bound each marginal.
    free = horizon - len(roles) + 1
    require(roles and free >= 0, 'impossible resets')
    for v in zip(*roles, strict=True):
        fixed = sum(v[:-1])
        yield fixed + free*min(v), fixed + free*max(v)


class Audit:
    """Feed boundary snapshots in order. A failed audit cannot be resumed."""
    def __init__(self, seed, arm, maps, updates):
        require(len(maps) == len(set(maps)) == 111 and min(maps) >= 0 and max(maps) < 124, 'maps')
        require(arm in ('W','GF') and updates > 0, 'job')
        pair, self.labels = tables(seed)
        self.rows = list(map(tuple, pair[arm]))
        self.streams = [draw(seed, i, maps) for i in range(WORKERS)]
        for stream in self.streams:
            next(stream)  # discarded identity reset
        self.current = [next(stream) for stream in self.streams]
        self.ordinal = [2]*WORKERS
        self.completed = Counter()
        self.maps = Counter()
        self.ranges = Counter()
        self.n, self.updates, self.failed = -1, updates, False

    def observe(self, layout, kits, pins_readback, counts):
        require(not self.failed, 'invalidated audit')
        self.failed = True
        n = self.n + 1
        require(n <= self.updates and len(layout) == len(kits) == len(pins_readback) == WORKERS, 'shape')
        steps = n*HORIZON
        require((counts['learner_steps'], counts['game_steps'], counts['opponent_game_decisions']) ==
                (192*steps, 256*steps, 64*steps), 'clocks')
        for i, route in enumerate(layout):
            hist = i % 2
            bank = (i//2)%4 if hist else -1
            require(len(route) == 22, 'layout width')
            ordinal = index(route[6])
            delta = ordinal - self.ordinal[i]
            require(0 <= delta <= (HORIZON if n else 0), 'reset count')
            roles = []
            for j in range(delta+1):
                _, arena, row, side = self.current[i]
                roles.append(exposure(self.labels[row], hist, side))
                if j < delta:
                    self.completed[bank, side, row, int(j != 0)] += 1
                    self.maps[str(arena)] += 1
                    self.current[i] = next(self.streams[i])
            self.ordinal[i] = ordinal
            require(tuple(map(index, route)) == (5 if hist else 2, 2, 4*hist, bank+1, side, bank,
                                                 ordinal, steps, *slots(i)),
                    'worker routing')
            require(tuple(map(index, pins_readback[i])) == (arena, 0, 0, 0), 'map or pin')
            require(tuple(map(index, kits[i])) == self.rows[row], 'physical kit order')
            if n:
                for k, (lo, hi) in enumerate(bounds(roles)):
                    self.ranges[hist,k,0] += lo
                    self.ranges[hist,k,1] += hi
        require(counts['matches'] == self.maps.total() and counts['map_matches'] == dict(self.maps), 'map ledger')
        self.n, self.failed = n, False

    def finish(self, bank_games):
        require(not self.failed and self.n == self.updates, 'incomplete audit')
        games = Counter()
        for (bank, side, row, missed), count in self.completed.items():
            games[bank] += count
        require([games[b] for b in range(4)] == bank_games, 'bank ledger')
        return dict(completed=[[b,s,r,m,n] for (b,s,r,m),n in sorted(self.completed.items())],
                    learner_bounds={name: {role: [self.ranges[i,k,t] for t in range(2)]
                                          for k,role in enumerate(('marked','opposite','ordinary'))}
                                    for i,name in enumerate(('self','historical'))},
                    learner_decisions=self.n*HORIZON*192, matches=self.maps.total())
