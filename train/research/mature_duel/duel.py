"""MD01: one fixed CPU generalist duel. No score before the complete receipt."""
import argparse
from collections import Counter
from contextlib import ExitStack
import ctypes as C
import fcntl
from hashlib import sha256
from itertools import permutations, product
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
from statistics import mean, stdev
import struct
import sys
from tempfile import TemporaryDirectory, NamedTemporaryFile
import time

HERE = Path(__file__).resolve().parent
if not __debug__ or not sys.dont_write_bytecode:
    raise RuntimeError('Use python -B without -O')
for key in list(os.environ):
    if key.startswith('BOPL'):
        del os.environ[key]
sys.path.insert(0, str(HERE.parent / 'form_screen'))
import screen as f
from screen import c, layout, np

os.environ['BOPL_RL_FORM_BODY'] = '0'
OUT = c.ART / 'mature_duel01'
RECEIPT = OUT / 'receipt.json'
RIVAL = c.ART / 'v5_h512_70b_elastic/v5_h512_70b_ema.bin'
DOMAIN = 'MD01-q32-20261212-v1'
CELLS = ('iid', 'reordered')
N = 124 * 2 * 4 * 2 * 2
CUTOFF = 6960
SMOKE_HASH = '6960049ae5e1767c1ca000b1ec2e23bfcab7f46d525f23879429d97439494efa'


def canonical(obj):
    return (json.dumps(obj, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()


def checksum(obj):
    return sha256(canonical(obj)).hexdigest()


def draw(key, n):
    for retry in range(100):
        x = int.from_bytes(sha256(f'{DOMAIN}/{key}/{retry}'.encode()).digest(), 'big')
        if x < 2**256 - 2**256 % n:
            return x % n
    raise RuntimeError('SHA rejection limit')


def schedule(smoke=False):
    rows, seeds = [], set()
    for level, cell, deal in product(range(124), CELLS, range(4)):
        if smoke and (level != (0 if cell == 'iid' else 17) or deal != 0):
            continue
        key = f'{"smoke" if smoke else "score"}/{level}/{cell}/{deal}'
        def kit(tag):
            return [f.ALL[draw(f'{key}/{tag}/{j}', len(f.ALL))] for j in range(3)]
        left = kit('a')
        if cell == 'iid':
            right = kit('b')
        else:
            # Condition on there being another distinct ordering. Retain doubles.
            i = 0
            while len(set(left)) == 1:
                i += 1
                left = kit(f'redraw{i}')
            orders = sorted(set(permutations(left)) - {tuple(left)})
            right = list(orders[draw(key+'/order', len(orders))])
            assert left != right and sorted(left) == sorted(right)
        world, sampler = (draw(f'{key}/{k}', 2**32) for k in ('world', 'sampler'))
        assert 0 not in (world, sampler) and world != sampler and seeds.isdisjoint((world, sampler))
        seeds.update((world, sampler))
        for swap, seat in product(range(2), repeat=2):
            rows.append(dict(level=level, cell=cell, deal=deal, swap=swap, seat=seat, world=world,
                             sampler=sampler, kits=[right, left] if swap else [left, right]))
    assert len(rows) == (8 if smoke else N)
    return rows


def freeze(rows, pilot):
    assert len(f.ALL) == 35 and f.LIMIT == 10800
    assert len({r[k] for r in rows+pilot for k in ('world','sampler')}) == (N+8)//2
    pins = json.loads((f.HERE/'pins.json').read_text())
    pins = {k:v for k,v in pins.items() if 'v5_h512_s2/' not in k and not k.endswith('.md')}
    assert {str(p.relative_to(c.ROOT)) for p in (c.MODEL, c.SIDECAR, c.AGENT, c.RESEARCH, c.SIMS['q32'])} <= pins.keys()
    pins[str(RIVAL.relative_to(c.ROOT))] = '11b48c0ddbcb1d51cd4296fe15feb1e23dab44c86d880960a760d2e82e85e2cb'
    pins[str(RIVAL.relative_to(c.ROOT))+'.json'] = '5e4a358b0d7edca48be4a4e6545c9c49d64c5693a660a8afe350999258611e06'
    for name, digest in pins.items():
        assert c.digest(c.ROOT/name) == digest, name
    for path in [Path(__file__).resolve(), HERE/'README.md', f.HERE/'pins.json',
                 c.ROOT/'eval/telemetry.py', c.ROOT/'eval/evaluation_protocol.py']:
        pins[str(path.relative_to(c.ROOT))] = c.digest(path)
    for path in (c.MODEL, RIVAL):
        meta = json.loads(Path(str(path)+'.json').read_text())
        cfg, env = meta['config'], meta['config']['native']['env']
        assert [meta[k] for k in ('hidden','num_layers','aim_ar','aim_fourier')] == [512,1,1,4]
        assert meta['v4_shape'] == cfg['v4_shape'] and not layout.action_flags(env)
        assert [env[k] for k in ('players','warmup_ticks','action_repeat','max_episode_ticks',
                                 'slots','mode','stocks')] == [2,240,4,f.LIMIT,3,0,0]
    return dict(protocol='MD01', namespace=DOMAIN, schedule_sha256=checksum(rows), games=N,
                smoke_sha256=checksum(pilot), inputs=pins, python=sys.version, numpy=np.__version__)


def guard():
    assert os.sched_getaffinity(0) == {9} and os.nice(0) >= 15 and len(os.listdir('/proc/self/task')) == 1
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and os.environ['BOPL_RL_FORM_BODY'] == '0'
    assert os.environ['BOPL_RL_ABILITY_SPAWNS'] == '0' and os.environ['BOPL_RL_NO_RECORD'] == '1'
    for folder in [HERE, OUT, c.ART, *(c.ART/k for k in ('horizon01','teacher_screen01','defense01',
                                                        'response01','single01','mirror01','mirror01/panel'))]:
        assert not (folder/'PAUSE').exists(), f'paused: {folder}'
    assert shutil.disk_usage(c.ART).free > 28 * 2**30, 'low disk'
    assert int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0]) > 4*2**20, 'low RAM'


class Clock:
    """Unmodified installed shim; phase_probe.Clock invariants specialized to sync, legacy."""
    def __init__(self, actor):
        self.a, self.packet, self.left, self.runs = actor, (0, 0), 0, [0]*4

    def tick(self, wire, e):
        a = self.a
        status, packet = a.tick(wire)
        assert status == 0 and a.decisions == e//4 + 1
        if e % 4 == 0:
            angle, buttons, hold = a.decision
            assert packet == (angle, buttons) and 0 <= angle < 256 and 0 <= buttons < 16 and 0 <= hold < 5
            assert a.mask[angle] and a.mask[256+buttons] and a.mask[272+hold]
            assert np.isfinite(a.observation).all() and np.isfinite(a.logits[:277]).all()
            assert a.observation[2] == np.float32(e / f.LIMIT)
            p = layout.V4_PREVIOUS_OFFSET
            assert a.observation[p+3:p+12].tolist() == [*((self.packet[1] >> bit) & 1 for bit in range(4)),
                                                       self.left / 16, *(min(1, x/16) for x in self.runs)]
            assert a.mask[272:277].tolist() == [1] + [int(not self.left)]*4
            if self.left:
                assert np.flatnonzero(a.mask[256:272]).tolist() == [self.packet[1]]
                self.left -= 1
            else:
                self.left = layout.HOLD_LENGTHS[hold] - 1
            self.runs = [x+1 if buttons & (1<<i) else 0 for i,x in enumerate(self.runs)]
            self.packet = packet
        assert self.packet == packet
        return packet


def play(row, specs):
    guard()
    seat, sd, trace = row['seat'], None, sha256()
    with ExitStack() as stack:
        w = f.world(stack, row, seat, False)
        assert Path(w.game).resolve() == c.SIMS['q32'].resolve()
        clocks = [Clock(f.agent(stack, specs[i ^ seat], row, i)) for i in range(2)]
        for e in range(f.LIMIT+1):
            state = w.state
            h = state.header
            assert h.episode_ticks == e and h.player_count == 2 and not h.flags & 8
            wire = c.state_bytes(state)
            trace.update(wire)
            if h.entity_count:
                entity = type(state.entities[0])
                flags = np.ndarray((h.entity_count,), dtype='<u4', buffer=wire,
                    offset=C.sizeof(h)+2*C.sizeof(state.players[0])+entity.flags.offset,
                    strides=(C.sizeof(entity),))
                assert not int(np.bitwise_or.reduce(flags)) & (3 << 24)
            if sd is None and h.sudden_death:
                sd = e
            if h.flags & 1:
                assert e and all(cl.a.decisions == (e+3)//4 for cl in clocks)
                return dict(ticks=e, sd_tick=sd, timeout=bool(h.flags & 2),
                            won=[bool(p.flags & 2) for p in state.players[:2]], trace=trace.hexdigest())
            assert e < f.LIMIT and not h.flags & 2
            packets = [cl.tick(wire, e) for cl in clocks]
            for packet in packets:
                trace.update(struct.pack('<BH', *packet))
            w.step(packets)
    raise AssertionError('no terminal')


def smoke(pilot, specs):
    start, cpu = time.monotonic(), time.process_time()
    first = [play(r, specs) for r in pilot]
    assert first == [play(r, specs) for r in pilot]
    elapsed, used = time.monotonic()-start, time.process_time()-cpu
    print(f'{2*len(pilot)} off-schedule full games, exact duplicate traces; {used:.2f}s CPU, {elapsed:.2f}s wall; '
          f'rough projection {N*used/(2*len(pilot)*3600):.2f} CPU h, {N*elapsed/(2*len(pilot)*3600):.2f} wall h', flush=True)
    return checksum(first)


def interval(values):
    # One equally weighted mean per map, all 16 (cell) or 32 (pooled) legs together.
    means = [mean(values[i]) for i in range(124)]
    mu = mean(means)
    half = 1.96 * stdev(means) / math.sqrt(len(means))
    return dict(points=mu, lower95=max(0, mu-half), upper95=min(1, mu+half))


def summarize(rows, games):
    assert len(rows) == len(games) == N
    results = {}
    for cell in ('pooled', *CELLS):
        scores = {k:[[] for _ in range(124)] for k in ('all', 'sd_draw', 'cutoff_draw')}
        kinds, wl, ticks, sd, late = Counter(), Counter(), [], 0, 0
        for r,g in zip(rows, games):
            if cell != 'pooled' and cell != r['cell']:
                continue
            e, death, timeout, won = g['ticks'], g['sd_tick'], g['timeout'], g['won']
            assert set(g) == {'ticks','sd_tick','timeout','won','trace'}
            assert type(e) is int and 0 < e <= f.LIMIT and (not timeout or e == f.LIMIT)
            assert death is None or (type(death) is int and 0 <= death <= e)
            assert len(won) == 2 and all(type(v) is bool for v in [timeout, *won])
            assert len(g['trace']) == 64 and len(bytes.fromhex(g['trace'])) == 32
            score, kind = f.outcome(won, r['seat'], timeout)
            if kind:
                kinds[kind] += 1
            wl[score] += 1
            ticks.append(e)
            sd += death is not None
            late += e >= CUTOFF
            for key, value in [('all',score), ('sd_draw',.5 if death is not None else score),
                               ('cutoff_draw',.5 if e >= CUTOFF else score)]:
                scores[key][r['level']].append(value)
        assert all(len(v) == (32 if cell == 'pooled' else 16) for v in scores['all'])
        results[cell] = dict(games=len(ticks), wins=wl[1], losses=wl[0], draws=wl[.5],
                             draw_kinds=dict(kinds), timeouts=kinds['timeout'], sd_games=sd,
                             cutoff_games=late, mean_ticks=mean(ticks),
                             **{k:interval(v) for k,v in scores.items()})
    pooled = results['pooled']['all']
    primary = '142B' if pooled['lower95'] > .5 else '70B' if pooled['upper95'] < .5 else None
    direction = 1 if primary == '142B' else -1
    robust = primary is not None and all(direction * (cell[key]['points']-.5) > 0
        for cell in results.values() for key in ('all','sd_draw','cutoff_draw'))
    return dict(primary=primary, direction_guard=robust, results=results)


def receipt(spec, rows, games, smoke_hash):
    return dict(spec=spec, pin=checksum(spec), schedule=rows, smoke_trace_sha256=smoke_hash, games=games,
                games_sha256=checksum(games), summary=summarize(rows, games))


def publish(record):
    # Write in the destination directory. Hard link is a no-replace atomic publish.
    with NamedTemporaryFile(dir=OUT) as tmp:
        tmp.write(canonical(record))
        tmp.flush()
        os.fsync(tmp.fileno())
        guard()
        os.link(tmp.name, RECEIPT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument('mode', choices=('check','smoke','run','verify'))
    ap.add_argument('--pin')
    args = ap.parse_args()
    guard()
    rows, pilot = schedule(), schedule(True)
    spec = freeze(rows, pilot)
    pin = checksum(spec)
    if args.mode == 'check':
        assert args.pin is None or args.pin == pin, 'plan drift'
        print(json.dumps(dict(pin=pin, schedule_sha256=spec['schedule_sha256'], games=N)))
        return
    assert args.pin == pin, 'plan drift or missing --pin'
    if args.mode == 'verify':
        data = RECEIPT.read_bytes()
        record = receipt(spec, rows, json.loads(data)['games'], SMOKE_HASH)
        assert canonical(record) == data, 'receipt mismatch'
        print(json.dumps(record['summary'], sort_keys=True, indent=2))
        return
    resource.setrlimit(resource.RLIMIT_CPU, (64800,64800) if args.mode == 'run' else (300,300))
    signal.alarm(129600 if args.mode == 'run' else 600)
    with Path(__file__).open('rb') as lock, TemporaryDirectory(dir=HERE) as folder:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == 'run':
            assert not OUT.exists(), 'existing MD01 output; do not rerun'
        specs = [f.zero(path, Path(folder)) for path in (c.MODEL, RIVAL)]
        pilot_hash = smoke(pilot, specs)
        assert pilot_hash == SMOKE_HASH and freeze(rows, pilot) == spec, 'smoke or input drift'
        if args.mode == 'smoke':
            return
        guard()
        OUT.mkdir()
        games = []
        for i, row in enumerate(rows, 1):
            games.append(play(row, specs))
            if i % 128 == 0:
                print(f'MD01 {i}/{N} CPU {time.process_time():.1f}s', flush=True)
        assert freeze(rows, pilot) == spec, 'input drift'
        publish(receipt(spec, rows, games, pilot_hash))
        print(RECEIPT)


if __name__ == '__main__':
    main()
