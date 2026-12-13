"""QM01: fixed CPU q32 D0 exact-ordered-mirror screen. No I/O or actor imports.

Supply mature_duel.play(row, [G_for_seed, B]) results in assignment order,
augmented with per-game first-overflow warning counts. Assignment and actor
provenance must be bound by the runner: play's trace alone cannot attest them.
"""
from hashlib import sha256
import json
import math
import re
from statistics import mean, stdev

# br_design/tables.py order, copied to keep this module stdlib-only.
SEEDS = (27579, 30518, 38969, 30381, 38067, 38683)
IDS = tuple(i for i in range(2, 39) if i not in (12, 15))
DOMAIN = 'QM01-q32-v1'
N = 1488
LIMIT = 10800
CUTOFF = 6960
T975_DF5 = 2.570581835636305
SCHEDULE_SHA256 = 'f65f21f747f54e051bcbdd285128a13392b4743f2f0fd2896f1658f098c723d4'
SMOKE_SHA256 = 'e9aa86ab7a5231e764c0d410cd20dd5186dfdc8fedd6ab7a363e28f76e077001'
GAME_KEYS = frozenset(('ticks', 'sd_tick', 'timeout', 'won', 'trace',
                       'overflow_lines', 'max_first_overflow'))


def canonical(obj):
    return (json.dumps(obj, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()


def checksum(obj):
    return sha256(canonical(obj)).hexdigest()


def _draw(key, n):
    ceiling = 2**256 - 2**256 % n
    for retry in range(100):
        data = f'{DOMAIN}/{key}/{retry}'.encode('ascii')
        value = int.from_bytes(sha256(data).digest(), 'big')
        if value < ceiling:
            return value % n
    raise RuntimeError('SHA rejection limit')


def _build(smoke, used):
    rows = []
    for index, seed in enumerate(SEEDS):
        for level in ([index] if smoke else range(124)):
            key = f'{"smoke" if smoke else "score"}/{seed}/{level}'
            world = _draw(f'{key}/world', 2**32)
            sampler = _draw(f'{key}/sampler', 2**32)
            # Include the shim's two physical sampler starts. Share starts only
            # across the two paired legs, not across deals or with smoke.
            for start in (world, sampler, 7*sampler, 7*sampler + 1):
                reduced = start % 2**31
                if reduced in used:
                    raise RuntimeError('QM01 seed collision')
                used.add(reduced)
            kit = [IDS[_draw(f'{key}/slot/{j}', len(IDS))] for j in range(3)]
            for seat in (0, 1):
                rows.append(dict(seed=seed, level=level, world=world, sampler=sampler,
                                 kits=[kit.copy(), kit.copy()], seat=seat))
    return rows


def schedule(smoke=False):
    """Return fresh mutable play rows; both ordered assignment hashes are enforced."""
    if type(smoke) is not bool:
        raise ValueError('smoke must be bool')
    used = {0, *SEEDS}
    scored, pilots = _build(False, used), _build(True, used)
    if checksum(scored) != SCHEDULE_SHA256 or checksum(pilots) != SMOKE_SHA256:
        raise RuntimeError('QM01 assignment drift')
    scored_kits = {(r['level'], tuple(r['kits'][0])) for r in scored}
    if any((r['level'], tuple(r['kits'][0])) in scored_kits for r in pilots):
        raise RuntimeError('QM01 smoke overlap')
    return pilots if smoke else scored


def _same(actual, expected):
    # Neither Python equality (False == 0) nor JSON encoding (tuple ->
    # array) alone enforces this interface's exact field types.
    if type(actual) is not type(expected):
        return False
    if type(expected) is list:
        return len(actual) == len(expected) and all(_same(x, y) for x, y in zip(actual, expected))
    if type(expected) is dict:
        return (actual.keys() == expected.keys() and all(type(k) is str for k in actual)
                and all(_same(actual[k], v) for k, v in expected.items()))
    return actual == expected


def _validate(game, index):
    def require(ok, field):
        if not ok:
            raise ValueError(f'game {index}: invalid {field}')

    require(type(game) is dict and game.keys() == GAME_KEYS
            and all(type(k) is str for k in game), 'fields')
    ticks, sd, timeout = game['ticks'], game['sd_tick'], game['timeout']
    require(type(ticks) is int and 1 <= ticks <= LIMIT, 'ticks')
    require(sd is None or (type(sd) is int and 0 <= sd <= ticks), 'sd_tick')
    require(type(timeout) is bool and timeout == (ticks == LIMIT), 'timeout')
    won, trace = game['won'], game['trace']
    require(type(won) is list and len(won) == 2 and all(type(v) is bool for v in won), 'won')
    require(type(trace) is str and re.fullmatch('[0-9a-f]{64}', trace), 'trace')
    lines, first = game['overflow_lines'], game['max_first_overflow']
    require(type(lines) is int and lines >= 0, 'overflow_lines')
    # Other observation caps (slimes or slots) can trigger a warning too.
    require((first is None if not lines else type(first) is int and first >= 0), 'max_first_overflow')


def half_points(row, game):
    won = game['won']
    return 1 if game['timeout'] or won[0] == won[1] else 2 * won[row['seat']]


def _tally(pairs):
    wins = losses = sd_games = cutoff_games = timeouts = overflow_games = lines = 0
    points = sd_draw = cutoff_draw = overflow_loss = 0
    first, early = [], [0, 0, 0]
    for row, game in pairs:
        value = half_points(row, game)
        if game['ticks'] <= 600:
            early[value] += 1
        wins += value == 2
        losses += value == 0
        points += value
        sd, late = game['sd_tick'] is not None, game['ticks'] >= CUTOFF
        sd_games += sd
        cutoff_games += late
        timeouts += game['timeout']
        sd_draw += 1 if sd else value
        cutoff_draw += 1 if late else value
        if game['overflow_lines']:
            overflow_games += 1
            lines += game['overflow_lines']
            first.append(game['max_first_overflow'])
        else:
            overflow_loss += value
    n = len(pairs)
    return dict(games=n, wins=wins, losses=losses, draws=n-wins-losses,
                through_600=dict(starts=n, wins=early[2], losses=early[0], draws=early[1]),
                sd_games=sd_games, cutoff_games=cutoff_games, timeouts=timeouts,
                overflow_games=overflow_games, overflow_lines=lines,
                max_first_overflow=max(first, default=None), points=points/(2*n),
                sd_draw=sd_draw/(2*n), cutoff_draw=cutoff_draw/(2*n),
                overflow_loss=overflow_loss/(2*n))


def summarize(rows, games):
    """Require the whole scored schedule. The six training units, not legs, determine SE."""
    if not _same(rows, schedule()):
        raise ValueError('expected complete ordered QM01 scored assignment')
    if type(games) is not list or len(games) != N:
        raise ValueError('expected complete QM01 games list')
    for i, game in enumerate(games):
        _validate(game, i)
    pairs = list(zip(rows, games, strict=True))
    pooled = _tally(pairs)
    histogram = [0]*5  # paired points 0, 1/4, 1/2, 3/4, 1
    for a, b in zip(pairs[::2], pairs[1::2], strict=True):
        histogram[half_points(*a) + half_points(*b)] += 1
    units = [dict(seed=s, **_tally([p for p in pairs if p[0]['seed'] == s])) for s in SEEDS]
    seats = [dict(seat=i, **_tally([p for p in pairs if p[0]['seat'] == i])) for i in (0, 1)]
    scores = [u['points'] for u in units]
    mu, sd = mean(scores), stdev(scores)
    half = T975_DF5 * sd / math.sqrt(len(scores))
    positive = sum(v > .5 for v in scores)
    primary = dict(points=mu, unit_sd=sd, lower95=mu-half, upper95=mu+half,
                   df=5, positive_units=positive)
    checks = dict(lower95_positive=mu-half > .5, five_positive=positive >= 5,
                  sd_draw_positive=pooled['sd_draw'] > .5,
                  cutoff_draw_positive=pooled['cutoff_draw'] > .5)
    return dict(primary=primary, pooled=pooled, pair_counts=histogram, units=units, seats=seats, checks=checks,
                positive_signal=all(checks.values()), promotion=False,
                limit='Simulator-only G vs B exact ordered mirrors; no promotion or human-strength inference.')
