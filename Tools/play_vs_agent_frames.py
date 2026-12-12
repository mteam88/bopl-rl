"""Check the optional local-duel Update stream. Never gate archiving on speed or validity."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys


def frame_path(results):
    return Path(str(results) + '.frames.jsonl')


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _signed(n):
    return (n + 2**31) % 2**32 - 2**31


def verify_trace(result, events):
    """Reconstruct the cadence summary from raw Stopwatch counts, not rounded times."""
    _check([e['kind'] for e in events] == ['start', 'frames'], 'missing, aborted or repeated stream')
    for e in events:
        for k in ('round', 'seed', 'level', 'agent_index'):
            _check(type(e[k]) is int and type(result[k]) is int and e[k] == result[k], 'mismatched ' + k)
    end = events[-1]
    s, trace = end['ledger'], end['trace']
    _check(s['Valid'] is True and s['Errors'] == 0 and end['errors'] == 'None', 'bridge error')
    freq, first = s['Frequency'], s['FirstFrame']
    _check(type(freq) is int and freq > 0 and type(first) is int, 'clock or frame')
    _check(isinstance(trace, list) and 0 < len(trace) <= 65536, 'trace length')
    ticks = decisions = 0
    for i, (frame, elapsed, n, count) in enumerate(trace):
        _check(all(type(v) is int for v in (frame, elapsed, n, count)) and
               frame == _signed(first+i) and elapsed > 0 and n >= 0, 'bad interval')
        ticks += n
        decisions += count
        _check(decisions == (ticks+3)//4, 'decision phase')
    _check(trace[0][2] > 0 and trace[-1][2] > 0, 'inactive boundary')
    _check(type(result['episode_ticks']) is type(result['decisions']) is int and
           ticks == result['episode_ticks'] and decisions == result['decisions'], 'result totals')
    expected = dict(Round=result['round'], Ticks=ticks, Decisions=decisions, Frames=len(trace),
                    TerminalFrame=trace[-1][0], ClosingFrame=_signed(first+len(trace)),
                    ZeroTickFrames=sum(r[2] == 0 for r in trace), MultiTickFrames=sum(r[2] > 1 for r in trace),
                    MultiDecisionFrames=sum(r[3] > 1 for r in trace), MaxTicksPerFrame=max(r[2] for r in trace),
                    MaxDecisionsPerFrame=max(r[3] for r in trace))
    for hz in (30, 60):
        expected[f'Over{hz}Hz'] = sum(r[1]*hz > freq for r in trace)
    for k, v in expected.items():
        _check(type(s[k]) is int and s[k] == v, 'summary ' + k)
    ms = [1000. * r[1] / freq for r in trace]
    times = dict(TerminalMs=ms[-1], MaxMs=max(ms))
    ms.sort()
    for p in (50, 95, 99):
        times[f'P{p}Ms'] = ms[int((len(ms)-1)*(p/100.)+.5)]
    for k, v in times.items():
        _check(math.isclose(s[k], v, abs_tol=1e-8), 'summary ' + k)
    for e in events:
        _check(e['batch'] is False and e['capture'] is False and e['focused'] is True,
               'batch, capture or focus')
    return s


def archive_frames(results, out, session, rounds):
    """Preserve even an orphaned or corrupt stream. Never certify a partial join."""
    src = frame_path(results)
    dest = out / f'{session}-frames.jsonl'
    digest, error = None, 'missing stream'
    grouped = defaultdict(list)
    if src.is_file():
        data = src.read_bytes()
        digest = sha256(data).hexdigest()
        if dest != src:
            if dest.exists():
                _check(dest.read_bytes() == data, 'different frame archive already exists')
            else:
                with dest.open('xb') as f:
                    f.write(data)
        try:
            _check(data.endswith(b'\n'), 'empty or incomplete frame stream')
            previous = closed = None
            for line in data.splitlines():
                e = json.loads(line)
                _check(e['session'] == session and type(e['round']) is int, 'wrong session or round')
                rid = e['round']
                _check(previous is None or rid >= previous, 'interleaved frame stream')
                if e.get('kind') == 'frames':
                    s = e['ledger']
                    _check(closed is None or _signed(s['FirstFrame']-closed) >= 0, 'overlapping round frames')
                    closed = s['ClosingFrame']
                grouped[rid].append(e)
                previous = rid
            error = None
        except (TypeError, ValueError, KeyError) as exc:
            error = str(exc)
    counts = Counter(r.get('round') for r in rounds)
    if not error and (any(n != 1 for n in counts.values()) or set(counts) - set(grouped)
                      or any(e.get('kind') == 'frames' for rid in set(grouped)-set(counts) for e in grouped[rid])):
        error = 'unmatched or duplicate results'
    if error:
        print(f'{session}: frames unverified: {error}', file=sys.stderr)
    for rid in sorted(set(grouped)-set(counts)):
        print(f'{session}: frame stream round {rid} has no result', file=sys.stderr)
    for result in rounds:
        rid = result.get('round')
        status = dict(path=str(dest) if digest else None, sha256=digest, verified=False, error=error)
        if not error:
            try:
                status['ledger'] = verify_trace(result, grouped[rid])
                status['verified'] = True
            except (TypeError, ValueError, KeyError, OverflowError) as exc:
                status['error'] = str(exc)
                print(f'{session}: round {rid} frames unverified: {exc}', file=sys.stderr)
        result['active_frames'] = status
