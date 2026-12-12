"""Fail-closed mechanical frame checks for the private synthetic seat probe."""
import json


def verify_probe(d, abort=False):
    start, end = map(json.loads, (d / 'results.jsonl.frames.jsonl').read_text().splitlines())
    assert start['kind'] == 'start' and end['kind'] == ('abort' if abort else 'frames'), (d, end.get('reason'))
    assert start['session'] == 'results' and start['round'] == 0
    assert start['capture'] and start['batch'] and end['capture'] and end['batch']
    keys = ('round', 'seed', 'level', 'agent_index')
    assert start['session'] == end['session'] and all(start[k] == end[k] for k in keys)
    if abort:
        assert not (d / 'results.jsonl').exists() and 'ledger' not in end and end['reason'] == 'quit'
        return
    result = json.loads((d / 'results.jsonl').read_text())
    assert all(result[k] == end[k] for k in keys)
    summary = end['ledger']
    assert summary['Valid'] and summary['Errors'] == 0 and end['errors'] == 'None', (d, summary, end['errors'])
    assert summary['Round'] == end['round'] and summary['Ticks'] == result['episode_ticks']
    assert summary['Decisions'] == result['decisions']
    trace = end['trace']
    assert len(trace) == summary['Frames'] == summary['ClosingFrame'] - summary['FirstFrame'] > 0
    assert trace[-1][0] == summary['TerminalFrame'] == summary['ClosingFrame'] - 1
    assert trace[0][2] > 0 and trace[-1][2] > 0
    ticks = decisions = 0
    for i, (frame, duration, n, count) in enumerate(trace):
        assert frame == summary['FirstFrame'] + i and duration > 0 and n >= 0
        ticks += n
        decisions += count
        assert decisions == (ticks + 3) // 4
    assert ticks == summary['Ticks'] and decisions == summary['Decisions']
    freq = summary['Frequency']
    assert freq > 0 and abs(summary['TerminalMs'] - 1000 * trace[-1][1] / freq) < 1e-8
    for hz in (30, 60):
        assert summary[f'Over{hz}Hz'] == sum(r[1]*hz > freq for r in trace)
    assert summary['ZeroTickFrames'] == sum(r[2] == 0 for r in trace)
    assert summary['MultiTickFrames'] == sum(r[2] > 1 for r in trace)
    assert summary['MultiDecisionFrames'] == sum(r[3] > 1 for r in trace)
    return {k: summary[k] for k in ('Frames', 'ZeroTickFrames', 'MultiTickFrames', 'MultiDecisionFrames')}
