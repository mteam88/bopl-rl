"""Private single-leg Unity cadence stress. Externally bind to two CPUs at nice 15."""
from collections import Counter
from pathlib import Path
import json
import os
import re
import sys
import tempfile

from verify_frames import verify_probe
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'seat_runtime'))
import probe


def main():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    os.nice(max(0, 15 - os.nice(0)))
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-2:])
    with tempfile.TemporaryDirectory(prefix='frame-cadence-', dir='/tmp') as dirname:
        tmp = Path(dirname)
        probe.build(tmp, frames=True, cadence=True)
        leg = (1, 'pad', False, None)
        probe.run(tmp, probe.MODEL, *leg, frames=True)
        sim = tmp / 'Linux/BoplBattle_Data/Plugins/x86_64/libbopl_sim_q32.so'
        row = probe.verify(tmp, probe.MODEL, sim, *leg)
        d = tmp / '1-pad-0'
        summary = verify_probe(d)
        assert all(v > 0 for v in summary.values())
        # Independent post-simulation frame IDs must match the bridge pre-tick IDs.
        pairs = re.findall(r'^CADENCE tick=(\d+) frame=(\d+)$', (d / 'Player.log').read_text(), re.M)
        start, end = map(json.loads, (d / 'results.jsonl.frames.jsonl').read_text().splitlines())
        expected = [(str(i), str(f)) for i, f in enumerate(
            (frame for frame, _, n, _ in end['trace'] for _ in range(n)), 241)]
        assert pairs[240:240+row['packets']] == expected
        baseline = json.loads((probe.HERE / 'report.json').read_text())
        assert probe.sha256(probe.MODEL) == baseline['weights_sha256']
        control, = (r for r in baseline['legs'] if r['bot_seat'] == 1 and r['synthetic_device'] == 'pad')
        assert row['trace_sha256'] == control['trace_sha256']
        print(json.dumps(dict(**row, frames=summary, ticks_per_frame=Counter(r[2] for r in end['trace'])), indent=2))


if __name__ == '__main__':
    main()
