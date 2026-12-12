"""Local-only fail-stop for the H01 transient service. Never launches training."""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3] / 'native/artifacts/rl/horizon01'
UNIT = 'bopl-horizon01.service'


def current():
    return subprocess.check_output(['systemctl','--user','show',UNIT,'-p','InvocationID','--value'], text=True).strip()


def scan(root, offsets):
    progress = []
    for path in sorted(root.glob('*/metrics.jsonl')):
        with path.open('rb') as stream:
            offset, step = offsets.get(path, (0, None))
            stream.seek(offset)
            while line := stream.readline():
                if not line.endswith(b'\n'):
                    break
                row = json.loads(line)
                for key in ('policy_loss','value_loss','kl','entropy','gradient_norm','mean_reward','learning_rate'):
                    if not math.isfinite(row.get(key, math.nan)):
                        raise ValueError(f'{path.parent.name}: nonfinite {key} at {row.get("learner_steps")}')
                step = row['learner_steps']
                offsets[path] = (stream.tell(), step)
        progress.append((path, step))
    progress += sorted(root.glob('panel/*.json'))
    return progress


def main(invocation):
    offsets, last, since = {}, [], time.monotonic()
    while current() == invocation:
        try:
            if shutil.disk_usage(ROOT).free < 16 * 1024**3:
                raise ValueError('under 16 GiB free')
            progress = scan(ROOT, offsets)
            if progress != last:
                last, since = progress, time.monotonic()
            if time.monotonic() - since > 900:
                raise ValueError('no new training metrics or eval receipt for 15 min')
        except ValueError as exc:
            if current() == invocation:
                print('Stopping', invocation, exc, flush=True)
                (ROOT/'PAUSE').write_text(f'{invocation}: {exc}\n')
                subprocess.run(['systemctl','--user','stop',UNIT],check=True)
            return
        time.sleep(30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('invocation')
    arg = parser.parse_args().invocation
    if not arg or current() != arg:
        parser.error('stale invocation')
    main(arg)
