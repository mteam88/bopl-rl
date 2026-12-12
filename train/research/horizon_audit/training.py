"""H01 retained training evidence. Companion to horizon/reconcile.py, never a resume tool."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[3] / 'native/artifacts/rl/horizon01'
INTERRUPTED = 'legacy_12632'
ARCHIVE = 'b7ac223f7e54e616f41fa497ad7c35732950829c8e80a607f71de7914e63a45e'
PREFIX = 'f422e0e11cd695002c216c59f6262ef285f0cf5c2bc148069f6705b5c22b83c8'
ALERT = re.compile(rb'pufferl_load_frozen_bank:|cuda(?: runtime)? (?:failure|error)|illegal memory access|'
                   rb'CUDA_ERROR_|CUBLAS_STATUS_(?!SUCCESS)|CUDNN_STATUS_(?!SUCCESS)|non[- ]?finite|'
                   rb'\b(?:nan|inf|infinity)\b|Traceback \(most recent call last\)|panic|Bopl RL stopped|'
                   rb'division by zero|fatal|abort', re.I)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def scan_log(blob, prefix=None):
    require(blob, 'empty log')
    if prefix is not None:
        require(sha(prefix) == PREFIX and blob.startswith(prefix) and len(blob) > len(prefix), 'crash prefix')
        # Only the four known lines in the SHA-bound original log are exempt.
        lines = prefix.splitlines(keepends=True)
        require(len(lines) == 350 and b'panicked' in lines[346] and b'Bopl RL stopped' in lines[349], 'panic')
        blob = b''.join(lines[:346]) + blob[len(prefix):]
    require(not ALERT.search(blob), 'training alert')


def finite(x):
    if isinstance(x, dict):
        return all(map(finite, x.values()))
    if isinstance(x, list):
        return all(map(finite, x))
    return not isinstance(x, float) or math.isfinite(x)


def metrics(raw, resumed):
    segments = []
    schedule = {}
    last = 0
    rows = iter(raw.splitlines())
    for offset in ([0, 20000] if resumed else [0]):
        updates, counts = 0, [0]*4
        for local in [1, *range(100, (20000 if resumed else 40000)+1, 100)]:
            row = json.loads(next(rows))
            at = offset + local
            require(finite(row) and row['update'] == local and row['learner_steps'] == at*24576 and
                    row['step'] == at*32768 and row['native_agent_steps'] == at*57344 and
                    row['elapsed'] > last, 'metrics clocks or nonfinite value')
            for k in ('policy_loss','value_loss','kl','entropy','gradient_norm','mean_reward','learning_rate'):
                require(math.isfinite(row[k]), k)
            last = row['elapsed']
            if local != 1 or offset == 0:
                schedule[at] = [row[k] for k in ('learning_rate', 'prio_beta', 'entropy_coefficient')]
            current = row['set_overflow_total']
            n = row['set_overflow_updates']
            require(updates <= n <= local and len(current) == 4 and
                    all(x <= y for x, y in zip(counts, current)) and (current == counts) == (updates == n),
                    'overflow counters')
            updates, counts = n, current
        segments.append(dict(updates=local, overflow_updates=updates, overflow_rows=counts))
    require(next(rows, None) is None, 'unexpected metric rows')
    return dict(segments=segments, elapsed_s=last, matches=row['matches'], metric_rows=len(raw.splitlines()),
                overflow_updates=sum(s['overflow_updates'] for s in segments),
                overflow_rows=list(map(sum, zip(*(s['overflow_rows'] for s in segments))))), schedule


def main():
    require(not (ROOT/'PAUSE').exists(), 'paused')
    archive = ROOT.with_name('horizon01-abort-3814411')
    require(sha((archive/'archive.sha256').read_bytes()) == ARCHIVE, 'archive digest')
    subprocess.run(['sha256sum','--quiet','-c','archive.sha256'], cwd=archive, check=True)
    result, reference = {}, None
    for seed, arm in itertools.product((12631,12632), ('legacy','direct','long','directlong')):
        name = f'{arm}_{seed}'
        run = ROOT/name
        status = json.loads((run/'status.json').read_bytes())
        require(status['status'] == 'complete' and status['learner_steps'] == 983040000, name)
        log = (ROOT/(name+'.log')).read_bytes()
        raw = (run/'metrics.jsonl').read_bytes()
        resumed = name == INTERRUPTED
        scan_log(log, (archive/(name+'.log')).read_bytes() if resumed else None)
        if resumed:
            old = (archive/name/'metrics.jsonl').read_bytes().splitlines(True)
            require(len(old) == 300 and raw.startswith(b''.join(old[:201])), 'rollback boundary')
        record, schedule = metrics(raw, resumed)
        if reference is None:
            reference = schedule
        require(reference == schedule and record['matches'] == status['matches'], name)
        result[name] = dict(record, log_sha256=sha(log), metrics_sha256=sha(raw),
                            ema_sha256=sha((run/'checkpoints/policy-1310720000-ema.bin').read_bytes()))
    print(json.dumps(dict(archive_sha256=ARCHIVE, crash_log_sha256=PREFIX,
                          shared_schedule_sha256=sha(json.dumps(reference).encode()), runs=result), indent=2))


if __name__ == '__main__':
    main()
