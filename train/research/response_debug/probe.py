"""Bounded disposable trainer diagnostic. No study outputs, scoring or retries."""
import argparse
import fcntl
import json
import numpy as np
import build_private as build
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from response import run as rsp

MODES = {'event': {'BOPL_GPU_FLAG': '0', 'BOPL_GPU_WAIT': 'sync'}, 'original': {}, 'shared': {'BOPL_GPU_SPLIT': '0'},
         'unsplit_event': {'BOPL_GPU_FLAG': '0', 'BOPL_GPU_WAIT': 'sync', 'BOPL_GPU_SPLIT': '0'}}
BUILD_SHA = 'ff69c8f60790ef21eec624a15d362926a42b28076da4250b4804ad9ea6ac7a60'
OUT = rsp.A/'response_debug01'


def guard():
    rsp.guard()
    rsp.require(not (OUT/'PAUSE').exists(), 'debug pause')


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('mode', choices=MODES)
    parser.add_argument('--dump', action='store_true')
    parser.add_argument('--seed', type=int, choices=range(44001, 44010), default=44001)
    parser.add_argument('--memcheck', action='store_true')
    args = parser.parse_args()
    record = build.BUILD/'receipt.json'
    rsp.require(rsp.digest(record) == BUILD_SHA and build.receipt() == rsp.read(record), 'build drift')
    plan = rsp.manifest('close-brawl')
    dest = OUT/f'fp32_{args.mode}_{"dump" if args.dump else "updates"}_{args.seed}'
    if args.memcheck:
        rsp.require(args.dump, 'memcheck only on dumps')
        dest = dest.with_name('memcheck_'+dest.name)
    with (rsp.A/'research-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard()
        rsp.preflight()
        dest.mkdir(parents=True)
        (dest/'lineups.txt').write_bytes(rsp.table(rsp.lineups(plan['family'], rsp.SEEDS[0])))
        cmd = rsp.command(args.seed, dest, rsp.ROOT/rsp.pins()['models']['142b']['path'])
        cmd[cmd.index('--steps')+1] = str(100*rsp.BATCH)
        if args.dump:
            cmd.extend(['--dump-rows', str(dest/'bootstrap.npz')])
        if args.memcheck:
            tool = OUT/'sanitizer/bin/compute-sanitizer'
            rsp.require(rsp.digest(OUT/'sanitizer/cuda.tar.xz') == 'bed47e6b465653a8d4138bce412733131536f1a0e8ab306bb2b0a15f92fc68ff', 'tool archive')
            cmd = [str(tool), '--tool', 'memcheck', '--print-limit', '6', '--error-exitcode', '12', '--kill',
                   '--kernel-name', 'kns=br_transpose', '--padding', '128', *cmd]
        env = dict(HOME=os.environ['HOME'], PATH='/usr/local/bin:/usr/bin:/bin', **plan['environment'])
        env.pop('BOPL_GPU_SPLIT', None)  # original/event probes used the default split
        env.update(MODES[args.mode], PYTHONPATH=str(build.PRIVATE))
        (dest/'probe.json').write_bytes(rsp.canonical(dict(cmd=cmd, overrides=MODES[args.mode],
            script=rsp.digest(Path(__file__)), build=BUILD_SHA, environment=env, source=rsp.sha256(rsp.canonical(plan)).hexdigest())))
        start = time.monotonic()
        with (dest/'train.log').open('xb') as log:
            p = subprocess.Popen(cmd, env=env, pass_fds=(lock.fileno(),), stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT)
            try:
                while p.poll() is None:
                    guard()
                    rsp.require(time.monotonic()-start < (300 if args.memcheck else 90), 'timeout')
                    try:
                        p.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=4)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()
                result = dict(exit=p.returncode, pid=p.pid, seconds=time.monotonic()-start,
                              log=rsp.digest(dest/'train.log'))
                (dest/'exit.json').write_bytes(rsp.canonical(result))
                print(dest.name, result, flush=True)
            rsp.require(not p.returncode, 'diagnostic failed')

    if args.memcheck:
        lines = (dest/'train.log').read_text().splitlines()
        rsp.require([x for x in lines if 'ERROR SUMMARY:' in x] == ['========= ERROR SUMMARY: 0 errors']
                    and not any('CUDA API Error:' in x for x in lines), 'memcheck not clean')
    root = dest/'train'
    cfg = rsp.read(root/'config.json')
    rsp.expect(cfg, native_binding_sha256=rsp.read(record)['binary'], learner_delay_ticks=0,
               observation_delay_ticks=0, seed=args.seed, workers=192, banks=2)
    rsp.require(rsp.digest(root/rsp.INITIAL) == plan['parent']['sha256'], 'bootstrap weights')
    if args.dump:
        sys.path.insert(0, str(rsp.ROOT/'train'))
        import check_dump
        dump = dest/'bootstrap.npz'
        with np.load(dump) as d:
            rsp.require(d['chain_rows_all'].shape == (6144,166) and int(d['transport_mismatches']) == 0
                        and all(np.isfinite(d[k]).all() for k in d if d[k].dtype.kind == 'f'), 'invalid dump')
        report = check_dump.compare(dump)
        print(report, flush=True)
        rsp.require(report['pass_all'], 'reader mismatch')
    else:
        rows = [json.loads(s) for s in (root/'metrics.jsonl').read_bytes().splitlines()]
        rsp.require(len(rows) == 2 and (root/'pool.jsonl').read_bytes() == b'', 'smoke ledger')
        for row, step in zip(rows, (rsp.BATCH,100*rsp.BATCH)):
            rsp.check_row(row,step)
        final = root/'checkpoints/policy-004915200.bin'
        rsp.require(np.isfinite(np.fromfile(final, np.float32)).all() and
                    final.stat().st_size==(root/rsp.INITIAL).stat().st_size and
                    rsp.digest(final)!=plan['parent']['sha256'], 'bad endpoint')
        report = dict(decisions=step, learner_sps=rows[-1]['learner_sps'], endpoint=rsp.digest(final))
        print(report, flush=True)
    (dest/'verified.json').write_bytes(rsp.canonical(report))


if __name__ == '__main__':
    main()
