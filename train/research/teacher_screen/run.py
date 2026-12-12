"""Local, explicitly invoked W4 development evaluation. Never overwrite or resume a partial trial."""
import fcntl
import os
import shutil
import signal
import subprocess
import sys

from screen import A, MODELS, ENV, OUT, blocks, canonical, check_pins, gpu, receipt, require, score, validate


def resources():
    require(not (OUT/'PAUSE').exists(), 'paused')
    require(shutil.disk_usage(A).free > 20 * 2**30, 'low disk')

    def smi(query):
        return subprocess.check_output(['nvidia-smi', '-i', '0', '--format=csv,noheader,nounits',
                                        '--query-' + query], text=True, timeout=10).strip()
    require(int(smi('gpu=memory.free')) > 7600, 'low GPU memory')
    require(set(smi('compute-apps=pid').splitlines()) <= {str(os.getpid())}, 'other GPU compute job')


def main():
    require(sys.argv[1:] == ['--run'] and __debug__, 'use python -B run.py --run without optimization')
    require(os.environ.get('CUDA_VISIBLE_DEVICES', '0') == '0', 'expected local GPU 0')
    require(os.environ.get('NVIDIA_TF32_OVERRIDE') == '0', 'set NVIDIA_TF32_OVERRIDE=0 before launch')
    with (A/'research-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.alarm(3600)
        require(not OUT.exists(), 'refusing to overwrite trial')
        pin = check_pins()
        resources()
        for k in list(os.environ):
            if k.startswith('BOPL'):
                del os.environ[k]
        os.environ.update(ENV)
        torch = gpu.torch
        require(torch.cuda.device_count() == 1, 'expected one visible GPU')
        torch.set_float32_matmul_precision('highest')
        require(not torch.backends.cuda.matmul.allow_tf32, 'TF32 enabled')
        actors = {k: gpu.parse_participant(str(p), device='cuda', use_bf16=False) for k,p in MODELS.items()}
        for k, p in actors.items():
            require(p['path'] == str(MODELS[k].resolve()) and p['ablate'] == 112 and p['actflags'] == 0
                    and not p['actor'].use_bf16 and p['actor'].aim_ar == 1, f'wrong actor: {k}')
        OUT.mkdir()
        records = {}
        for name, _, pilot, kw in blocks():
            resources()
            print('Playing', name, flush=True)
            path = OUT / f'{name}.jsonl'
            a, b = actors[pilot], actors['142b']
            result = gpu.evaluate_matchup(a['path'], b['path'], pa_loaded=a, pb_loaded=b, games_out=path, **kw)
            require(all(os.environ[k] == v for k, v in ENV.items()), 'runtime environment drift')
            data = path.read_bytes()
            record = receipt(data, validate(data, pilot, kw))
            for field in ('games', 'pairs', 'delay_a', 'delay_b', 'wins', 'losses', 'draws'):
                require(type(result[field]) is int and record[field] == result[field], f'{name}: {field}')
            records[name] = record
        require(check_pins() == pin, 'input drift')
        tmp = OUT / 'receipt.tmp'
        tmp.write_bytes(canonical(dict(pins=pin, blocks=records)) + b'\n')
        tmp.rename(OUT/'receipt.json')
        report = score(OUT)
        tmp.write_bytes(canonical(report) + b'\n')
        tmp.rename(OUT/'summary.json')
        print(OUT/'summary.json')


if __name__ == '__main__':
    main()
