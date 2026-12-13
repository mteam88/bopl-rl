"""Isolated, CPU-only preflight of all FM01 CLI configurations. No trainer allocation."""
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dc_run import engine as dc
from mix_design import units
from mix_run import engine
from response import run as r
from response.run import canonical, digest, require


def probe(t, native, torch, job):
    class Captured(Exception):
        pass

    contract = job.contract()
    views = []
    read = engine.bank_views

    def observe(lib):
        tables = read(lib)
        views.append(tables)
        return tables

    def capture(path, cfg):
        require(path == job.dest/'train/config.json' and canonical(cfg) == canonical(job.config()),
                'unexpected write or config drift')
        require(len(views) == 1 and digest(job.dest/'train/style.bin') == cfg['style']['sha256'],
                'missing host table check or style drift')
        raise Captured

    job.dest.mkdir()
    with patch.dict(os.environ), patch.object(sys, 'argv', contract['argv'][3:]), \
            patch.object(t, 'atomic_json', capture), patch.object(engine, 'bank_views', observe), \
            patch.object(torch.cuda, 'init'), patch.object(torch.cuda, 'set_device'), patch.object(torch, 'manual_seed'), \
            patch.object(native, 'create_pufferl', side_effect=AssertionError('CPU only')), redirect_stdout(StringIO()):
        try:
            engine.train(t, job, contract)
        except Captured:
            return contract['config_sha256']
        raise RuntimeError('did not capture config')


def resolve():
    require(__debug__ and sys.dont_write_bytecode and Path.cwd() == r.ROOT and Path(sys.prefix) == r.A/'venv'
            and os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('NVIDIA_TF32_OVERRIDE') == '0'
            and not any(k.startswith('BOPL') for k in os.environ), 'clean CPU process required')
    with TemporaryDirectory(prefix='fm-resolve-') as tmp, \
            patch.dict(os.environ, dict(r.TRAIN_ENV, CUDA_VISIBLE_DEVICES='')):
        t, native = dc.trainer()
        import torch
        require(not torch.cuda.is_initialized(), 'CUDA initialized')
        results = {}
        for short in (True, False):
            for arm, seed in units.jobs(short):
                job = engine.Job(arm, seed, short, Path(tmp).resolve()/f'{arm.lower()}_{seed}')
                results[job.key] = probe(t, native, torch, job)
        require(not torch.cuda.is_initialized() and len(results) == 14, 'device initialization or missing config')
        return results


if __name__ == '__main__':
    print(canonical(resolve()).decode(), end='')
