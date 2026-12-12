"""CPU CLI dry run, in a fresh interpreter using the private training overlay."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mix_design import design as d
from dc_run import engine
from response.run import canonical, digest, require


def resolve(seed):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('NVIDIA_TF32_OVERRIDE') == '0'
            and not any(k.startswith('BOPL') for k in os.environ), 'clean CPU process required')
    with patch.dict(os.environ, dict(d.r.TRAIN_ENV, CUDA_VISIBLE_DEVICES='')):
        t, native = engine.trainer()
        import torch
        require(not torch.cuda.is_initialized(), 'CUDA initialized')
        for arm in d.ARMS:
            for short in (True, False):
                probe(t, native, torch, arm, seed, short)
        require(not torch.cuda.is_initialized(), 'CUDA initialized')


def probe(t, native, torch, arm, seed, short):
    class Captured(Exception):
        pass

    def capture(path, cfg):
        require(path == dest/'train/config.json', 'unexpected write')
        raise Captured(json.loads(canonical(cfg)))

    with TemporaryDirectory(prefix='mix-config-') as tmp:
        dest = Path(tmp).resolve()
        cmd = d.command(arm, seed, dest, short=short)
        with patch.dict(os.environ), patch.object(sys, 'argv', cmd[3:]), patch.object(t, 'atomic_json', capture), \
                patch.object(torch.cuda, 'init'), patch.object(torch.cuda, 'set_device'), patch.object(torch, 'manual_seed'), \
                patch.object(native, 'create_pufferl', side_effect=AssertionError('CPU only')), redirect_stdout(io.StringIO()):
            a = t.arguments()
            require(a.schedule_steps == d.r.STEPS and a.steps == a.checkpoint_every and a.no_eval and a.no_in_run_rating
                    and a.opponents == 'self' and not (a.bank_kits or a.resume or a.pinned_bank or a.team_every), 'CLI drift')
            with patch.object(t, 'arguments', return_value=a):
                try:
                    t.main()
                except Captured as e:
                    cfg, = e.args
                else:
                    raise RuntimeError('did not capture config')
        expected = d.expected(arm, seed, short=short)
        require(digest(dest/'train/style.bin') == cfg['style']['sha256'], 'style drift')
        require(canonical(cfg) == canonical(expected), 'config drift: '+str([k for k in cfg if cfg[k] != expected.get(k)]))
        print(arm, cfg['learner_steps'], d.dc.design.pin(cfg))


if __name__ == '__main__':
    resolve(73413)  # parser fixture only
