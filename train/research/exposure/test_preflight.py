"""CPU-only failure tests for the parts of the dry run not exercised by test_preload."""
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

import preflight as pf


class PreflightTest(unittest.TestCase):
    def test_both_patches_in_private_receipt(self):
        b = pf.build
        pf.check_build()
        self.assertEqual(pf.ENV['BOPL_GPU_SPLIT'], '0')
        rec = pf.rsp.read(b.BUILD/'receipt.json')
        for patch in (b.WEIGHTS, b.PATCH):
            self.assertEqual(rec['inputs'][str(patch.relative_to(b.ROOT))], b.digest(patch))
        # Independently replay both changes; matching patch hashes alone would
        # not catch a build that copied but never applied one of the patches.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'train').mkdir()
            for name in b.ROLLOUT:
                shutil.copyfile(b.ROOT/'train'/name, root/'train'/name)
            shutil.copytree(b.UPSTREAM/'src', root, dirs_exist_ok=True)
            for patch in (b.WEIGHTS, b.ROOT/'train/pufferlib-close.patch', b.ROOT/'train/pufferlib-bopl.patch', b.PATCH):
                subprocess.run(['patch', '--batch', '--silent', '--fuzz=0', '-p1', '-i', patch], cwd=root, check=True)
            self.assertEqual(rec['patched'], {n: b.digest(root/'train'/n) for n in b.ROLLOUT})
            self.assertEqual(rec['overlay'], {n: b.digest(root/n) for n in ('bindings.cu','pufferlib.cu')})

    def test_check_runtime_and_config_overlay(self):
        with TemporaryDirectory() as tmp:
            private, upstream = (Path(tmp)/k for k in ('private', 'upstream'))
            for folder in (private, upstream):
                (folder/'pufferlib').mkdir(parents=True)
                (folder/'config').mkdir()
                (folder/'pufferlib/selfplay.py').write_text('# test')
                (folder/'config/default.ini').write_text('[train]')
            cfg = private/'config/bopl.ini'
            cfg.write_bytes((pf.ROOT/'train/bopl.ini').read_bytes())
            self.assertEqual(len(pf.runtime_files(private, upstream)), 3)
            for name in ('config/bopl.ini', 'config/default.ini', 'pufferlib/selfplay.py', 'pufferlib/extra.py'):
                path = private/name
                old = path.read_bytes() if path.exists() else None
                path.write_text('drift')
                with self.assertRaisesRegex(RuntimeError, 'drift'):
                    pf.runtime_files(private, upstream)
                path.unlink() if old is None else path.write_bytes(old)
            cfg.unlink()
            with self.assertRaisesRegex(RuntimeError, 'drift'):
                pf.runtime_files(private, upstream)

    def test_only_normalize_expected_path(self):
        reg = Path('/tmp/example')
        cfg = dict(selfplay=dict(opponents_file=str(reg/'w4/registry.json'), bank_groups=['pinned']), seed=1)
        self.assertEqual(pf.normalized(cfg, reg, 'w4'), dict(seed=1, selfplay=dict(bank_groups=['pinned'])))
        self.assertIn('opponents_file', cfg['selfplay'])
        with self.assertRaisesRegex(RuntimeError, 'wrong registry'):
            pf.normalized(cfg, reg, 's3')


if __name__ == '__main__':
    unittest.main()
