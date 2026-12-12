"""CPU-only failure tests for the parts of the dry run not exercised by test_preload."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import preflight as pf


class PreflightTest(unittest.TestCase):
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
