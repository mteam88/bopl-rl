from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import run as g


class TestGuard(TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        root = Path(d.name)
        tx = g.tx
        self.out = root/'tx'
        self.gate = root/'d/gate'
        self.horizon = root/'horizon01/panel'
        for path in (self.gate, self.horizon):
            path.mkdir(parents=True)
        for obj,k,value in [(tx,'OUT',self.out),(tx.d,'OUT',self.gate),(tx.p,'A',root)]:
            self.enterContext(patch.object(obj,k,value))
        self.enterContext(patch.object(tx.rsp,'guard'))
        self.device = self.enterContext(patch.object(tx.rsp,'preflight'))
        self.snap = self.enterContext(patch.object(g,'snapshot',return_value={'gate_sha256':'stable'}))
        self.sha = g.digest(g.SCRIPT)

    def test_pin_drift_under_real_lock(self):
        self.snap.side_effect = [{'x':1},{'x':2}]
        with self.assertRaisesRegex(ValueError,'upstream drift'): g.release(self.sha)
        self.assertFalse(self.out.exists())
        self.device.assert_not_called()

    def test_nested_pause(self):
        for folder in (self.gate,self.horizon):
            flag = folder/'PAUSE'
            flag.touch()
            with self.assertRaisesRegex(ValueError,'paused'): g.release(self.sha)
            flag.unlink()
        self.snap.assert_not_called()

    def test_publication_pause(self):
        def synthetic(pin, proof):
            self.assertEqual((pin, proof),(g.PIN,self.snap.return_value))
            g.tx.rsp.preflight()
            self.out.mkdir()
            g.tx.rsp.preflight(allow_self=True)
            (self.horizon/'PAUSE').touch()
            g.tx.d.save(self.out/'summary.json',{})
        with patch.object(g.tx,'run',synthetic), self.assertRaisesRegex(ValueError,'paused'):
            g.release(self.sha)
        self.assertEqual(self.device.call_count,2)
        self.assertFalse((self.out/'summary.json').exists())

    def test_changed_wrapper(self):
        with self.assertRaisesRegex(ValueError,'launcher drift'): g.release('wrong')
        self.snap.assert_not_called()
