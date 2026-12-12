"""Run using the original two-leg smoke, without changing the raw capture."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import launch


class Integrity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        source = Path(os.environ['RW_SMOKE'])/'bow-0-1'
        for path in source.iterdir():
            if path.is_file():
                shutil.copy(path,self.d/path.name)
        kit,fade,start,stop,_ = launch.SCENES['bow']
        override = patch.dict(launch.SCENES,bow=(kit,fade,start,stop,[24,120,128,192,236]))
        override.start()
        self.addCleanup(override.stop)
        self.verify()

    def verify(self):
        launch.verify(self.d,'bow',0,True)

    def test_damaged_frame(self):
        with next(self.d.glob('*.png')).open('ab') as f:
            f.write(b'changed')
        with self.assertRaises(AssertionError): self.verify()

    def test_delayed(self):
        path = self.d/'trace'
        path.write_text('0 0 1 9 0 0\n' + path.read_text().split('\n',1)[1])
        with self.assertRaises(AssertionError): self.verify()

    def test_shadow(self):
        path = self.d/'Player.log'
        path.write_text(path.read_text().replace('status=1 compared=1','status=0 compared=1',1))
        with self.assertRaises(AssertionError): self.verify()

    def test_metadata(self):
        path = self.d/'witness.jsonl'
        raw = path.read_text()
        for k,v in [('frame',-1),('simTick',-1),('online',True),('mainCamera',0),('caster',1),('phase','tick')]:
            rows = list(map(json.loads,raw.splitlines()))
            rows[1][k] = v
            path.write_text('\n'.join(map(json.dumps,rows)))
            with self.subTest(field=k),self.assertRaises((AssertionError,ValueError)):
                self.verify()


if __name__=='__main__': unittest.main()
