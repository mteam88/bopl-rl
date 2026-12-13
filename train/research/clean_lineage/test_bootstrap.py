"""Synthetic parser tests. No simulator, compiler, strace or real files needed."""
import unittest
from pathlib import Path

import bootstrap as b


class Trace(unittest.TestCase):
    exe, ctrl, boot = map(Path, ('/tmp/test', '/tmp/control', '/tmp/no.rep'))

    @staticmethod
    def opened(path, result='3'):
        return f'42 openat(AT_FDCWD, "{path}", O_RDONLY) = {result}'

    def sample(self, *extra):
        return [f'42 execve("{self.exe}", ["{self.exe}"], 0xABC /* 13 vars */) = 0',
                self.opened(self.ctrl), *extra, self.opened(b.LIB),
                *(f'{tid} +++ exited with 0 +++' for tid in range(166, 41, -1))]

    def parse(self, lines, expected=None):
        return b.inspect('\n'.join(lines), self.exe, self.ctrl, self.boot, expected)

    def test_negative(self):
        self.assertEqual(self.parse(self.sample()), 3)

    def test_even_unsuccessful_bootstrap_access_fails(self):
        for present, result in [(True, '4'), (False, '-1 ENOENT (No such file or directory)')]:
            op = self.opened(self.boot, result)
            self.assertEqual(self.parse(self.sample(op), present), 4)
            with self.assertRaisesRegex(ValueError, 'bootstrap access'):
                self.parse(self.sample(op))
            for lines, expected in [(self.sample(op), not present), (self.sample(), present),
                                    (self.sample(op, op), present)]:
                with self.assertRaisesRegex(ValueError, 'calibration mismatch'):
                    self.parse(lines, expected)

    def test_unexpected_call(self):
        for op in [f'42 access("{self.boot}", R_OK) = 0', self.opened('relative.rep'),
                   self.opened('/tmp/alias.rep'), self.opened('/tmp/control'),
                   self.opened(b.LIB, '-1 ENOENT'), self.opened(b.LIB).replace('42 ', '43 '),
                   '42 openat(AT_FDCWD, "abc"..., O_RDONLY) = 3',
                   '42 openat(AT_FDCWD, "abc", O_RDONLY <unfinished ...>', '42 --- SIGINT ---']:
            with self.subTest(op=op), self.assertRaises(ValueError):
                self.parse(self.sample(op))

    def test_missing_controls_and_incomplete_exits(self):
        lines = self.sample()
        for case in [[], lines[1:], lines[:-1], lines[:1]+lines[2:], lines[:2]+lines[3:],
                     lines[:-2]+lines[-1:], lines+[lines[-1]], lines[:-1]+['42 +++ exited with 1 +++']]:
            with self.assertRaises(ValueError):
                self.parse(case)


if __name__ == '__main__':
    unittest.main()
