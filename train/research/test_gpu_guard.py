import os
import unittest
from unittest.mock import patch
import gpu_guard as guard


class Guard(unittest.TestCase):
    def probe(self, rows, *, pid=33, active='active', allow_self=False):
        with patch.object(guard.subprocess, 'check_output', side_effect=[
                '8200', rows, f'MainPID={pid}\nActiveState={active}\n']):
            guard.available(allow_self=allow_self)

    def test_capture(self):
        row = '33, /usr/bin/sunshine, 168'
        self.probe(row)
        self.probe(row + f'\n{os.getpid()}, python, 980', allow_self=True)
        for args in [dict(active='failed'), dict(pid=44)]:
            with self.assertRaises(ValueError):
                self.probe(row, **args)

    def test_occupied(self):
        for row in ('33, /usr/bin/sunshine, 257', '33, /usr/bin/sunshine, N/A',
                    '33, /tmp/sunshine, 12', '33, /usr/bin/sunshine, 12\n4, python, 1000',
                    'unknown', f'{os.getpid()}, python, 980'):
            with self.assertRaises(ValueError):
                self.probe(row)


if __name__ == '__main__':
    unittest.main()
