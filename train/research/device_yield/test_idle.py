import unittest
from unittest.mock import Mock, patch
from train.research.device_yield import idle


class TestIdle(unittest.TestCase):
    busy = ValueError('other GPU compute job or unknown utilization: 42, /tmp/worker, 1890')

    def test_no_queue(self):
        with self.assertRaises(ValueError): idle.check(Mock(side_effect=self.busy))

    @patch.object(idle.time,'sleep')
    def test_clear(self, wait):
        fn = Mock(side_effect=[self.busy, None])
        idle.check(fn,allow_self=True)
        wait.assert_called_once_with(2)
        self.assertEqual(fn.call_count,2)

    @patch.object(idle.time,'sleep')
    def test_stop(self, wait):
        for why in ('paused', 'low GPU memory', 'other GPU compute job or unknown utilization: unknown'):
            fn = Mock(side_effect=[self.busy,ValueError(why)])
            with self.assertRaisesRegex(ValueError,why): idle.check(fn,allow_self=True)
            self.assertEqual(fn.call_count,2)

    @patch.object(idle.time,'monotonic',side_effect=[5,124])
    def test_wall(self, _):
        with self.assertRaises(TimeoutError): idle.check(Mock(side_effect=self.busy),allow_self=True)
