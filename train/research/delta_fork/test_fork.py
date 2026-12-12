"""Synthetic tests only. Invoke as a script in a fresh Python process."""
import ctypes as C
import os
from pathlib import Path
import sys
import tempfile
import unittest


def setup(libpath):
    global e, lib, np, fork_step, compile_files
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parents[2]))
    os.environ['BOPL_RESEARCH_LIBRARY'] = str(Path(libpath).resolve())
    from train.research.learn_audit import sample  # establishes the same environment imports
    import environment as e
    import numpy as np
    from train.research.delta_fork import fork_step
    from train.style_compile import compile_files
    lib = e.LIB
    assert sample.Environment is e.Environment
    lib.fixture_open.restype = C.c_void_p
    lib.fixture_mode.argtypes = [C.c_void_p, C.c_int]
    lib.fixture_mode.restype = None
    lib.fixture_hash.argtypes = [C.c_void_p]
    lib.fixture_hash.restype = C.c_uint64


@unittest.skipUnless(__name__ == '__main__', 'run directly with --synthetic build')
class ForkTest(unittest.TestCase):
    def setUp(self):
        env = self.env = e.Environment.__new__(e.Environment)
        env.handle = lib.fixture_open()  # no game, no Environment.__init__
        self.addCleanup(self.close)
        self.assertEqual(lib.fixture_allocated(), 1)
        def view(reader, width):
            return np.ctypeslib.as_array(reader(env.handle), shape=(2*width,)).reshape(2, width)
        env._rows = view(lib.research_obs, e.OBS_STRIDE)
        env.mask = view(lib.research_mask, e.layout.LOGITS)
        env.telemetry = view(lib.research_telemetry, len(e.FIELDS))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'synthetic.toml'
            path.write_text('[[term]]\nvalue = "prev(self.x) + dt + count(events)"\n')
            self.assertEqual(env.install_style(compile_files([path]).data), 1)
        self.packet = [[11, 3, 1], [22, 4, 0]]

    def close(self):
        self.env.close()
        self.assertEqual(lib.fixture_allocated(), 0)

    def check_branch(self, packet):
        before = lib.fixture_hash(self.env.handle)
        try:
            return fork_step(self.env, packet)
        finally:
            self.assertEqual(lib.fixture_hash(self.env.handle), before)
            self.assertEqual(lib.fixture_allocated(), 1)

    def compare_and_step(self, packet):
        env = self.env
        def pay():
            return np.array([r['pay'][0] for r in env.style_tallies()])
        prev = pay()
        result = self.check_branch(packet)
        env.step(packet)
        self.assertEqual(result.done, env.ended)
        self.assertEqual(result.overflow, 0)
        cols = [e.FIELDS.index('reward_'+k) for k in ('outcome', 'kills', 'deaths')]
        for a, b in [(result.rows, env.rows), (result.mask, env.mask), (result.telemetry, env.telemetry),
                     (result.bonus, pay()-prev), (result.rewards, env.telemetry[:, cols].sum(1)+(pay()-prev))]:
            self.assertFalse(np.shares_memory(a, b))
            self.assertEqual(a.dtype, b.dtype)
            self.assertEqual(a.shape, b.shape)
            self.assertEqual(a.tobytes(), b.tobytes())
        return result

    def test_latch_history_alternatives_and_partial_terminal(self):
        start = self.compare_and_step(self.packet)
        self.assertFalse(start.done)
        self.assertEqual(start.ticks, 4)
        np.testing.assert_array_equal(start.bonus, [16., 27.])
        self.assertEqual(start.mask[0, 256:272].sum(), 1)
        self.assertEqual(start.mask[0, 272:].sum(), 1)
        for packet in [[[14, 0, 0], [0, 0, 0]], [[14, 3, 1], [0, 0, 0]]]:
            with self.assertRaisesRegex(ValueError, 'mask'):
                self.check_branch(packet)
        alt = self.check_branch([[50, 3, 0], [70, 8, 0]])
        np.testing.assert_array_equal(alt.bonus, [16., 27.])
        np.testing.assert_array_equal(alt.telemetry[:, 0], [3., 8.])
        result = self.compare_and_step([[255, 3, 0], [14, 0, 0]])
        self.assertTrue(result.done)
        self.assertFalse(result.timeout)
        self.assertEqual(result.ticks, 2)
        np.testing.assert_array_equal(result.bonus, [14., 25.])
        np.testing.assert_array_equal(result.telemetry[:, 0], [3., 0.])
        np.testing.assert_array_equal(result.rewards, np.array([1.3, -1.3], np.float32) + result.bonus)
        self.assertFalse(np.array_equal(alt.rows, result.rows))
        with self.assertRaisesRegex(RuntimeError, 'terminal'):
            self.check_branch(self.packet)

    def test_timeout_and_rejections(self):
        for packet in [[[1.5, 0, 0], [0, 0, 0]], [[2**35, 0, 0], [0, 0, 0]],
                       [[0, 0, 0], [np.nan, 0, 0]], [1, 2, 3], [[0, 0, 0], [0, 16, 0]]]:
            with self.assertRaises(ValueError):
                self.check_branch(packet)
        for mode in (1, 2, 3, 4, 5):
            lib.fixture_mode(self.env.handle, mode)
            with self.assertRaises(RuntimeError):
                self.check_branch(self.packet)
        lib.fixture_mode(self.env.handle, 0)
        result = self.compare_and_step(np.array([[254, 2, 1], [0, 0, 1]], np.float32))
        self.assertTrue(result.done and result.timeout)
        np.testing.assert_array_equal(result.rewards, result.bonus - 0.75)


if __name__ == '__main__':
    setup(sys.argv.pop(1))
    unittest.main()
