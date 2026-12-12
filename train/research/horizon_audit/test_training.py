"""Only synthetic run data; no access to H01 artifacts."""
import json
import unittest
from unittest.mock import patch

import training as t


def segment(offset=0):
    for u in [1, *range(100, 20001, 100)]:
        at = offset + u
        yield dict(update=u, learner_steps=at*24576, step=at*32768, native_agent_steps=at*57344,
                   elapsed=at, matches=at, set_overflow_total=[0, 0, u//100*10, 0], set_overflow_updates=u//100,
                   policy_loss=0., value_loss=0., kl=.01, entropy=.1, gradient_norm=1., mean_reward=0.,
                   learning_rate=1e-3, prio_beta=.2, entropy_coefficient=.001)


def evaluate(rows):
    return t.metrics(b'\n'.join(json.dumps(row).encode() for row in rows), True)


class TrainingTests(unittest.TestCase):
    def test_log(self):
        for error in [b'NaN', b'-inf', b'CUDA runtime error', b'pufferl_load_frozen_bank:',
                      b'panicked', b'CUBLAS_STATUS_INVALID_VALUE', b'non-finite', b'Bopl RL stopped']:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, 'alert'):
                t.scan_log(b'normal\n'+error)
        t.scan_log(b'CUBLAS_STATUS_SUCCESS\n')

    def test_one_exact_abort_only(self):
        prefix = b'ok\n'*346 + b'panicked\nreason\nnote\nBopl RL stopped\n'
        with patch.object(t, 'PREFIX', t.sha(prefix)):
            t.scan_log(prefix+b'complete', prefix)
            for bad in (prefix, b'bad'+prefix+b'complete', prefix+b'complete\npanicked'):
                with self.assertRaises(ValueError):
                    t.scan_log(bad, prefix)
            with self.assertRaises(ValueError):
                t.scan_log(prefix+b'complete', prefix[:-1])

    def test_restart(self):
        stats, schedule = evaluate([*segment(), *segment(20000)])
        self.assertEqual(stats['overflow_updates'], 400)
        self.assertEqual(stats['overflow_rows'], [0, 0, 4000, 0])
        self.assertEqual(len(schedule), 401)
        self.assertNotIn(20001, schedule)
        self.assertEqual(stats['metric_rows'], 402)

    def test_faults(self):
        for changes in (dict(kl=float('nan')), dict(nested=[dict(b=float('inf'))]),
                        dict(elapsed=5), dict(update=1), dict(set_overflow_total=[0]*4),
                        dict(set_overflow_updates=1), dict(learner_steps=1)):
            rows = [*segment(), *segment(20000)]
            rows[205].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                evaluate(rows)


if __name__ == '__main__':
    unittest.main()
