import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import route as r


def synthetic():
    state = np.zeros((128, 32), dtype=np.int32)
    state[::2, 5] = -1
    state[1::2, 5] = np.arange(64) % 4
    state[1:32:2, 8] = np.arange(2, 48, 3)
    obs = np.zeros((48, r.layout.OBS_STRIDE), dtype=np.float32)
    obs[:, r.PRIV] = 1
    initial = r.compact(obs)
    obs[:, r.PRIV + 41] = 1
    a = r.compact(obs)
    obs[11::12, r.PRIV + 41:r.PRIV + 43] = (0, 1)
    b = r.compact(obs)
    out = {}
    for arm in r.ARMS:
        trace = [initial, a] + [b if arm[-1] == 'B' else a] * (r.HORIZON-2)
        hashes, actions = map(np.stack, zip(*trace))
        out[arm] = dict(start=state.copy(), end=state.copy(), actions=actions, hashes=hashes)
    return out


class RouteTest(unittest.TestCase):
    def test_pinned_canary_only_aim(self):
        import recipe
        model = recipe.rsp.pins()['models']['142b']
        p = r.ROOT/model['path']
        meta = json.loads(Path(str(p)+'.json').read_bytes())
        data = p.read_bytes()
        self.assertEqual(r.sha256(data).hexdigest(), model['sha256'])
        b = r.canary(data, meta)
        self.assertEqual(r.canary(b, meta), data)
        xor = np.frombuffer(data, '<u4') ^ np.frombuffer(b, '<u4')
        idx = np.flatnonzero(xor)
        self.assertEqual(len(idx), 16*9*512)
        self.assertTrue((xor[idx] == 1 << 31).all())
        self.assertTrue((np.diff(idx) == 1).all())

    def test_aim_witness(self):
        result = r.compare(synthetic())
        self.assertEqual(result['control_rows'], 44)
        self.assertEqual([w['row'] for w in result['witnesses']], [11, 23, 35, 47])
        self.assertEqual([w['decision'] for w in result['witnesses']], [1]*4)

    def test_wrong_arms(self):
        for key, index in [('ABA', (2, 11)), ('ABB', (2, 11)), ('AAB', (2, 0)), ('AAB', (0, 11))]:
            with self.subTest(key=key, index=index):
                runs = synthetic()
                runs[key]['hashes'][index] = b'unexpected'
                if key == 'AAB':
                    runs['ABB']['hashes'][index] = b'unexpected'
                with self.assertRaises(RuntimeError):
                    r.compare(runs)

    def test_reject_reset_unrelated_changes_and_noop(self):
        for case in ('reset', 'own', 'foe buttons', 'insufficient', 'no change', 'routing', 'other buffer'):
            with self.subTest(case=case):
                runs = synthetic()
                for k in ('AAB', 'ABB'):
                    b = runs[k]
                    if case == 'reset':
                        b['actions'][2, 11, 17:20] = 0
                    elif case == 'own':
                        b['actions'][2, 11, 3] = 1
                    elif case == 'foe buttons':
                        b['actions'][2, 11, 12] = 1
                    elif case == 'insufficient':
                        b['hashes'][:, :24] = runs['AAA']['hashes'][:, :24]
                    elif case == 'no change':
                        runs[k] = runs['AAA']
                    elif case == 'routing':
                        b['start'][7, 8] = 10
                    else:
                        b['end'][36, 6] = 1
                with self.assertRaises(RuntimeError):
                    r.compare(runs)

    def test_raw_restoration_order(self):
        backend, v = Mock(), Mock()
        backend.rollout_in_flight.return_value = False
        data = [b'A']*4
        paths = {k:Path(k) for k in ('A', 'B')}
        hashes = {k:r.sha256(k.encode()).hexdigest() for k in paths}
        backend.frozen_bank_bytes.side_effect = lambda _, i: data[i]
        backend.load_frozen_bank.side_effect = lambda _, i, p: data.__setitem__(i, p.encode())
        backend.bopl_policy_rows.return_value = (np.zeros((48, 4836), np.float32), None)
        order = []
        backend.bopl_chain_rows.side_effect = lambda *_: order.append(data[3])
        read = lambda *_: [np.zeros((128, 32), np.int32)]
        with patch.object(r, "HORIZON", 2):
            r.probe(backend, object(), v, read, 'ABA', paths, hashes, lambda _: order.append(data[3]))
            self.assertEqual(order, [b'A', b'B', b'A'])
            data[1] = b'B'
            with self.assertRaisesRegex(RuntimeError, 'readback mismatch'):
                r.probe(backend, object(), v, read, 'ABA', paths, hashes, Mock())


if __name__ == '__main__':
    unittest.main()
