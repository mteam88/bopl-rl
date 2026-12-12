"""CPU synthetic inputs only. No checkpoint reads, simulator or scores."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2]/'eval')]
import gpu_eval as gpu
from layout_gate import gate as lg


def participant(critic=32):
    shape = dict(set_dim=32, set_inner=16, flat_dim=32, ffn_dim=32, pre_ffn_dim=32,
                 critic_dim=critic, ent_attn=2, geo_ext=1)
    meta = dict(hidden=32, num_layers=2, aim_ar=1, aim_fourier=4, v4_shape=shape)
    weights = gpu.policy_v4.init_weights(32, num_layers=2, aim_ar=1, **shape)
    with patch.object(gpu, 'read_checkpoint', return_value=(weights, meta)):
        return lg.load(gpu, __file__, device='cpu')


def inputs(actor):
    gen = torch.Generator().manual_seed(107)
    obs = torch.randn(lg.SLOTS, actor.policy.obs_size, generator=gen)
    mask = torch.ones(lg.SLOTS, gpu.layout.LOGITS, dtype=torch.uint8)
    # Force each button combination on different lanes of the same batch.
    mask[:, 256:272] = 0
    mask[torch.arange(lg.SLOTS), 256+torch.arange(lg.SLOTS)%16] = 1
    mask[:, 40:100] = 0
    return obs, mask


class TestGate(unittest.TestCase):
    def setUp(self):
        self.part = participant()
        self.actor = self.part['actor']
        self.obs, self.mask = inputs(self.actor)
        self.kw = dict(temperature=(1.,)*3, gen=torch.Generator().manual_seed(7))

    def test_exact_all_buttons_and_same_rng(self):
        for actor in (self.actor, participant(0)['actor']):
            seat = lg._Seat(gpu, actor)
            state = seat.init_state(lg.SLOTS)
            weights, sampler = actor.w_actor_t, gpu._sample_categorical
            for w in [weights, actor.w_flat_t, actor.fourier_t, *actor.mingru_t, actor.sets[0][5]]:
                self.assertTrue(w.t().is_contiguous() and not w.is_contiguous())
            other = self.kw['gen'].clone_state()
            for _ in range(2):
                got, next_state = seat.act(self.obs, self.mask, state, **self.kw)
                want, hidden = actor.act(self.obs, self.mask, state, gen=other)
                self.assertTrue(torch.equal(got[:, 1], torch.arange(lg.SLOTS)%16))
                self.assertTrue(torch.equal(got, want) and torch.equal(next_state, hidden))
                state = next_state
            self.assertTrue(torch.equal(self.kw['gen'].get_state(), other.get_state()))
            self.assertIs(gpu._sample_categorical, sampler)
            self.assertIs(actor.w_actor_t, weights)

    def test_mismatches_fail_closed(self):
        policy = self.actor.policy
        real = policy.step_raw
        for field in ('raw', 'hidden', 'decoded', 'sampling masks', 'incoming state', 'inputs'):
            with self.subTest(field=field):
                seat = lg._Seat(gpu, self.actor)
                state = seat.init_state(lg.SLOTS)
                obs = self.obs.clone()
                if field == 'incoming state':
                    state[0, 0, 0] = 1.
                if field == 'inputs':
                    obs[0, 0] = float('nan')
                def tamper(*args):
                    raw, hidden = real(*args)
                    if field == 'raw':
                        raw[0, 15*9] += 1e-5  # unsampled aim block, below B01 tolerance
                    if field == 'hidden':
                        hidden[0, 0, 0] += 1e-5
                    return raw, hidden
                act = self.actor.act
                def altered(obs, mask, *args, **kw):
                    if field == 'sampling masks':
                        mask = mask.clone()
                        mask[0, 0] = 0
                    return act(obs, mask, *args, **kw)
                fourier = self.actor.fourier_t.clone()
                if field == 'decoded':
                    fourier[:, 50] += 1.  # masked bin must still match
                with patch.object(policy, 'step_raw', tamper), patch.object(self.actor, 'act', altered), \
                        patch.object(self.actor, 'fourier_t', fourier), self.assertRaisesRegex(ValueError, field):
                    seat.act(obs, self.mask, state, **self.kw)
        x = torch.tensor([torch.inf])
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            lg._exact('nonfinite', x, x)

    def test_self_pair_and_receipts(self):
        ids = ['a'*64, 'b'*64]
        h = SimpleNamespace(gpu=gpu, identify=lambda _: ids,
                            settings=lambda _, base: dict(seed_base=base, delay_a=0, delay_b=0, use_bf16=False))
        def fixture(a, b, *, pa_loaded, pb_loaded, **kw):
            self.assertNotIn('games_out', kw)
            self.assertEqual(kw['device'], 'cpu')
            self.assertEqual(kw['max_ticks'], 256)
            seats = [p['actor'] for p in (pa_loaded, pb_loaded)]
            self.assertIsNot(*seats)
            for i, seat in enumerate(seats):
                state = seat.init_state(kw['n_slots'])
                for _ in range(2):
                    _, state = seat.act(self.obs+i, self.mask, state, **self.kw)
            return dict(delay_a=0, delay_b=0, games=248, pairs=124)
        with patch.object(gpu, 'evaluate_matchup', fixture):
            record = lg.preflight(h, self.part, self.part, 42, device='cpu')
        self.assertEqual(record['rows'], 992)
        lg.validate(record, ids, ids, 42, device='cpu')
        for key, value in [('a', []), ('device', 'cuda'), ('gate', 'legacy'), ('max_abs', 1e-8),
                           ('seed', 43), ('rows', 991), ('steps_per_seat', 0)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                lg.validate(dict(record, **{key:value}), ids, ids, 42, device='cpu')


if __name__ == '__main__':
    unittest.main()
