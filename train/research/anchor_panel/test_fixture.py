"""CPU only: check the pinned bytes, ABI, schedule and draws. Never play games."""
from collections import Counter
import ctypes
import inspect
import os
import unittest
from unittest.mock import patch

if __package__:
    from . import fixture as f
else:
    import fixture as f


def config_seed(seed):
    # bopl_draw_config calls bopl_random once; the Rust reset clamps zero to 1.
    seed ^= (seed << 13) & 0xffffffff
    seed ^= seed >> 17
    return max(1, seed ^ ((seed << 5) & 0xffffffff))


class TestAnchor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins = f.verify()
        cls.blocks = {(s, k): (p, kw) for s in f.SEEDS for k, p, kw in f.cells(s)}

    def test_identity_and_abi(self):
        gpu = f.gpu
        # This .so links libc/libm. Read size constants only; do not open a runtime.
        lib = ctypes.CDLL(str(f.A/'libbopl_gpu_eval.so'))
        self.assertEqual(lib.gpu_eval_task_sizeof(), ctypes.sizeof(gpu.GpuEvalTask))
        self.assertEqual(lib.gpu_eval_done_sizeof(), ctypes.sizeof(gpu.GpuEvalDone))
        self.assertEqual((lib.gpu_eval_obs_stride(), lib.gpu_eval_mask_size(), lib.gpu_eval_num_atns()),
                         (gpu.layout.OBS_STRIDE, gpu.layout.LOGITS, gpu.layout.NUM_ATNS))
        self.assertEqual(gpu.layout.OBS_STRIDE, 4836)
        self.assertEqual(self.pins['legs_per_seed'], 2976)
        self.assertEqual(len(self.blocks), 72)
        self.assertEqual(len({p['sha256'] for p in self.pins['opponents'].values()}), 3)
        for key, path in f.OPP.items():
            meta = self.pins['opponents'][key]
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=''):
                b = gpu.parse_participant(str(path), device='cpu', use_bf16=False)
            expected = (0, 0, 0) if key == 'le1' else (48, 1, 512)
            self.assertEqual((b['ablate'], b['actor'].aim_ar, b['actor'].ffn_dim), expected)
            self.assertEqual((b['ablate'], b['actflags']), (meta['writer'], 0))
            self.assertEqual((gpu.resolve_delay(b), gpu.resolve_delay(b, 0)), (9, 0))
        for bad in (0, 16403., '16403', 16404):
            with self.assertRaises(ValueError):
                list(f.cells(bad))

    def test_task_seats_and_tapes(self):
        worlds, configs, samplers = set(), set(), set()
        for (seed, name), (path, kw) in self.blocks.items():
            key, _ = name.split('_', 1)
            self.assertEqual(path, f.OPP[key])
            inspect.signature(f.gpu.evaluate_matchup).bind('candidate', str(path), **kw)
            self.assertEqual((kw['pairs'], kw['n_slots']), (124, 248))
            self.assertFalse(kw['swap_kits'] or kw['use_bf16'])
            self.assertEqual(kw['temp_a']+kw['temp_b'], [1.]*6)
            entry = self.pins['cells'][f'{seed}/{name}']
            samplers.update((entry['sampler_a'], entry['sampler_b']))
            rows = f.schedule(kw)
            self.assertEqual(sorted(r['map'] for r in rows[::2]), list(range(124)))
            worlds.update(r['seed'] for r in rows)
            configs.update(config_seed(r['seed']) for r in rows)
            writer = self.pins['opponents'][key]['writer']
            for flags in (0, 5):
                meta, tasks = f.gpu.build_schedule(
                    pa=dict(kind='model', ablate=112, actflags=flags),
                    pb=dict(kind='model', ablate=writer, actflags=0),
                    **{k: v for k, v in kw.items() if k in inspect.signature(f.gpu.build_schedule).parameters})
                self.assertEqual(meta, rows)
                for i, (m, t) in enumerate(zip(rows, tasks, strict=True)):
                    pair, side = divmod(i, 2)
                    a, b = kw['a_kits'][pair], kw['b_kits'][pair]
                    ordered = b+a if side else a+b
                    self.assertEqual(m, dict(map=rows[2*pair]['map'], side=side, kits=ordered,
                                             seed=kw['seed_base']+pair, pair=pair, a_kit=a))
                    self.assertEqual((t.map, t.seed, t.side_a, list(t.kits), t.max_ticks),
                                     (m['map'], m['seed'], side, ordered, 10800))
                    self.assertEqual((list(t.delay), list(t.bot_kind)), ([0, 0], [0, 0]))
                    self.assertEqual((t.ablate[side], t.ablate[1-side]), (112, writer))
                    self.assertEqual((t.actflags[side], t.actflags[1-side]), (flags, 0))
        self.assertEqual((len(worlds), len(configs), len(samplers)), (8928, 8928, 144))
        self.assertTrue(worlds.isdisjoint(samplers))
        self.assertLess(max(worlds | samplers), 2**32)

    def test_kit_tracks(self):
        self.assertEqual(f.CONCRETE, [i for i in f.gpu.POOL_ANY3 if i != 1])
        authored = {tuple(sorted(k)) for k in f.lineups(f.MIX)}
        external = {tuple(sorted(k)) for k in f.KITS}
        self.assertTrue(authored.isdisjoint(external))
        for seed in f.SEEDS:
            for key in f.OPP:
                tracks = {}
                for track in f.TRACKS:
                    kw = self.blocks[seed, f'{key}_{track}'][1]
                    self.assertEqual((len(kw['a_kits']), len(kw['b_kits'])), (124, 124))
                    rows = f.schedule(kw)[::2]
                    self.assertTrue(all(len(m['kits']) == 6 and set(m['kits']) <= set(f.CONCRETE) for m in rows))
                    tracks[track] = {m['map']: (m['a_kit'], m['kits'][3:]) for m in rows}
                same = list(tracks['same'].values())
                self.assertTrue(all(sorted(a) == sorted(b) for a, b in same))
                self.assertTrue(any(a != b for a, b in same))
                counts = Counter(tuple(sorted(a)) for a, b in same)
                self.assertEqual(set(counts), authored)
                self.assertEqual(sorted(counts.values()), [5]*2+[6]*19)
                asym = tracks['external_a']
                self.assertEqual({m: (b, a) for m, (a, b) in asym.items()}, tracks['external_b'])
                self.assertEqual(Counter(tuple(sorted(a)) for a, b in asym.values()), {k: 31 for k in external})


if __name__ == '__main__':
    unittest.main()
