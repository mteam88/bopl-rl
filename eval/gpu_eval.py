"""Fast continuous-slot GPU-batched evaluator for native Bopl checkpoints (.bin) and C bots.

Uses eval/gpu_eval.c (compiled straight against train/bopl_puffer.h) so observations,
masks, latching, per-seat delay, scripted/search bots, and v4.2 kill credit are 100%
identical to training, with zero batch tail-wait and full compatibility with
eval/failure_atlas.py, eval/kill_rate.py, eval/paired.py, and league/rating.py.

Usage:
    native/artifacts/rl/venv/bin/python eval/gpu_eval.py A.bin B.bin \
        --pairs 1000 --swap-kits --games-out out.games.jsonl
    native/artifacts/rl/venv/bin/python eval/gpu_eval.py A.bin rusher-hard \
        --pairs 500 --games-out out.games.jsonl
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "league"), str(ROOT / "native/tools")]

import layout  # noqa: E402
import map_catalogue  # noqa: E402
import map_set  # noqa: E402
import policy_v4  # noqa: E402
from evaluation_protocol import (  # noqa: E402
    DEFAULT_LOADOUT,
    SCRIPTED_KINDS,
    SCRIPTED_LEVELS,
    ability_names,
    scripted_opponent,
)


def read_checkpoint(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    sidecar = Path(str(path) + ".json")
    meta = json.loads(sidecar.read_text())
    weights = np.fromfile(path, dtype=np.float32)
    return weights, meta

POOL_ANY3 = [a for a in range(1, 39) if a not in (12, 15)]
DRAW_KINDS = {0: None, 1: "timeout", 2: "both-dead", 3: "neither-won"}
OUTCOMES = {0: "b", 1: "a", 2: "draw"}
SUDDEN_TICK = 6960


class GpuEvalTask(C.Structure):
    _fields_ = [
        ("seed", C.c_uint32),
        ("map", C.c_uint32),
        ("max_ticks", C.c_uint32),
        ("side_a", C.c_uint8),
        ("kits", C.c_uint8 * 6),
        ("bot_kind", C.c_uint8 * 2),
        ("bot_level", C.c_uint8 * 2),
        ("delay", C.c_uint8 * 2),
        ("actflags", C.c_uint8 * 2),
        ("pad", C.c_uint8),
        ("ablate", C.c_int32 * 2),
    ]


class GpuEvalDone(C.Structure):
    _fields_ = [
        ("task_idx", C.c_int32),
        ("ticks", C.c_uint32),
        ("outcome", C.c_uint8),
        ("draw_kind", C.c_uint8),
        ("death_code_valid", C.c_uint8 * 2),
        ("death_code", C.c_uint32 * 2),
        ("deaths", (C.c_uint32 * 4) * 2),
        ("credited", C.c_uint32 * 2),
        ("pre_sd_credited", C.c_uint32 * 2),
        ("decisions", C.c_uint32),
        ("free_decisions", C.c_uint32 * 2),
        ("latched_decisions", C.c_uint32 * 2),
        ("hold_gt0", C.c_uint32 * 2),
        ("chords", C.c_uint32 * 2),
        ("starts", C.c_uint32 * 2),
        ("four_plus", C.c_uint32 * 2),
        ("buttons", (C.c_uint32 * 4) * 2),
        ("neutral_aim", C.c_uint32 * 2),
        ("idle_max_dec", C.c_uint32 * 2),
        ("dist_n", C.c_uint32),
        ("close_n", C.c_uint32),
        ("dist_sum", C.c_float),
        ("engage_tick", C.c_uint32),
    ]


_LIB = None


def _load_lib() -> C.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    rust_lib = (ROOT / "native/artifacts/rl/libbopl_sim.so").resolve()
    if "BOPL_RL_GAME" not in os.environ:
        if rust_lib.exists():
            os.environ["BOPL_RL_GAME"] = str(rust_lib)
        else:
            from reference import resolve_game
            os.environ["BOPL_RL_GAME"] = str(resolve_game())
    os.environ.setdefault("BOPL_RL_BACKEND", "rust")
    os.environ.setdefault("BOPL_RL_BOOTSTRAP", str((ROOT / "native/fixtures/movement.rep").resolve()))
    log_dir = Path(os.environ.get("BOPL_RL_LOG_DIR") or "/tmp/bopl_gpu_eval_logs").resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    os.environ["BOPL_RL_LOG_DIR"] = str(log_dir)
    lib_path = Path(os.environ.get("BOPL_GPU_EVAL_LIB") or (ROOT / "native/artifacts/rl/libbopl_gpu_eval.so"))
    if not lib_path.exists():
        raise RuntimeError(f"Missing {lib_path}; compile eval/gpu_eval.c first")
    lib = C.CDLL(str(lib_path))
    lib.gpu_eval_obs_stride.restype = C.c_int
    lib.gpu_eval_mask_size.restype = C.c_int
    lib.gpu_eval_num_atns.restype = C.c_int
    lib.gpu_eval_task_sizeof.restype = C.c_int
    lib.gpu_eval_done_sizeof.restype = C.c_int
    if lib.gpu_eval_task_sizeof() != C.sizeof(GpuEvalTask):
        raise RuntimeError(f"GpuEvalTask size mismatch: C={lib.gpu_eval_task_sizeof()} py={C.sizeof(GpuEvalTask)}")
    if lib.gpu_eval_done_sizeof() != C.sizeof(GpuEvalDone):
        raise RuntimeError(f"GpuEvalDone size mismatch: C={lib.gpu_eval_done_sizeof()} py={C.sizeof(GpuEvalDone)}")
    lib.gpu_eval_open.argtypes = [C.c_int, C.c_int, C.c_int]
    lib.gpu_eval_open.restype = C.c_void_p
    lib.gpu_eval_close.argtypes = [C.c_void_p]
    lib.gpu_eval_obs_a.argtypes = [C.c_void_p]
    lib.gpu_eval_obs_a.restype = C.POINTER(C.c_float)
    lib.gpu_eval_obs_b.argtypes = [C.c_void_p]
    lib.gpu_eval_obs_b.restype = C.POINTER(C.c_float)
    lib.gpu_eval_mask_a.argtypes = [C.c_void_p]
    lib.gpu_eval_mask_a.restype = C.POINTER(C.c_ubyte)
    lib.gpu_eval_mask_b.argtypes = [C.c_void_p]
    lib.gpu_eval_mask_b.restype = C.POINTER(C.c_ubyte)
    lib.gpu_eval_act_a.argtypes = [C.c_void_p]
    lib.gpu_eval_act_a.restype = C.POINTER(C.c_float)
    lib.gpu_eval_act_b.argtypes = [C.c_void_p]
    lib.gpu_eval_act_b.restype = C.POINTER(C.c_float)
    lib.gpu_eval_active.argtypes = [C.c_void_p]
    lib.gpu_eval_active.restype = C.POINTER(C.c_uint8)
    lib.gpu_eval_side_a.argtypes = [C.c_void_p]
    lib.gpu_eval_side_a.restype = C.POINTER(C.c_uint8)
    lib.gpu_eval_resets.argtypes = [C.c_void_p]
    lib.gpu_eval_resets.restype = C.POINTER(C.c_uint8)
    lib.gpu_eval_start.argtypes = [C.c_void_p, C.POINTER(GpuEvalTask), C.c_int]
    lib.gpu_eval_start.restype = C.c_int
    lib.gpu_eval_step.argtypes = [C.c_void_p, C.POINTER(GpuEvalDone), C.POINTER(C.c_int)]
    lib.gpu_eval_step.restype = C.c_int
    _LIB = lib
    return lib


class FastV4Actor:
    """Actor-only GPU wrapper around eval/policy_v4.py (skips critic, matches bopl_v4.cu)."""

    def __init__(self, path: str | Path, device: str = "cuda", use_bf16: bool = True):
        self.path = Path(path).resolve()
        weights, meta = read_checkpoint(self.path)
        self.meta = meta
        self.name = self.path.parent.name if self.path.name.startswith("policy-") else self.path.stem
        v4_shape = dict(meta.get("v4_shape") or {})
        self.ablate = int(v4_shape.get("ablate", 0))
        cfg = dict(meta.get("config") or {})
        self.actflags = layout.action_flags(cfg)
        self.device = torch.device(device)
        self.use_bf16 = bool(use_bf16 and self.device.type == "cuda")

        flat = torch.from_numpy(np.ascontiguousarray(weights, dtype=np.float32)).to(self.device)
        self.policy = policy_v4.PolicyV4(
            flat,
            hidden=int(meta["hidden"]),
            num_layers=int(meta.get("num_layers", 1)),
            aim_fourier=int(meta.get("aim_fourier", 0)),
            aim_ar=int(meta.get("aim_ar", 0)),
            **v4_shape,
        )
        self.hidden = self.policy.hidden
        self.num_layers = self.policy.num_layers
        self.aim_fourier = self.policy.aim_fourier
        self.aim_ar = self.policy.aim_ar
        self.mean_pool = bool(self.policy.shape["mean_pool"])
        self.ffn_dim = int(self.policy.shape["ffn_dim"])
        self.ent_attn = int(self.policy.shape["ent_attn"])
        self.pre_ffn_dim = int(self.policy.shape["pre_ffn_dim"])
        self.geo_ext = bool(self.policy.shape["geo_ext"])
        self.set_dim = int(self.policy.shape["set_dim"])

        # Pre-transpose & cast weights once for max GPU throughput
        w = self.policy.w
        set_dt = torch.bfloat16 if self.use_bf16 else torch.float32
        self.set_dt = set_dt
        self.w_flat_t = w["flat"].to(set_dt).t().contiguous()
        self.sets = []
        for sname, offset, count, width, id_col in layout.V4_SETS:
            w1_t = w[f"{sname}_w1"].to(set_dt).t().contiguous()
            w2_t = w[f"{sname}_w2"].to(set_dt).t().contiguous()
            emb = w["embedding"].to(set_dt).contiguous() if sname in policy_v4.SETS_WITH_EMBEDDING else None
            self.sets.append((sname, offset, count, width, id_col, w1_t, w2_t, emb))
        self.w_ent_kv_t = w["ent_kv"].to(set_dt).t().contiguous() if self.ent_attn else None
        self.w_ent_q_t = w["ent_q"].t().contiguous() if self.ent_attn else None
        self.w_ent_q0 = w["ent_q0"].reshape(1, -1).contiguous() if self.ent_attn else None
        self.w_fusion_t = w["fusion"].to(set_dt).t().contiguous()
        self.pre_ffn_in_t = w["pre_ffn_in"].t().contiguous() if self.pre_ffn_dim else None
        self.pre_ffn_out_t = w["pre_ffn_out"].t().contiguous() if self.pre_ffn_dim else None
        self.mingru_t = [w[f"mingru{i}"].t().contiguous() for i in range(self.num_layers)]
        self.ffn_in_t = w["ffn_in"].t().contiguous() if self.ffn_dim else None
        self.ffn_out_t = w["ffn_out"].t().contiguous() if self.ffn_dim else None
        self.w_actor_t = w["actor"].t().contiguous()
        self.fourier_t = (
            policy_v4.fourier_aim_matrix(self.aim_fourier, dtype=torch.float32).to(self.device).t().contiguous()
            if self.aim_fourier > 0
            else None
        )
        self.aim_block_w = 1 + 2 * self.aim_fourier if self.aim_fourier > 0 else layout.ACT_AIM
        self.aim_blocks = layout.ACT_BUTTONS if self.aim_ar else 1

    def init_state(self, n_slots: int) -> torch.Tensor:
        return torch.zeros(self.num_layers, n_slots, self.hidden, dtype=torch.float32, device=self.device)

    @torch.inference_mode()
    def act(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        state: torch.Tensor,
        temperature: tuple[float, float, float] = (1.0, 1.0, 1.0),
        gen: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = obs.shape[0]
        obs_s = obs.to(self.set_dt)
        if self.geo_ext:
            flat_in = torch.cat([obs_s[:, : layout.V4_FLAT], obs_s[:, layout.V4_OBS_GEO_OFFSET : layout.V4_OBS_TOTAL]], dim=-1)
        else:
            flat_in = obs_s[:, : layout.V4_FLAT]
        flat_act = F.relu(flat_in @ self.w_flat_t)
        parts = [flat_act]
        h_ent = valid_ent = None
        for sname, offset, count, width, id_col, w1_t, w2_t, emb in self.sets:
            rows = obs_s[:, offset : offset + count * width].view(B, count, width)
            valid = rows[:, :, 0] != 0
            if id_col is not None:
                ids = obs[:, offset : offset + count * width].view(B, count, width)[:, :, id_col]
                ids_int = ids.long().clamp(0, layout.EMBEDDING_IDS - 1)
                ids_int = torch.where(ids == ids_int.to(ids.dtype), ids_int, torch.zeros_like(ids_int))
                x = rows[:, :, :id_col]
                h = x @ w1_t + emb[ids_int]
            else:
                h = rows @ w1_t
            h = F.relu(h)
            h = F.relu(h @ w2_t)
            h = h * valid.unsqueeze(-1).to(self.set_dt)
            if sname == "entity" and self.ent_attn:
                h_ent, valid_ent = h, valid
            p_max = h.max(dim=1).values
            if self.mean_pool:
                n = valid.sum(dim=1, keepdim=True).to(self.set_dt).clamp(min=1)
                p_mean = h.sum(dim=1) / n
            else:
                p_mean = torch.zeros_like(p_max)
            parts.append(p_max)
            parts.append(p_mean)

        if self.ent_attn:
            D = self.set_dim
            H_e = self.ent_attn
            dh = D // H_e
            kv = (h_ent @ self.w_ent_kv_t).float()
            K = kv[:, :, :D].view(B, layout.V4_ENTITIES, H_e, dh)
            V = kv[:, :, D:].view(B, layout.V4_ENTITIES, H_e, dh)
            q = (flat_act.float() @ self.w_ent_q_t + self.w_ent_q0).view(B, H_e, dh)
            sc = torch.einsum("bhd,brhd->bhr", q, K) * (dh ** -0.5)
            sc = sc.masked_fill(~valid_ent.unsqueeze(1), -1e30)
            mx = sc.max(dim=-1, keepdim=True).values
            e = torch.exp(sc - mx) * valid_ent.unsqueeze(1).float()
            denom = e.sum(dim=-1, keepdim=True)
            probs = torch.where(denom > 0, e / denom.clamp(min=1e-30), torch.zeros_like(e))
            attn_out = torch.einsum("bhr,brhd->bhd", probs, V).reshape(B, D).to(self.set_dt)
            parts.append(attn_out)

        u = (torch.cat(parts, dim=-1) @ self.w_fusion_t).float()
        u = F.layer_norm(u, (self.hidden,), eps=policy_v4.LN_EPS)
        if self.pre_ffn_dim:
            u = u + F.silu(u @ self.pre_ffn_in_t) @ self.pre_ffn_out_t

        x = u
        new_states = []
        for i in range(self.num_layers):
            comb = x @ self.mingru_t[i]
            hid, gate, hw = comb.chunk(3, dim=-1)
            h_tilde = torch.where(hid >= 0, hid + 0.5, torch.sigmoid(hid))
            s = state[i] + torch.sigmoid(gate) * (h_tilde - state[i])
            g_hw = torch.sigmoid(hw)
            x = g_hw * s + (1.0 - g_hw) * x
            new_states.append(s)
        y = x
        if self.ffn_dim:
            y = y + F.relu(F.layer_norm(y, (self.hidden,), eps=policy_v4.LN_EPS) @ self.ffn_in_t) @ self.ffn_out_t
        raw = y @ self.w_actor_t

        # Decode buttons first (needed if aim_ar), then aim & hold
        btn_off = self.aim_blocks * self.aim_block_w
        btn_logits = raw[:, btn_off : btn_off + layout.ACT_BUTTONS]
        hold_logits = raw[:, btn_off + layout.ACT_BUTTONS : btn_off + layout.ACT_BUTTONS + layout.ACT_HOLD]

        allowed = mask != 0
        btn_mask = allowed[:, layout.ACT_AIM : layout.ACT_AIM + layout.ACT_BUTTONS]
        hold_mask = allowed[:, layout.ACT_AIM + layout.ACT_BUTTONS : layout.LOGITS]
        aim_mask = allowed[:, : layout.ACT_AIM]

        btn = _sample_categorical(btn_logits, btn_mask, temperature[1], gen)
        hold = _sample_categorical(hold_logits, hold_mask, temperature[2], gen)

        if self.aim_ar:
            idx = btn.view(B, 1, 1).expand(B, 1, self.aim_block_w)
            aim_block = raw[:, :btn_off].view(B, self.aim_blocks, self.aim_block_w).gather(1, idx).squeeze(1)
        else:
            aim_block = raw[:, : self.aim_block_w]
        aim_logits = aim_block @ self.fourier_t if self.fourier_t is not None else aim_block
        aim = _sample_categorical(aim_logits, aim_mask, temperature[0], gen)

        act = torch.stack([aim, btn, hold], dim=-1).to(torch.float32)
        return act, torch.stack(new_states, dim=0)


def _sample_categorical(
    logits: torch.Tensor, allowed: torch.Tensor, temp: float, gen: torch.Generator | None
) -> torch.Tensor:
    masked = logits.masked_fill(~allowed, float("-inf"))
    if temp <= 0.0:
        return masked.argmax(dim=-1)
    if temp != 1.0:
        masked = masked / temp
    probs = torch.softmax(masked, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)


def parse_participant(spec: str, device: str = "cuda", use_bf16: bool = True) -> dict[str, Any]:
    """Return {'kind': 'model'|'bot', ...} for a checkpoint path or scripted bot name."""
    if spec == "random":
        spec = "uniform-hard"
    bot = scripted_opponent(spec)
    if bot is not None:
        return {"kind": "bot", "name": spec, "bot_kind": int(bot[0]), "bot_level": int(bot[1]), "ablate": 0, "actflags": 0}
    p = Path(spec)
    if not p.exists():
        # Convenience aliases for local benchmarks
        aliases = {
            "k2": ROOT / "native/artifacts/rl/benchmarks/k2-s912/policy-1333395456.bin",
            "k2-s912": ROOT / "native/artifacts/rl/benchmarks/k2-s912/policy-1333395456.bin",
            "r2": ROOT / "native/artifacts/rl/benchmarks/R2-s7211/policy-666697728.bin",
            "R2-s7211": ROOT / "native/artifacts/rl/benchmarks/R2-s7211/policy-666697728.bin",
        }
        if spec in aliases and aliases[spec].exists():
            p = aliases[spec]
        else:
            raise FileNotFoundError(f"Unknown opponent or checkpoint: {spec}")
    actor = FastV4Actor(p, device=device, use_bf16=use_bf16)
    if actor.ablate & 32:
        os.environ["BOPL_RL_FORM_BODY"] = "1"
    return {"kind": "model", "name": actor.name, "path": str(p.resolve()), "actor": actor, "ablate": actor.ablate, "actflags": actor.actflags}


def build_schedule(
    pairs: int,
    seed_base: int,
    maps: list[int],
    swap_kits: bool = True,
    b_kits: list[list[int]] | None = None,
    a_kits: list[list[int]] | None = None,
    max_ticks: int = 10800,
    pa: dict[str, Any] | None = None,
    pb: dict[str, Any] | None = None,
    delay_a: int = 9,
    delay_b: int = 9,
) -> tuple[list[dict[str, Any]], C.Array]:
    rng = np.random.default_rng(seed_base)
    order = list(maps)
    rng_m = np.random.default_rng(seed_base ^ 0x5A5A5A5A)
    rng_m.shuffle(order)

    meta_rows: list[dict[str, Any]] = []
    c_tasks = (GpuEvalTask * (2 * pairs))()
    idx = 0
    for pair in range(pairs):
        x = [int(v) for v in a_kits[pair % len(a_kits)]] if a_kits else [int(v) for v in rng.choice(POOL_ANY3, 3)]
        y = [int(v) for v in b_kits[pair % len(b_kits)]] if b_kits else [int(v) for v in rng.choice(POOL_ANY3, 3)]
        map_id = int(order[pair % len(order)])
        seed = int(seed_base + pair)
        for side in (0, 1):
            if swap_kits and not a_kits and not b_kits:
                # True kit-swapped + seat-swapped: seat 0 always gets X, seat 1 gets Y,
                # so A plays X on side=0 and Y on side=1 (exact kit-luck cancellation).
                kits = x + y
                a_kit = x if side == 0 else y
            else:
                # Seat-swapped keeping each side's assigned/pinned kit
                kits = (x + y) if side == 0 else (y + x)
                a_kit = x

            meta_rows.append(dict(pair=pair, seed=seed, map=map_id, side=side, kits=kits, a_kit=a_kit))
            t = c_tasks[idx]
            t.seed = seed
            t.map = map_id
            t.max_ticks = max_ticks
            t.side_a = side
            for k in range(6):
                t.kits[k] = kits[k]
            sa, sb = side, 1 - side
            t.ablate[sa] = pa["ablate"] if pa else 0
            t.ablate[sb] = pb["ablate"] if pb else 0
            t.delay[sa] = int(delay_a)
            t.delay[sb] = int(delay_b)
            t.actflags[sa] = int(pa.get("actflags", 0)) if pa else 0
            t.actflags[sb] = int(pb.get("actflags", 0)) if pb else 0
            t.bot_kind[sa] = pa["bot_kind"] if (pa and pa["kind"] == "bot") else 0
            t.bot_level[sa] = pa["bot_level"] if (pa and pa["kind"] == "bot") else 0
            t.bot_kind[sb] = pb["bot_kind"] if (pb and pb["kind"] == "bot") else 0
            t.bot_level[sb] = pb["bot_level"] if (pb and pb["kind"] == "bot") else 0
            idx += 1
    return meta_rows, c_tasks


def resolve_delay(participant, override=None, common=None):
    """Per-seat override > common override > trained delay > legacy default."""
    meta = getattr(participant.get('actor'), 'meta', None) or {}
    cfg = meta.get('config') or {}
    for value in (override, common, cfg.get('learner_delay_ticks'), cfg.get('observation_delay_ticks'), 9):
        if value is not None:
            if value not in (0, 1, 5, 9):
                raise ValueError(f'Unsupported observation delay: {value}')
            return int(value)


def evaluate_matchup(
    spec_a: str,
    spec_b: str,
    pairs: int = 500,
    seed_base: int = 311001,
    maps: list[int] | None = None,
    swap_kits: bool = True,
    a_kits: list[list[int]] | None = None,
    b_kits: list[list[int]] | None = None,
    n_slots: int = 256,
    n_threads: int = 12,
    max_ticks: int = 10800,
    delay_ticks: int | None = None,
    delay_a: int | None = None,
    delay_b: int | None = None,
    device: str = "cuda",
    use_bf16: bool = True,
    temp_a: tuple[float, float, float] = (1.0, 1.0, 1.0),
    temp_b: tuple[float, float, float] = (1.0, 1.0, 1.0),
    pa_loaded: dict[str, Any] | None = None,
    pb_loaded: dict[str, Any] | None = None,
    games_out: Path | None = None,
) -> dict[str, Any]:
    lib = _load_lib()
    pa = pa_loaded if pa_loaded is not None else parse_participant(spec_a, device=device, use_bf16=use_bf16)
    pb = pb_loaded if pb_loaded is not None else parse_participant(spec_b, device=device, use_bf16=use_bf16)

    if maps is None:
        maps = map_catalogue.parse_map_ids("all-124")
    # Scripted bots skip space maps and play their authored 2,4,14 kit unless overridden
    space_set = set(map_set.space_maps())
    if pb["kind"] == "bot":
        if space_set:
            maps = [m for m in maps if m not in space_set]
        if b_kits is None and pb["name"] not in ("uniform-easy", "uniform-medium", "uniform-hard"):
            b_kits = [list(DEFAULT_LOADOUT)]
    if pa["kind"] == "bot":
        if space_set:
            maps = [m for m in maps if m not in space_set]
        if a_kits is None and pa["name"] not in ("uniform-easy", "uniform-medium", "uniform-hard"):
            a_kits = [list(DEFAULT_LOADOUT)]

    eff_delay_a = resolve_delay(pa, delay_a, delay_ticks)
    eff_delay_b = resolve_delay(pb, delay_b, delay_ticks)
    ring_delay = 9 if (eff_delay_a != 0 or eff_delay_b != 0) else 0
    meta_rows, c_tasks = build_schedule(
        pairs=pairs,
        seed_base=seed_base,
        maps=maps,
        swap_kits=swap_kits,
        a_kits=a_kits,
        b_kits=b_kits,
        max_ticks=max_ticks,
        pa=pa,
        pb=pb,
        delay_a=eff_delay_a,
        delay_b=eff_delay_b,
    )
    n_games = len(meta_rows)
    slots = min(n_slots, n_games)

    t0 = time.perf_counter()
    pool = lib.gpu_eval_open(slots, min(n_threads, slots), ring_delay)
    if not pool:
        raise RuntimeError("gpu_eval_open failed")
    try:
        obs_stride = lib.gpu_eval_obs_stride()
        mask_size = lib.gpu_eval_mask_size()
        num_atns = lib.gpu_eval_num_atns()

        obs_a_np = np.ctypeslib.as_array(lib.gpu_eval_obs_a(pool), shape=(slots, obs_stride))
        obs_b_np = np.ctypeslib.as_array(lib.gpu_eval_obs_b(pool), shape=(slots, obs_stride))
        mask_a_np = np.ctypeslib.as_array(lib.gpu_eval_mask_a(pool), shape=(slots, mask_size))
        mask_b_np = np.ctypeslib.as_array(lib.gpu_eval_mask_b(pool), shape=(slots, mask_size))
        act_a_np = np.ctypeslib.as_array(lib.gpu_eval_act_a(pool), shape=(slots, num_atns))
        act_b_np = np.ctypeslib.as_array(lib.gpu_eval_act_b(pool), shape=(slots, num_atns))
        active_np = np.ctypeslib.as_array(lib.gpu_eval_active(pool), shape=(slots,))
        reset_np = np.ctypeslib.as_array(lib.gpu_eval_resets(pool), shape=(slots,))

        done_buf = (GpuEvalDone * slots)()
        done_count = C.c_int(0)

        dev = torch.device(device)
        actor_a = pa["actor"] if pa["kind"] == "model" else None
        actor_b = pb["actor"] if pb["kind"] == "model" else None
        state_a = actor_a.init_state(slots) if actor_a is not None else None
        state_b = actor_b.init_state(slots) if actor_b is not None else None
        gen_a = torch.Generator(device=dev).manual_seed(seed_base * 13 + 1)
        gen_b = torch.Generator(device=dev).manual_seed(seed_base * 17 + 2)

        obs_a_cpu = torch.from_numpy(obs_a_np)
        obs_b_cpu = torch.from_numpy(obs_b_np)
        mask_a_cpu = torch.from_numpy(mask_a_np)
        mask_b_cpu = torch.from_numpy(mask_b_np)
        act_a_cpu = torch.from_numpy(act_a_np)
        act_b_cpu = torch.from_numpy(act_b_np)

        still_active = lib.gpu_eval_start(pool, c_tasks, n_games)
        results: list[dict[str, Any] | None] = [None] * n_games

        with torch.inference_mode():
            while still_active > 0:
                if reset_np.any():
                    rst_t = torch.from_numpy(reset_np.astype(bool)).to(dev, non_blocking=True)
                    if state_a is not None:
                        state_a[:, rst_t, :] = 0.0
                    if state_b is not None:
                        state_b[:, rst_t, :] = 0.0

                # Always run contiguous full-slot forward (zero CPU fancy-index copies;
                # inactive tail slots are tiny and ignored by C)
                if actor_a is not None:
                    obs_a = obs_a_cpu.to(dev, non_blocking=True)
                    msk_a = mask_a_cpu.to(dev, non_blocking=True)
                    out_a, state_a = actor_a.act(obs_a, msk_a, state_a, temperature=temp_a, gen=gen_a)
                    act_a_cpu.copy_(out_a)
                if actor_b is not None:
                    obs_b = obs_b_cpu.to(dev, non_blocking=True)
                    msk_b = mask_b_cpu.to(dev, non_blocking=True)
                    out_b, state_b = actor_b.act(obs_b, msk_b, state_b, temperature=temp_b, gen=gen_b)
                    act_b_cpu.copy_(out_b)

                still_active = lib.gpu_eval_step(pool, done_buf, C.byref(done_count))
                for k in range(done_count.value):
                    d = done_buf[k]
                    tidx = int(d.task_idx)
                    m = meta_rows[tidx]
                    deaths = []
                    for side_k in (0, 1):
                        deaths.append(
                            dict(
                                environment=int(d.deaths[side_k][0]),
                                opponent=int(d.deaths[side_k][1]),
                                self=int(d.deaths[side_k][2]),
                                other=int(d.deaths[side_k][3]),
                                code=int(d.death_code[side_k]) if d.death_code_valid[side_k] else None,
                            )
                        )
                    row = dict(
                        a=str(pa.get("path", pa["name"])),
                        b=str(pb.get("path", pb["name"])),
                        seed_base=seed_base,
                        pair=m["pair"],
                        seed=m["seed"],
                        map=m["map"],
                        side=m["side"],
                        kits=m["kits"],
                        a_kit=m["a_kit"],
                        outcome=OUTCOMES[int(d.outcome)],
                        draw_kind=DRAW_KINDS[int(d.draw_kind)],
                        ticks=int(d.ticks),
                        deaths=deaths,
                        credited=[int(d.credited[0]), int(d.credited[1])],
                        pre_sd_credited=[int(d.pre_sd_credited[0]), int(d.pre_sd_credited[1])],
                        behavior=dict(
                            decisions=int(d.decisions),
                            free_a=int(d.free_decisions[0]),
                            latched_a=int(d.latched_decisions[0]),
                            hold_gt0_a=int(d.hold_gt0[0]),
                            free_b=int(d.free_decisions[1]),
                            latched_b=int(d.latched_decisions[1]),
                            hold_gt0_b=int(d.hold_gt0[1]),
                            chords_a=int(d.chords[0]), chords_b=int(d.chords[1]),
                            starts_a=int(d.starts[0]), starts_b=int(d.starts[1]),
                            four_plus_a=int(d.four_plus[0]), four_plus_b=int(d.four_plus[1]),
                            buttons_a=[int(d.buttons[0][i]) for i in range(4)],
                            buttons_b=[int(d.buttons[1][i]) for i in range(4)],
                            neutral_a=int(d.neutral_aim[0]),
                            neutral_b=int(d.neutral_aim[1]),
                            idle_max_s_a=round(int(d.idle_max_dec[0]) * 4.0 / 60.0, 2),
                            idle_max_s_b=round(int(d.idle_max_dec[1]) * 4.0 / 60.0, 2),
                            mean_dist=round(float(d.dist_sum) / max(1, int(d.dist_n)), 2),
                            close_frac=round(int(d.close_n) / max(1, int(d.dist_n)), 4),
                            engage_s=round(int(d.engage_tick) / 60.0, 2) if int(d.engage_tick) != 0xFFFFFFFF else None,
                        ),
                    )
                    results[tidx] = row
    finally:
        lib.gpu_eval_close(pool)

    elapsed = time.perf_counter() - t0
    rows = [r for r in results if r is not None]
    assert len(rows) == n_games, f"Expected {n_games} completed games, got {len(rows)}"

    if games_out is not None:
        games_out.parent.mkdir(parents=True, exist_ok=True)
        with games_out.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    summary = summarize_rows(rows, label=f"{pa['name']} vs {pb['name']}", elapsed_s=elapsed)
    return dict(summary, delay_a=eff_delay_a, delay_b=eff_delay_b)


def summarize_rows(rows: list[dict[str, Any]], label: str = "", elapsed_s: float = 0.0) -> dict[str, Any]:
    n = len(rows)
    pts = lambda r: 1.0 if r["outcome"] == "a" else 0.5 if r["outcome"] == "draw" else 0.0
    by_seed: dict[int, list[float]] = {}
    for r in rows:
        by_seed.setdefault(r["seed"], []).append(pts(r))
    pair_means = np.array([np.mean(v) for v in by_seed.values()], dtype=np.float64)
    score = float(pair_means.mean())
    se = float(pair_means.std(ddof=1) / math.sqrt(len(pair_means))) if len(pair_means) > 1 else 0.0
    eff_var = (se ** 2) * n

    # Pre-SD / human-regime metrics (eval/kill_rate.py exact definitions)
    pre_scores = [pts(r) for r in rows if r["ticks"] < SUDDEN_TICK]
    score_sd_draw = float(np.mean([pts(r) if r["ticks"] < SUDDEN_TICK else 0.5 for r in rows]))
    sd_rate = float(np.mean([r["ticks"] >= SUDDEN_TICK for r in rows]))
    median_s = float(np.median([r["ticks"] / 60.0 for r in rows]))

    exp_pre = sum(min(r["ticks"], SUDDEN_TICK) / 3600.0 for r in rows)
    exp_all = sum(max(r["ticks"], 1) / 3600.0 for r in rows)
    kh_pre_cast = sum(r["pre_sd_credited"][0] for r in rows) / max(exp_pre, 1e-9)
    kh_pre_b_cast = sum(r["pre_sd_credited"][1] for r in rows) / max(exp_pre, 1e-9)
    kh_pre_game = sum(r["deaths"][1]["opponent"] for r in rows if r["ticks"] < SUDDEN_TICK) / max(exp_pre, 1e-9)
    ckpm_a = sum(r["credited"][0] for r in rows) / max(exp_all, 1e-9)
    ckpm_b = sum(r["credited"][1] for r in rows) / max(exp_all, 1e-9)
    env_loss = float(np.mean([r["outcome"] == "b" and r["deaths"][0]["environment"] > 0 for r in rows]))
    pre_env_loss = float(
        np.mean([r["outcome"] == "b" and r["ticks"] < SUDDEN_TICK and r["deaths"][0]["environment"] > 0 for r in rows])
    )

    # Behavioral aggregates
    dec_tot = sum(r["behavior"]["decisions"] for r in rows)
    free_a = sum(r["behavior"]["free_a"] for r in rows)
    latched_a = sum(r["behavior"]["latched_a"] for r in rows)
    hold_gt0_a = sum(r["behavior"]["hold_gt0_a"] for r in rows)
    btns_a = [sum(r["behavior"]["buttons_a"][i] for r in rows) / max(1, dec_tot) for i in range(4)]
    neu_a = sum(r["behavior"]["neutral_a"] for r in rows) / max(1, dec_tot)
    mean_dist = float(np.mean([r["behavior"]["mean_dist"] for r in rows]))
    close_frac = float(np.mean([r["behavior"]["close_frac"] for r in rows]))
    idle_med_s = float(np.median([r["behavior"]["idle_max_s_a"] for r in rows]))

    return dict(
        label=label,
        games=n,
        pairs=len(pair_means),
        score=round(score, 4),
        se=round(se, 4),
        ci=[round(score - 1.96 * se, 4), round(score + 1.96 * se, 4)],
        eff_var=round(eff_var, 4),
        wins=sum(r["outcome"] == "a" for r in rows),
        losses=sum(r["outcome"] == "b" for r in rows),
        draws=sum(r["outcome"] == "draw" for r in rows),
        pre_sd_score=round(float(np.mean(pre_scores)), 4) if pre_scores else None,
        score_sd_draw=round(score_sd_draw, 4),
        sd_rate=round(sd_rate, 4),
        median_s=round(median_s, 1),
        kh_pre_cast=round(kh_pre_cast, 3),
        kh_pre_b_cast=round(kh_pre_b_cast, 3),
        kh_pre_game=round(kh_pre_game, 3),
        ckpm_a=round(ckpm_a, 3),
        ckpm_b=round(ckpm_b, 3),
        env_loss=round(env_loss, 4),
        pre_env_loss=round(pre_env_loss, 4),
        latched_frac_a=round(latched_a / max(1, free_a + latched_a), 4),
        hold_gt0_of_free_a=round(hold_gt0_a / max(1, free_a), 4),
        jump_rate_a=round(btns_a[0], 4),
        slot_rates_a=[round(x, 4) for x in btns_a[1:]],
        neutral_aim_a=round(neu_a, 4),
        mean_dist=round(mean_dist, 2),
        close_frac=round(close_frac, 4),
        idle_med_s_a=round(idle_med_s, 1),
        elapsed_s=round(elapsed_s, 2),
        games_per_min=round(n / max(elapsed_s, 1e-6) * 60.0, 0) if elapsed_s > 0 else 0,
    )


def _parse_temp(s: str) -> tuple[float, float, float]:
    vals = [float(x) for x in s.split(",")]
    return (vals[0], vals[0], vals[0]) if len(vals) == 1 else (vals[0], vals[1], vals[2])


def _parse_kits(s: str | None) -> list[list[int]] | None:
    if not s:
        return None
    return [[int(x) for x in row.split(",")] for row in s.split(";")]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a", help="Checkpoint path, alias (k2, r2), or scripted bot name")
    p.add_argument("b", help="Checkpoint path, alias (k2, r2), or scripted bot name")
    p.add_argument("--pairs", type=int, default=500)
    p.add_argument("--seed-base", type=int, default=311001)
    p.add_argument("--maps", default="all-124")
    p.add_argument("--no-swap-kits", action="store_true")
    p.add_argument("--a-kits", default=None, help="Optional pinned kits for A, e.g. '26,2,2' or '2,4,14;28,2,14'")
    p.add_argument("--b-kits", default=None, help="Optional pinned kits for B")
    p.add_argument("--slots", type=int, default=512)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--max-ticks", type=int, default=10800)
    p.add_argument("--temp-a", default="1.0")
    p.add_argument("--temp-b", default="1.0")
    p.add_argument("--delay-a", type=int, choices=(0, 1, 5, 9), help="Override A’s trained observation delay in ticks")
    p.add_argument("--delay-b", type=int, choices=(0, 1, 5, 9), help="Override B’s trained observation delay in ticks")
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--games-out", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    maps = map_set.space_maps() if args.maps == "space-22" else map_catalogue.parse_map_ids(args.maps)
    summary = evaluate_matchup(
        args.a,
        args.b,
        pairs=args.pairs,
        seed_base=args.seed_base,
        maps=maps,
        swap_kits=not args.no_swap_kits,
        a_kits=_parse_kits(args.a_kits),
        b_kits=_parse_kits(args.b_kits),
        n_slots=args.slots,
        n_threads=args.threads,
        max_ticks=args.max_ticks,
        delay_a=args.delay_a,
        delay_b=args.delay_b,
        device=args.device,
        use_bf16=not args.fp32,
        temp_a=_parse_temp(args.temp_a),
        temp_b=_parse_temp(args.temp_b),
        games_out=args.games_out,
    )
    print(
        f"{summary['label']} | {summary['games']}g in {summary['elapsed_s']:.1f}s ({summary['games_per_min']:.0f} g/m) | "
        f"score={summary['score']:.3f}±{summary['se']:.3f} [{summary['ci'][0]:.3f},{summary['ci'][1]:.3f}] "
        f"(var={summary['eff_var']:.3f}) | preSD={summary['score_sd_draw']:.3f} SD={summary['sd_rate']*100:.1f}% "
        f"KH={summary['kh_pre_cast']:.2f}/{summary['kh_pre_b_cast']:.2f}/m med={summary['median_s']:.1f}s | "
        f"latch={summary['latched_frac_a']*100:.1f}% hold>0={summary['hold_gt0_of_free_a']*100:.1f}% "
        f"idle={summary['idle_med_s_a']:.1f}s dist={summary['mean_dist']:.1f}u"
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
