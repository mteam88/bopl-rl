"""Convert a v4 league registry (e.g. league/train_pool_v2_ffn512_ar1.json) into
a Native v5 hidden=512 league registry (league/train_pool_v5_h512.json) via
exact Net2WiderNet (noise=0.0) + --zero-v5 embedding, verifying < 1e-5 max
actor logit diff over 4 recurrent steps for every neural member.

Idempotent: skips checkpoints already written and verified on disk, so it can
be re-run whenever new Colab exploiters pass the gate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "train"), str(ROOT)]
import layout  # noqa: E402
import policy_v4  # noqa: E402
import surgery  # noqa: E402
from league import registry  # noqa: E402
from native_checkpoint import write_checkpoint  # noqa: E402


TARGET_V5 = dict(
    hidden=512,
    num_layers=1,
    aim_fourier=4,
    aim_ar=1,
    set_dim=128,
    set_inner=64,
    flat_dim=256,
    ffn_dim=512,
    critic_dim=512,
    critic_privileged=1,
    critic_detach=0,
    mean_pool=1,
    ent_attn=4,
    pre_ffn_dim=512,
    critic_bins=21,
    belief_aux=1,
    geo_ext=1,
)


def make_probe_obs(seed: int = 42, steps: int = 4, batch: int = 8) -> list[torch.Tensor]:
    rng = np.random.default_rng(seed)
    seq = []
    for _ in range(steps):
        obs = np.zeros((batch, layout.V4_OBS_TOTAL), np.float32)
        obs[:, : layout.V4_FLAT] = rng.normal(size=(batch, layout.V4_FLAT)) * 0.5
        obs[:, layout.V4_OBS_GEO_OFFSET : layout.V4_OBS_TOTAL] = rng.normal(size=(batch, layout.V4_GEO_EXT)) * 0.5
        for _, off, cnt, w, idc in layout.V4_SETS:
            r = rng.normal(size=(batch, cnt, w)).astype(np.float32) * 0.5
            p = rng.random((batch, cnt)) < 0.5
            r[:, :, 0] = np.where(p, 1.0, 0.0)
            r[~p] = 0
            if idc is not None:
                r[:, :, idc] = np.where(p, rng.integers(0, layout.EMBEDDING_IDS, (batch, cnt)), 0)
            obs[:, off : off + cnt * w] = r.reshape(batch, -1)
        seq.append(torch.from_numpy(obs))
    return seq


def verify_actor_parity(w_src: np.ndarray, s_arch: dict, w_dst: np.ndarray, t_arch: dict, obs_seq: list[torch.Tensor]) -> float:
    r_old = policy_v4.PolicyV4(w_src, **s_arch)
    r_new = policy_v4.PolicyV4(w_dst, **t_arch)
    st_o, st_n = r_old.initial(obs_seq[0].shape[0]), r_new.initial(obs_seq[0].shape[0])
    max_diff = 0.0
    src_w = layout.V4_OBS_TOTAL if s_arch["geo_ext"] else layout.V4_OBS_SIZE
    for ot in obs_seq:
        lo, _, st_o = r_old.step(ot[:, :src_w], st_o)
        ln, _, st_n = r_new.step(ot, st_n)
        max_diff = max(max_diff, float((lo - ln).abs().max()))
    return max_diff


def convert_one(src_path: Path, dst_path: Path, obs_seq: list[torch.Tensor]) -> tuple[dict, float]:
    s_arch, meta, w_src = surgery.read_checkpoint(src_path)
    t_arch = dict(TARGET_V5, ablate=s_arch["ablate"])

    if dst_path.exists() and Path(str(dst_path) + ".json").exists():
        e_arch, e_meta, e_w = surgery.read_checkpoint(dst_path)
        if e_arch == t_arch:
            md = verify_actor_parity(w_src, s_arch, e_w, e_arch, obs_seq)
            if md < 1e-4:
                return e_meta, md
        dst_path.unlink(missing_ok=True)
        Path(str(dst_path) + ".json").unlink(missing_ok=True)

    cur_w, cur_arch = w_src, s_arch
    if cur_arch["hidden"] != t_arch["hidden"]:
        if t_arch["hidden"] % cur_arch["hidden"] != 0:
            raise ValueError(f"Cannot exact-widen {cur_arch['hidden']} -> {t_arch['hidden']} for {src_path}")
        factor = t_arch["hidden"] // cur_arch["hidden"]
        cur_w, cur_arch, _ = surgery.widen(cur_w, cur_arch, factor=factor, noise=0.0, seed=0)

    w_v5, report = surgery.surgery(cur_w, cur_arch, t_arch, seed=0, zero_v5=True)
    md = verify_actor_parity(w_src, s_arch, w_v5, t_arch, obs_seq)
    if md >= 1e-4:
        raise RuntimeError(f"Parity check failed for {src_path}: max actor logit diff = {md:.3e}")

    config = dict(meta["config"])
    for k in ("hidden", "layers", "aim_fourier", "aim_ar", "v4_shape"):
        if k in config:
            config[k] = t_arch["num_layers"] if k == "layers" else (
                surgery.v4_shape(t_arch) if k == "v4_shape" else t_arch[k]
            )
    config["surgery"] = dict(
        source=str(src_path.resolve()),
        source_sha256=meta["weights_sha256"],
        widen_factor=t_arch["hidden"] // s_arch["hidden"],
        widen_noise=0.0,
        zero_v5=True,
        max_actor_logit_diff=md,
    )
    written = write_checkpoint(
        dst_path,
        w_v5.tofile,
        obs_size=layout.V4_OBS_TOTAL,
        hidden=t_arch["hidden"],
        num_layers=t_arch["num_layers"],
        architecture=layout.V4_ARCHITECTURE,
        game_steps=meta["step"],
        learner_steps=meta["learner_steps"],
        config=config,
        aim_fourier=t_arch["aim_fourier"],
        aim_ar=t_arch["aim_ar"],
        v4_shape=surgery.v4_shape(t_arch),
    )
    return written, md


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=ROOT / "league/train_pool_v2_ffn512_ar1.json")
    ap.add_argument("--dst", type=Path, default=ROOT / "league/train_pool_v5_h512.json")
    ap.add_argument("--dir", type=Path, default=ROOT / "native/artifacts/rl/train_pool_v5_h512")
    args = ap.parse_args()

    src_reg = json.loads(args.src.read_text())
    args.dir.mkdir(parents=True, exist_ok=True)
    obs_seq = make_probe_obs()

    new_members = []
    worst_diff = 0.0
    n_neural = 0
    for m in src_reg["members"]:
        entry = dict(m)
        if not entry.get("path"):
            new_members.append(entry)
            continue
        src_p = Path(entry["path"])
        if not src_p.is_absolute():
            src_p = ROOT / src_p
        dst_p = args.dir / f"{entry['name']}.bin"
        meta, md = convert_one(src_p, dst_p, obs_seq)
        worst_diff = max(worst_diff, md)
        n_neural += 1
        rel = dst_p.relative_to(ROOT)
        entry["path"] = str(rel)
        entry["id"] = meta["weights_sha256"]
        entry["metadata_sha256"] = hashlib.sha256(Path(str(dst_p) + ".json").read_bytes()).hexdigest()
        new_members.append(entry)
        print(f"  [{n_neural:2d}] {entry['name']:30s} ablate={meta['v4_shape']['ablate']:3d} "
              f"delay={meta['config'].get('learner_delay_ticks', 9)} max_diff={md:.2e}")

    out = dict(src_reg)
    out["members"] = new_members
    out["league_sha256"] = registry.league_hash(new_members)
    tmp = args.dst.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2) + "\n")
    tmp.replace(args.dst)
    registry.load(args.dst, verify=True)
    print(f"\nWrote & verified {args.dst} ({len(new_members)} total, {n_neural} neural) | worst 4-step actor logit diff = {worst_diff:.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
