#!/usr/bin/env python3
"""Modal cloud runner for Native v5 Bopl RL: GPU benchmark, parallel ablation arms, and Wave-5 exploiter swarm.

Usage (from repo root, using Modal CLI):
    modal run cloud/modal_bopl.py --mode bench
    modal run cloud/modal_bopl.py --mode arms --gpu RTX-PRO-6000 --cpu 16 --workers 256 --body-steps 5000000000 --anneal-steps 2000000000
    modal run cloud/modal_bopl.py --mode swarm --gpu RTX-PRO-6000 --cpu 16 --workers 256 --steps 1500000000
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
PUFFER_REV = "42f70d6932c30ac977736f861006809c50168ba9"
PUFFER_REL = f"native/artifacts/rl/dependencies/PufferLib-{PUFFER_REV}"

# Verified Modal rates (USD/hr, preemptible standard functions, 1 cpu = 1 physical core = 2 vCPUs)
GPU_RATES_HR = {
    "L4": 0.74,
    "L40S": 1.99,
    "RTX-PRO-6000": 3.39,
    "H100": 4.29,
    "H200": 4.99,
    "B200": 7.49,
}
CPU_RATE_HR = 0.0000131 * 3600.0      # $0.04716 / physical core / hr
MEM_RATE_HR = 0.00000222 * 3600.0     # $0.007992 / GiB / hr

app = modal.App("bopl-rl-v5")
vol = modal.Volume.from_name("bopl-rl", create_if_missing=True)

bopl_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.11")
    .apt_install("clang", "g++", "gcc", "patch", "libomp-dev", "git", "rsync")
    .pip_install("torch", extra_index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("numpy", "scipy", "pybind11", "rich", "rich-argparse", "PyYAML", "requests")
    .add_local_dir(str(ROOT / "train"), "/app/train", ignore=["__pycache__", "*.pyc"])
    .add_local_dir(str(ROOT / "eval"), "/app/eval", ignore=["__pycache__", "*.pyc"])
    .add_local_dir(str(ROOT / "league"), "/app/league", ignore=["__pycache__", "*.pyc"])
    .add_local_dir(str(ROOT / "styles"), "/app/styles")
    .add_local_dir(str(ROOT / "sim/abi"), "/app/sim/abi")
    .add_local_dir(str(ROOT / "native/data"), "/app/native/data")
    .add_local_file(str(ROOT / "native/fixtures/movement.rep"), "/app/native/fixtures/movement.rep")
    .add_local_dir(
        str(ROOT / "native/tools"),
        "/app/native/tools",
        ignore=["__pycache__", "*.pyc", "compile", "math-oracle", "random-oracle"],
    )
    .add_local_file(str(ROOT / "native/artifacts/rl/libbopl_sim.so"), "/app/native/artifacts/rl/libbopl_sim.so")
    .add_local_dir(
        str(ROOT / PUFFER_REL),
        f"/app/{PUFFER_REL}",
        ignore=["resources", "__pycache__", "*.pyc", "pufferlib/_C*.so", ".git"],
    )
)


# ---------------------------------------------------------------------------
# In-container environment bootstrap & cached per-SM compilation
# ---------------------------------------------------------------------------

def _source_hash(app_root: Path) -> str:
    h = hashlib.sha256()
    patterns = [
        "train/*.h",
        "train/*.c",
        "train/*.cu",
        "train/pufferlib-*.patch",
        "train/build.py",
        "train/bopl.ini",
        "eval/gpu_eval.c",
        "sim/abi/*.h",
        "sim/abi/*.c",
    ]
    files = sorted({p for pat in patterns for p in app_root.glob(pat) if p.is_file()})
    for p in files:
        h.update(str(p.relative_to(app_root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def _setup_container(cpus: float) -> dict[str, Any]:
    """Mount volume symlinks, compile or restore cached CUDA/C bindings for this GPU SM arch."""
    import sysconfig
    import torch

    vol.reload()
    app_root = Path("/app")
    puffer_dir = app_root / PUFFER_REL
    rl_dir = app_root / "native/artifacts/rl"
    rl_dir.mkdir(parents=True, exist_ok=True)

    # Symlink pool & benchmarks from volume so all repo paths work transparently
    for dst, src in (
        (rl_dir / "train_pool_v5_h512", Path("/vol/pool_bins")),
        (rl_dir / "benchmarks", Path("/vol/benchmarks")),
    ):
        if dst.is_symlink() or dst.exists():
            if dst.is_symlink():
                dst.unlink()
            else:
                shutil.rmtree(dst)
        dst.symlink_to(src)

    vol_pool_json = Path("/vol/league/train_pool_v5_h512.json")
    if vol_pool_json.exists():
        shutil.copy2(vol_pool_json, app_root / "league/train_pool_v5_h512.json")

    gpu_name = torch.cuda.get_device_name(0)
    cc_maj, cc_min = torch.cuda.get_device_capability(0)
    sm_arch = f"sm_{cc_maj}{cc_min}"
    src_hash = _source_hash(app_root)
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX")
    c_so_name = f"_C{ext_suffix}"
    build_key = f"{sm_arch}_{src_hash}"
    cache_dir = Path("/vol/builds") / build_key

    c_so_dst = puffer_dir / "pufferlib" / c_so_name
    gpu_eval_dst = rl_dir / "libbopl_gpu_eval.so"
    research_dst = rl_dir / "libbopl_research.so"
    peval_dst = rl_dir / "libbopl_policy_eval.so"
    ini_dst = puffer_dir / "config/bopl.ini"

    t0 = time.perf_counter()
    needed = [
        (c_so_name, c_so_dst),
        ("libbopl_gpu_eval.so", gpu_eval_dst),
        ("libbopl_research.so", research_dst),
        ("libbopl_policy_eval.so", peval_dst),
        ("bopl.ini", ini_dst),
    ]
    if cache_dir.exists() and all((cache_dir / name).is_file() for name, _ in needed):
        for name, dst in needed:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cache_dir / name, dst)
            os.utime(dst, None)
        build_s = time.perf_counter() - t0
        cached = True
        print(f"[SETUP] Restored cached build {build_key} on {gpu_name} in {build_s:.1f}s", flush=True)
    else:
        print(f"[SETUP] Compiling {build_key} on {gpu_name} ({sm_arch}, cpu={cpus})...", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(app_root / "train/build.py"),
                "--device", "cuda",
                "--cuda-arch", sm_arch,
                "--cpu-arch", "x86-64-v3",
                "--cuda-host-compiler", "g++",
            ],
            cwd=str(app_root),
            check=True,
        )
        subprocess.run(
            [
                "gcc", "-O3", "-march=x86-64-v3", "-shared", "-fPIC",
                "-I" + str(app_root / "train"),
                "-I" + str(app_root / "sim/abi"),
                str(app_root / "eval/gpu_eval.c"),
                str(app_root / "sim/abi/bopl_rl.c"),
                "-lm", "-lpthread", "-ldl",
                "-o", str(gpu_eval_dst),
            ],
            cwd=str(app_root),
            check=True,
        )
        # Save atomically to volume cache
        tmp_cache = Path("/vol/builds") / f"{build_key}.tmp.{os.getpid()}"
        tmp_cache.mkdir(parents=True, exist_ok=True)
        for name, dst in needed:
            shutil.copy2(dst, tmp_cache / name)
        if not cache_dir.exists():
            try:
                tmp_cache.rename(cache_dir)
            except OSError:
                shutil.rmtree(tmp_cache, ignore_errors=True)
        else:
            shutil.rmtree(tmp_cache, ignore_errors=True)
        vol.commit()
        build_s = time.perf_counter() - t0
        cached = False
        print(f"[SETUP] Built & cached {build_key} on {gpu_name} in {build_s:.1f}s", flush=True)

    # Set clean env vars: cap BOPL_ENV_THREADS so cgroup CPU quota is never oversubscribed!
    env_threads = max(4, int(round(cpus * 1.5)))
    env = os.environ.copy()
    env.update(
        {
            "BOPL_RL_BACKEND": "rust",
            "BOPL_RL_FORM_BODY": "1",
            "BOPL_RL_GAME": str(rl_dir / "libbopl_sim.so"),
            "BOPL_RL_BOOTSTRAP": str(app_root / "native/fixtures/movement.rep"),
            "BOPL_GPU_EVAL_LIB": str(gpu_eval_dst),
            "BOPL_ENV_THREADS": str(env_threads),
            "PYTHONPATH": str(puffer_dir),
            "TMPDIR": "/tmp/bopl_tmp",
            "TORCHINDUCTOR_CACHE_DIR": "/tmp/bopl_inductor",
            "TRITON_CACHE_DIR": "/tmp/bopl_triton",
            "PYTHONUNBUFFERED": "1",
        }
    )
    for d in ("/tmp/bopl_tmp", "/tmp/bopl_inductor", "/tmp/bopl_triton"):
        Path(d).mkdir(parents=True, exist_ok=True)

    return {
        "gpu_name": gpu_name,
        "sm_arch": sm_arch,
        "build_key": build_key,
        "cached": cached,
        "build_s": round(build_s, 1),
        "env_threads": env_threads,
        "env": env,
    }


def _common_v5_args(
    *,
    workers: int = 256,
    buffers: int = 4,
    hidden: int = 512,
    pre_ffn_dim: int = 512,
    ffn_dim: int = 512,
    critic_dim: int = 512,
    pool_file: str = "/app/league/train_pool_v5_h512.json",
    minibatch_div: int = 2,
) -> list[str]:
    return [
        "--game", "/app/native/artifacts/rl/libbopl_sim.so",
        "--workers", str(workers), "--buffers", str(buffers), "--banks", "4", "--historical-every", "2",
        "--training-maps", "training-111", "--episode-ticks", "10800",
        "--loadout-pool", "all",
        "--loadout-kits", "/app/native/data/lineups-human-mix.txt", "--loadout-kits-share", "0.30",
        "--opponents", "league", "--opponents-file", pool_file,
        "--bank-groups", "all,all,pinned,forgotten", "--pinned-opponents", "auto", "--pinned-mirror",
        "--pool-size", "24", "--pfsp-f", "curriculum", "--pfsp-p", "2.5", "--pfsp-window", "512", "--pfsp-retire-low", "0.04",
        "--snapshot-interval", "15000000", "--opponent-timeout", "25000000",
        "--scripted-roster", "rusher-hard",
        "--scripted-banks", "1", "--scripted-share-min", "0.15", "--scripted-share-max", "0.20",
        "--scripted-elo", "rusher-hard=0",
        "--encoder", "v4", "--hidden", str(hidden), "--layers", "1", "--aim-fourier", "4", "--aim-ar", "1",
        "--v4-set-dim", "128", "--v4-set-inner", "64", "--v4-flat-dim", "256",
        "--v4-ffn-dim", str(ffn_dim), "--v4-critic-dim", str(critic_dim),
        "--v4-critic-privileged", "1", "--v4-mean-pool", "1", "--v4-ablate", "112",
        "--v4-ent-attn", "4", "--v4-pre-ffn-dim", str(pre_ffn_dim),
        "--v4-critic-bins", "21", "--v4-belief-aux", "1", "--v4-geo-ext", "1",
        "--v4-full-rows", "0", "--v4-row-budget", "6,12,18,8",
        "--optimizer", "muon-adamw", "--learning-rate", "0.00024", "--adam-lr", "0.00012", "--weight-decay", "0.00015",
        "--anneal-lr-fix", "1", "--prio-beta-fix", "1",
        "--vf-coef", "0.5",
        "--horizon", "128", "--learner-passes", "1", "--minibatch-div", str(minibatch_div),
        "--reward-kill", "0.2883693237829292", "--reward-timeout", "-1",
        "--style", "/app/styles/offense_kill_12_fast.toml",
        "--style-fade-steps", "1000000000000000000",
        "--no-eval", "--no-in-run-rating",
    ]


def _ensure_xl_pool(
    *,
    hidden: int,
    pre_ffn_dim: int,
    ffn_dim: int,
    critic_dim: int,
    init_ckpt: str,
    env: dict[str, str],
) -> tuple[str, str]:
    """Convert all 45 h=512 league pool members + init checkpoint to v5-XL via surgery --grow-xl."""
    tag = f"h{hidden}_pf{pre_ffn_dim}_f{ffn_dim}_c{critic_dim}"
    xl_bin_dir = Path(f"/vol/pool_bins_xl_{tag}")
    xl_pool_json = Path(f"/vol/league/train_pool_v5_{tag}.json")
    xl_init = Path(f"/vol/checkpoints/init_{tag}_from_{Path(init_ckpt).stem}.bin")

    # Local symlink under /app so relative paths in league JSON work seamlessly
    local_dir = Path(f"/app/native/artifacts/rl/train_pool_v5_{tag}")
    xl_bin_dir.mkdir(parents=True, exist_ok=True)
    xl_pool_json.parent.mkdir(parents=True, exist_ok=True)
    xl_init.parent.mkdir(parents=True, exist_ok=True)
    if local_dir.is_symlink() or local_dir.exists():
        if local_dir.is_symlink():
            local_dir.unlink()
        else:
            shutil.rmtree(local_dir)
    local_dir.symlink_to(xl_bin_dir)

    sys.path[:0] = ["/app/train", "/app/eval", "/app/league", "/app/native/tools"]
    import registry
    import surgery

    if not xl_init.exists():
        print(f"[XL] Growing init {init_ckpt} -> {xl_init} (noise=0.005)...", flush=True)
        surgery.main([
            init_ckpt, str(xl_init),
            "--hidden", str(hidden),
            "--pre-ffn-dim", str(pre_ffn_dim),
            "--ffn-dim", str(ffn_dim),
            "--critic-dim", str(critic_dim),
            "--grow-xl", "--grow-noise", "0.005", "--seed", "77",
        ])

    if not xl_pool_json.exists():
        print(f"[XL] Converting 45-member h512 pool -> {tag} (noise=0.0)...", flush=True)
        src_league = json.loads(Path("/app/league/train_pool_v5_h512.json").read_text())
        new_members = []
        for row in src_league["members"]:
            if not row.get("path"):
                new_members.append(row)
                continue
            src_bin = Path("/app") / row["path"]
            dst_bin = xl_bin_dir / src_bin.name
            if not dst_bin.exists():
                surgery.main([
                    str(src_bin), str(dst_bin),
                    "--hidden", str(hidden),
                    "--pre-ffn-dim", str(pre_ffn_dim),
                    "--ffn-dim", str(ffn_dim),
                    "--critic-dim", str(critic_dim),
                    "--grow-xl", "--grow-noise", "0.0", "--seed", "0",
                ])
            new_row = dict(row)
            new_row["path"] = f"native/artifacts/rl/train_pool_v5_{tag}/{src_bin.name}"
            new_row["id"] = registry.sha256_file(dst_bin)
            sidecar = Path(str(dst_bin) + ".json")
            if sidecar.exists():
                new_row["metadata_sha256"] = registry.sha256_file(sidecar)
            new_members.append(new_row)
        registry.write(new_members, src_league.get("conditions", {}), path=xl_pool_json)
        vol.commit()
        print(f"[XL] Wrote {xl_pool_json} ({len(new_members)} members)", flush=True)

    return str(xl_init), str(xl_pool_json)


def _hourly_cost(gpu_label: str, cpus: float, mem_gib: float) -> float:
    return GPU_RATES_HR[gpu_label] + cpus * CPU_RATE_HR + mem_gib * MEM_RATE_HR


# ---------------------------------------------------------------------------
# 1. GPU Throughput & Cost Benchmark
# ---------------------------------------------------------------------------

@app.function(image=bopl_image, volumes={"/vol": vol}, timeout=2400, memory=49152)
def bench_gpu(gpu_label: str, cpus: float, mem_gib: float = 48.0) -> dict[str, Any]:
    info = _setup_container(cpus)
    env = info["env"]
    hr_cost = _hourly_cost(gpu_label, cpus, mem_gib)

    # Prepare one tiny XL init + single-opponent bench pool (k2) so XL bench takes 2s prep
    xl_ffn_init = Path("/tmp/bench_xl_ffn.bin")
    xl_h768_init = Path("/tmp/bench_xl_h768.bin")
    base_init = "/vol/checkpoints/v5_41b_s3_ema.bin"
    sys.path[:0] = ["/app/train", "/app/eval", "/app/league", "/app/native/tools"]
    import registry
    import surgery

    def make_bench_pool(tag: str, ckpt: str) -> str:
        p = Path(f"/tmp/bench_pool_{tag}.json")
        # Copy ckpt into /app/native/artifacts/rl/bench_tmp so relative_to(ROOT) works
        d = Path("/app/native/artifacts/rl/bench_tmp")
        d.mkdir(parents=True, exist_ok=True)
        dst = d / f"{tag}.bin"
        shutil.copy2(ckpt, dst)
        shutil.copy2(ckpt + ".json", str(dst) + ".json")
        row = registry.checkpoint_member(f"bench-{tag}", "main", dst, loadouts=None)
        registry.write([row], {}, path=p)
        return str(p)

    surgery.main([base_init, str(xl_ffn_init), "--pre-ffn-dim", "1024", "--ffn-dim", "1024", "--critic-dim", "1024", "--grow-xl", "--grow-noise", "0.0"])
    surgery.main([base_init, str(xl_h768_init), "--hidden", "768", "--pre-ffn-dim", "1024", "--ffn-dim", "1024", "--critic-dim", "1024", "--grow-xl", "--grow-noise", "0.0"])

    pool_h512 = "/app/league/train_pool_v5_h512.json"
    pool_xl_ffn = make_bench_pool("xl_ffn", str(xl_ffn_init))
    pool_xl_h768 = make_bench_pool("xl_h768", str(xl_h768_init))

    cases = [
        ("h512_w256", 256, 4, 2, 512, 512, 512, 512, base_init, pool_h512, 60_000_000),
        ("h512_w512", 512, 4, 4, 512, 512, 512, 512, base_init, pool_h512, 80_000_000),
        ("xl_ffn_w256", 256, 4, 2, 512, 1024, 1024, 1024, str(xl_ffn_init), pool_xl_ffn, 50_000_000),
        ("xl_h768_w256", 256, 4, 2, 768, 1024, 1024, 1024, str(xl_h768_init), pool_xl_h768, 50_000_000),
        ("xl_h768_w512", 512, 4, 4, 768, 1024, 1024, 1024, str(xl_h768_init), pool_xl_h768, 60_000_000),
    ]

    results = []
    for name, workers, buffers, mb_div, hidden, pre_ffn, ffn, critic, init_p, pool_p, steps in cases:
        out_dir = Path(f"/tmp/bench_{name}")
        shutil.rmtree(out_dir, ignore_errors=True)
        cmd = [
            sys.executable, "/app/train/train.py",
            "--output", str(out_dir),
            "--init-weights", init_p,
            "--steps", str(steps),
            "--seed", "901",
            *_common_v5_args(
                workers=workers, buffers=buffers, hidden=hidden,
                pre_ffn_dim=pre_ffn, ffn_dim=ffn, critic_dim=critic,
                pool_file=pool_p, minibatch_div=mb_div,
            ),
            "--ema-decay", "0.9995",
            "--entropy", "0.0012", "--entropy-floor", "0.0004", "--entropy-half-life", "2000000000",
            "--entropy-head-scale", "0.015,1.5,0.20", "--entropy-free-rows", "1",
            "--checkpoint-every", "1000000000", "--metrics-every", "5000000",
        ]
        # Single-member bench pool for XL doesn't have pinned members -> use plain bank groups
        if pool_p != pool_h512:
            i_bg = cmd.index("--bank-groups")
            cmd[i_bg + 1] = "all,all,all,all"
            i_po = cmd.index("--pinned-opponents")
            del cmd[i_po:i_po + 2]
            cmd.remove("--pinned-mirror")

        print(f"[BENCH {gpu_label}] Running {name} ({steps/1e6:.0f}M steps)...", flush=True)
        t_start = time.perf_counter()
        proc = subprocess.run(cmd, cwd="/app", env=env, capture_output=True, text=True)
        wall_s = time.perf_counter() - t_start
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "")[-800:]
            print(f"[BENCH {gpu_label}] FAILED {name} rc={proc.returncode}:\n{err_tail}", flush=True)
            results.append({"case": name, "ok": False, "error": err_tail})
            continue

        # Read steady-state SPS and rollout/train split from second half of metrics.jsonl
        mfile = out_dir / "metrics.jsonl"
        rows = [json.loads(line) for line in mfile.read_text().splitlines() if line.strip()] if mfile.exists() else []
        steady_sps = []
        tail = rows[len(rows) // 2 :] if len(rows) >= 4 else rows
        if len(tail) >= 2:
            for r0, r1 in zip(tail[:-1], tail[1:]):
                dt = float(r1.get("elapsed", 0)) - float(r0.get("elapsed", 0))
                ds = float(r1.get("learner_steps", 0)) - float(r0.get("learner_steps", 0))
                if dt > 0.1 and ds > 0:
                    steady_sps.append(ds / dt)
        if not steady_sps and rows:
            steady_sps = [float(r.get("learner_sps", 0.0)) for r in rows[-3:] if r.get("learner_sps", 0) > 0]
        sps = sum(steady_sps) / len(steady_sps) if steady_sps else 0.0
        roll_ms = 1000.0 * sum(float(r.get("rollout_seconds", 0.0)) for r in tail) / max(len(tail), 1)
        train_ms = 1000.0 * sum(float(r.get("train_seconds", 0.0)) for r in tail) / max(len(tail), 1)
        wall_ms = 1000.0 * sum(float(r.get("wall_seconds", 0.0)) for r in tail) / max(len(tail), 1)
        cost_per_1b = (1e9 / max(sps, 1.0)) / 3600.0 * hr_cost
        hrs_per_10b = (10e9 / max(sps, 1.0)) / 3600.0
        rec = {
            "case": name,
            "ok": True,
            "workers": workers,
            "hidden": hidden,
            "pre_ffn": pre_ffn,
            "ffn": ffn,
            "critic": critic,
            "steady_sps": round(sps, 0),
            "rollout_ms": round(roll_ms, 1),
            "train_ms": round(train_ms, 1),
            "wall_ms": round(wall_ms, 1),
            "wall_s": round(wall_s, 1),
            "hr_cost": round(hr_cost, 3),
            "usd_per_1b": round(cost_per_1b, 2),
            "hrs_per_10b": round(hrs_per_10b, 2),
        }
        print(
            f"[BENCH {gpu_label}] {name:14s} | {sps/1e3:6.1f}k sps (roll={roll_ms:.0f}ms tr={train_ms:.0f}ms) | "
            f"${hr_cost:.2f}/hr | ${cost_per_1b:.2f}/1B | {hrs_per_10b:.2f}h/10B",
            flush=True,
        )
        results.append(rec)

    out = {
        "gpu_label": gpu_label,
        "gpu_name": info["gpu_name"],
        "sm_arch": info["sm_arch"],
        "cpus": cpus,
        "env_threads": info["env_threads"],
        "hr_cost": round(hr_cost, 3),
        "build_key": info["build_key"],
        "build_s": info["build_s"],
        "cases": results,
    }
    Path("/vol/bench").mkdir(parents=True, exist_ok=True)
    Path(f"/vol/bench/{gpu_label}.json").write_text(json.dumps(out, indent=2) + "\n")
    vol.commit()
    return out


# ---------------------------------------------------------------------------
# 2. Controlled Ablation Arms (A: Single-Slot+No-Idle-Hold, B: v5-XL, C: Control)
# ---------------------------------------------------------------------------

@app.function(image=bopl_image, volumes={"/vol": vol}, timeout=54000, memory=49152)
def run_ablation_arm(
    arm: str,
    gpu_label: str,
    cpus: float,
    workers: int = 256,
    body_steps: int = 5_000_000_000,
    anneal_steps: int = 2_000_000_000,
    init_ckpt: str = "/vol/checkpoints/v5_41b_s3_ema.bin",
    xl_hidden: int = 768,
    xl_ffn: int = 1024,
    seed: int = 201,
    run_tag: str = "ablation_v1",
) -> dict[str, Any]:
    info = _setup_container(cpus)
    env = info["env"]
    t_all = time.perf_counter()

    arm_vol = Path(f"/vol/arms/{run_tag}/{arm}")
    arm_vol.mkdir(parents=True, exist_ok=True)
    work_dir = Path(f"/tmp/arm_{arm}")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    mb_div = 2 if workers <= 256 else 4
    hidden, pre_ffn, ffn, critic = 512, 512, 512, 512
    pool_file = "/app/league/train_pool_v5_h512.json"
    arm_init = init_ckpt
    extra_body: list[str] = []
    extra_anneal: list[str] = []
    head_scale_body = "0.015,1.5,0.20"
    head_scale_anneal = "0.015,1.2,0.20"

    if arm == "arm_a_single_slot":
        # Revive single-slot buttons (with chords zeroed!) + lift h=2/4 holds, then enforce
        # true per-seat --single-slot-only 1 and --no-idle-hold 1!
        rev_init = work_dir / "init_revived_single_slot.bin"
        subprocess.run(
            [
                sys.executable, "/app/train/surgery.py",
                init_ckpt, str(rev_init),
                "--revive-buttons", "--chord-scale", "0.0",
                "--hold2-mix", "0.93", "--hold4-mix", "0.86", "--seed", str(seed),
            ],
            cwd="/app", env=env, check=True,
        )
        arm_init = str(rev_init)
        extra_body = ["--single-slot-only", "1", "--no-idle-hold", "1"]
        extra_anneal = ["--single-slot-only", "1", "--no-idle-hold", "1"]
        head_scale_body = "0.015,1.8,0.25"
        head_scale_anneal = "0.015,1.4,0.20"
    elif arm == "arm_b_v5_xl":
        hidden, pre_ffn, ffn, critic = xl_hidden, xl_ffn, xl_ffn, xl_ffn
        arm_init, pool_file = _ensure_xl_pool(
            hidden=hidden, pre_ffn_dim=pre_ffn, ffn_dim=ffn, critic_dim=critic,
            init_ckpt=init_ckpt, env=env,
        )
    elif arm == "arm_c_control":
        pass
    else:
        raise ValueError(f"Unknown arm: {arm}")

    common = _common_v5_args(
        workers=workers, buffers=4, hidden=hidden,
        pre_ffn_dim=pre_ffn, ffn_dim=ffn, critic_dim=critic,
        pool_file=pool_file, minibatch_div=mb_div,
    )

    body_dir = work_dir / "body"
    print(f"[{arm}] START BODY ({body_steps/1e9:.1f}B steps, h={hidden}, ffn={ffn}, w={workers}) on {info['gpu_name']}", flush=True)
    body_cmd = [
        sys.executable, "/app/train/train.py",
        "--output", str(body_dir),
        "--init-weights", arm_init,
        "--steps", str(body_steps),
        "--schedule-steps", str(body_steps),
        "--seed", str(seed),
        *common,
        *extra_body,
        "--ema-decay", "0.99995",
        "--entropy", "0.0012", "--entropy-floor", "0.0004", "--entropy-half-life", "2000000000",
        "--entropy-head-scale", head_scale_body, "--entropy-free-rows", "1",
        "--checkpoint-every", "1000000000", "--metrics-every", "50000000",
    ]
    subprocess.run(body_cmd, cwd="/app", env=env, check=True)

    body_res = json.loads((body_dir / "result.json").read_text())
    body_ckpt = Path(body_res["checkpoint"])
    body_ema = body_ckpt.with_name(body_ckpt.stem + "-ema.bin")

    # Save body EMA + metrics to volume before starting cooldown
    shutil.copy2(body_ema, arm_vol / "body-ema.bin")
    shutil.copy2(str(body_ema) + ".json", arm_vol / "body-ema.bin.json")
    if (body_dir / "metrics.jsonl").exists():
        shutil.copy2(body_dir / "metrics.jsonl", arm_vol / "body_metrics.jsonl")
    vol.commit()

    anneal_dir = work_dir / "anneal"
    print(f"[{arm}] START COOLDOWN ({anneal_steps/1e9:.1f}B cosine) from {body_ema.name}", flush=True)
    anneal_cmd = [
        sys.executable, "/app/train/train.py",
        "--output", str(anneal_dir),
        "--init-weights", str(body_ema),
        "--steps", str(anneal_steps),
        "--seed", str(seed + 1),
        *common,
        *extra_anneal,
        "--anneal-lr", "1", "--min-lr-ratio", "0.05",
        "--ema-decay", "0.9995",
        "--entropy", "0.0005", "--entropy-floor", "0.0002", "--entropy-half-life", "1500000000",
        "--entropy-head-scale", head_scale_anneal, "--entropy-free-rows", "1",
        "--checkpoint-every", "1000000000", "--metrics-every", "50000000",
    ]
    subprocess.run(anneal_cmd, cwd="/app", env=env, check=True)

    an_res = json.loads((anneal_dir / "result.json").read_text())
    an_ckpt = Path(an_res["checkpoint"])
    an_ema = an_ckpt.with_name(an_ckpt.stem + "-ema.bin")

    final_ema_vol = arm_vol / "final-ema.bin"
    final_live_vol = arm_vol / "final-live.bin"
    shutil.copy2(an_ema, final_ema_vol)
    shutil.copy2(str(an_ema) + ".json", str(final_ema_vol) + ".json")
    shutil.copy2(an_ckpt, final_live_vol)
    shutil.copy2(str(an_ckpt) + ".json", str(final_live_vol) + ".json")
    if (anneal_dir / "metrics.jsonl").exists():
        shutil.copy2(anneal_dir / "metrics.jsonl", arm_vol / "anneal_metrics.jsonl")
    vol.commit()

    # Full 5,500-game held-out scorecard + atlas + targeted head-to-head evals on GPU!
    print(f"[{arm}] RUNNING HELD-OUT SCORECARD & TARGETED EVALS...", flush=True)
    sc_dir = work_dir / "scorecard"
    eval_threads = max(8, int(round(cpus * 1.5)))
    subprocess.run(
        [
            sys.executable, "/app/eval/scorecard.py", "run",
            "--candidate", str(final_ema_vol),
            "--out", str(sc_dir),
            "--slots", "256",
            "--threads", str(eval_threads),
            "--no-search",
        ],
        cwd="/app", env=env, check=True,
    )
    # Extra head-to-head evals: vs init 41B EMA, vs l2-me30-missile, vs v5-exp-missile-curve-w4-d9
    sys.path[:0] = ["/app/eval", "/app/league", "/app/native/tools"]
    import gpu_eval

    pa = gpu_eval.parse_participant(str(final_ema_vol), device="cuda", use_bf16=True)
    extras = {}
    for ename, opp, pairs, b_kits in (
        ("vs_init_41b", init_ckpt, 500, None),
        ("vs_l2_me30_missile", "/vol/pool_bins/l2-me30-missile.bin", 250, [[10, 4, 2]]),
        ("vs_w4_missile_curve", "/vol/pool_bins/v5-exp-missile-curve-w4-d9.bin", 250, [[10, 4, 2], [10, 14, 2], [10, 11, 14], [10, 6, 31]]),
    ):
        if not Path(opp).exists():
            continue
        extras[ename] = gpu_eval.evaluate_matchup(
            str(final_ema_vol), opp,
            pairs=pairs, seed_base=710001,
            swap_kits=(b_kits is None), b_kits=b_kits,
            n_slots=256, n_threads=eval_threads,
            pa_loaded=pa,
        )
        r = extras[ename]
        print(
            f"[{arm}] {ename:22s} | sc={r['score']:.3f}±{r['se']:.3f} preSD={r['score_sd_draw']:.3f} "
            f"KH={r['kh_pre_cast']:.2f}/{r['kh_pre_b_cast']:.2f}/m SD={r['sd_rate']*100:.1f}% "
            f"latch={r['latched_frac_a']*100:.1f}%",
            flush=True,
        )

    # Copy scorecard summary + atlas (skip bulky per-game jsonl on volume unless needed; keep summary + atlas!)
    sc_vol = arm_vol / "scorecard"
    sc_vol.mkdir(parents=True, exist_ok=True)
    for fname in ("summary.json", "atlas.md", "atlas.json"):
        p = sc_dir / fname
        if p.exists():
            shutil.copy2(p, sc_vol / fname)

    elapsed_s = time.perf_counter() - t_all
    est_cost = (elapsed_s / 3600.0) * _hourly_cost(gpu_label, cpus, 48.0)
    sc_summary = json.loads((sc_dir / "summary.json").read_text()) if (sc_dir / "summary.json").exists() else {}
    summary = {
        "arm": arm,
        "run_tag": run_tag,
        "gpu": gpu_label,
        "gpu_name": info["gpu_name"],
        "hidden": hidden,
        "pre_ffn": pre_ffn,
        "ffn": ffn,
        "critic": critic,
        "body_steps": body_steps,
        "anneal_steps": anneal_steps,
        "elapsed_s": round(elapsed_s, 1),
        "est_usd": round(est_cost, 2),
        "final_ema": str(final_ema_vol),
        "scorecard": sc_summary,
        "extras": extras,
    }
    (arm_vol / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    vol.commit()
    print(f"[{arm}] COMPLETE in {elapsed_s/60:.1f}m (~${est_cost:.2f})", flush=True)
    return summary


# ---------------------------------------------------------------------------
# 3. Parallel 10-Exploiter Wave-5 Swarm
# ---------------------------------------------------------------------------

WAVE5_SPECS = [
    # (name, style_rel, lineups_rel, delay, seed, min_kh, max_sd)
    ("v5_exp_missile_curve", "styles/v5_exp_missile_curve.toml", "native/data/lineups-v5-exp-missile-curve.txt", 9, 8501, 0.35, 0.30),
    ("v5_exp_close_brawl",   "styles/v5_exp_close_brawl.toml",   "native/data/lineups-v5-exp-close-brawl.txt",   9, 8502, 0.45, 0.28),
    ("v5_exp_magnet_pull",   "styles/v5_exp_magnet_pull.toml",   "native/data/lineups-v5-exp-magnet-pull.txt",   9, 8503, 0.45, 0.28),
    ("v5_exp_shrink_eat",    "styles/v5_exp_shrink_eat.toml",    "native/data/lineups-v5-exp-shrink-eat.txt",    9, 8504, 0.45, 0.28),
    ("v5_exp_drill_pin",     "styles/v5_exp_drill_pin.toml",     "native/data/lineups-v5-exp-drill-pin.txt",     9, 8505, 0.45, 0.28),
    ("v5_exp_rewind_beam",   "styles/v5_exp_rewind_beam.toml",   "native/data/lineups-v5-exp-rewind-beam.txt",   9, 8506, 0.45, 0.28),
    ("v5_exp_kickoff_blitz", "styles/v5_exp_kickoff_blitz.toml", "native/data/lineups-v5-exp-kickoff-blitz.txt", 9, 8507, 0.45, 0.28),
    ("v5_exp_blink_plat",    "styles/v5_exp_blink_plat.toml",    "native/data/lineups-v5-exp-blink-plat.txt",    9, 8508, 0.40, 0.28),
    ("v5_exp_bow_zoning",    "styles/v5_exp_bow_zoning.toml",    "native/data/lineups-v5-exp-bow-zoning.txt",    9, 8509, 0.35, 0.30),
    ("v5_exp_trap_control",  "styles/v5_exp_trap_control.toml",  "native/data/lineups-v5-exp-trap-control.txt",  9, 8510, 0.35, 0.30),
]


@app.function(image=bopl_image, volumes={"/vol": vol}, timeout=14400, memory=32768)
def run_exploiter(
    spec: tuple[str, str, str, int, int, float, float],
    gpu_label: str,
    cpus: float,
    workers: int = 256,
    steps: int = 1_500_000_000,
    target_ckpt: str = "/vol/checkpoints/v5_41b_s3_ema.bin",
    wave_tag: str = "w5",
) -> dict[str, Any]:
    name, style_rel, lineups_rel, delay, seed, min_kh, max_sd = spec
    info = _setup_container(cpus)
    env = info["env"]
    t0 = time.perf_counter()

    member = f"{name.replace('_', '-')}-{wave_tag}-d{delay}"
    out_vol = Path(f"/vol/swarm/{wave_tag}/{member}")
    out_vol.mkdir(parents=True, exist_ok=True)
    work_dir = Path(f"/tmp/exp_{name}")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Copy target ckpt into /app/native/artifacts/rl/target_main so registry relative_to(ROOT) works
    tdir = Path("/app/native/artifacts/rl/target_main")
    tdir.mkdir(parents=True, exist_ok=True)
    local_target = tdir / "main-ema.bin"
    shutil.copy2(target_ckpt, local_target)
    shutil.copy2(target_ckpt + ".json", str(local_target) + ".json")

    sys.path[:0] = ["/app/eval", "/app/league", "/app/native/tools"]
    import gpu_eval
    import registry

    target_pool = work_dir / "target_main.json"
    row = registry.checkpoint_member("target-main", "main", local_target, loadouts=None)
    registry.write([row], {}, path=target_pool)

    mb_div = 2 if workers <= 256 else 4
    run_dir = work_dir / "run"
    print(f"[SWARM {member}] Training {steps/1e9:.2f}B fair d={delay}v9 on {info['gpu_name']} (w={workers})", flush=True)
    cmd = [
        sys.executable, "/app/train/train.py",
        "--game", "/app/native/artifacts/rl/libbopl_sim.so",
        "--output", str(run_dir),
        "--init-weights", str(local_target),
        "--opponents-file", str(target_pool),
        "--opponents", "target-main",
        "--historical-every", "1",
        "--banks", "4",
        "--bank-groups", "league,league,league,league",
        "--pool-size", "2",
        "--snapshot-interval", "10000000000",
        "--pfsp-p", "1.0",
        "--learner-delay", str(delay),
        "--loadout-set", f"/app/{lineups_rel}",
        "--loadout-learner-first",
        "--training-maps", "training-111",
        "--episode-ticks", "10800",
        "--workers", str(workers), "--buffers", "4",
        "--horizon", "128", "--learner-passes", "1", "--minibatch-div", str(mb_div),
        "--cudagraphs", "1",
        "--encoder", "v4", "--hidden", "512", "--layers", "1",
        "--v4-set-dim", "128", "--v4-set-inner", "64", "--v4-flat-dim", "256",
        "--v4-ffn-dim", "512", "--v4-critic-dim", "512",
        "--v4-critic-privileged", "1", "--v4-mean-pool", "1", "--v4-ablate", "112",
        "--v4-ent-attn", "4", "--v4-pre-ffn-dim", "512",
        "--v4-critic-bins", "21", "--v4-belief-aux", "1", "--v4-geo-ext", "1",
        "--v4-full-rows", "0", "--v4-row-budget", "6,12,18,8",
        "--aim-fourier", "4", "--aim-ar", "1",
        "--optimizer", "muon-adamw", "--learning-rate", "0.00024", "--adam-lr", "0.00012",
        "--anneal-lr", "1", "--min-lr-ratio", "0.08",
        "--weight-decay", "0.00015", "--vf-coef", "0.5", "--ema-decay", "0.9995",
        "--entropy", "0.0014", "--entropy-floor", "0.0005", "--entropy-half-life", "1000000000",
        "--entropy-head-scale", "0.015,2.2,0.40", "--entropy-free-rows", "1",
        "--reward-kill", "0.2883693237829292", "--reward-timeout", "-1",
        "--style", "/app/styles/offense_kill_12_fast.toml", f"/app/{style_rel}",
        "--style-fade-steps", "1000000000000000000",
        "--steps", str(steps),
        "--checkpoint-every", "500000000", "--metrics-every", "50000000",
        "--no-eval", "--no-in-run-rating",
        "--seed", str(seed),
    ]
    subprocess.run(cmd, cwd="/app", env=env, check=True)

    res = json.loads((run_dir / "result.json").read_text())
    ckpt = Path(res["checkpoint"])
    ema = ckpt.with_name(ckpt.stem + "-ema.bin")

    # Gate on GPU (400 pairs = 800 games on all-124 against target Main!)
    kits = [list(map(int, k)) for k in tomllib.loads((Path("/app") / style_rel).read_text())["kits"]]
    eval_threads = max(8, int(round(cpus * 1.5)))
    ev = gpu_eval.evaluate_matchup(
        str(ema), str(local_target),
        pairs=400, seed_base=551001,
        swap_kits=False, a_kits=kits, b_kits=None,
        delay_a=delay, delay_b=9,
        n_slots=256, n_threads=eval_threads,
    )
    checks = {
        "score_min": ev["score"] >= 0.54,
        "score_max": ev["score"] <= 0.96,
        "kh_pre_cast": ev["kh_pre_cast"] >= min_kh,
        "sd_rate": ev["sd_rate"] <= max_sd,
        "median_s": ev["median_s"] <= 45.0,
    }
    passed = all(checks.values())
    elapsed_s = time.perf_counter() - t0
    est_cost = (elapsed_s / 3600.0) * _hourly_cost(gpu_label, cpus, 32.0)

    dst_bin = out_vol / f"{member}.bin"
    shutil.copy2(ema, dst_bin)
    shutil.copy2(str(ema) + ".json", str(dst_bin) + ".json")

    gate = {
        "name": member,
        "style": style_rel,
        "delay": delay,
        "kits": kits,
        "passed": passed,
        "checks": checks,
        "trained_delay_eval": ev,
        "elapsed_s": round(elapsed_s, 1),
        "est_usd": round(est_cost, 2),
        "gpu": gpu_label,
        "vol_bin": str(dst_bin),
    }
    (out_vol / f"{member}.gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    vol.commit()
    status = "PASS" if passed else "FAIL"
    print(
        f"[SWARM {status}] {member:28s} | sc={ev['score']:.3f}±{ev['se']:.3f} preSD={ev['score_sd_draw']:.3f} "
        f"| KH={ev['kh_pre_cast']:.2f}/m ckpm={ev['ckpm_a']:.2f}/m SD={ev['sd_rate']*100:.1f}% med={ev['median_s']:.1f}s "
        f"| {elapsed_s/60:.1f}m (~${est_cost:.2f}) | {checks}",
        flush=True,
    )
    return gate


# ---------------------------------------------------------------------------
# Local CLI entrypoint (`modal run cloud/modal_bopl.py --mode ...`)
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main(
    mode: str = "bench",
    gpu: str = "RTX-PRO-6000",
    cpu: float = 16.0,
    workers: int = 256,
    body_steps: int = 5_000_000_000,
    anneal_steps: int = 2_000_000_000,
    steps: int = 1_500_000_000,
    init_ckpt: str = "/vol/checkpoints/v5_41b_s3_ema.bin",
    xl_hidden: int = 768,
    xl_ffn: int = 1024,
    arms: str = "arm_a_single_slot,arm_b_v5_xl,arm_c_control",
    run_tag: str = "ablation_v1",
    wave_tag: str = "w5",
    only: str = "",
):
    if mode == "bench":
        configs = [
            ("L40S", 12.0, 48.0),
            ("RTX-PRO-6000", 16.0, 48.0),
            ("H100", 16.0, 48.0),
        ]
        print(f"Launching 3-way GPU bench in parallel: {configs}", flush=True)
        calls = [
            bench_gpu.with_options(gpu=g, cpu=c, memory=int(m * 1024)).spawn(g, c, m)
            for g, c, m in configs
        ]
        results = [call.get() for call in calls]
        print("\n================ MODAL 3-GPU BENCHMARK SUMMARY ================", flush=True)
        for r in results:
            print(f"\n{r['gpu_label']} ({r['gpu_name']}, {r['sm_arch']}, {r['cpus']}c, ${r['hr_cost']:.2f}/hr, build {r['build_s']}s):")
            for c in r["cases"]:
                if c.get("ok"):
                    print(
                        f"  {c['case']:14s} | {c['steady_sps']/1e3:6.1f}k sps "
                        f"(roll={c.get('rollout_ms',0):4.0f}ms tr={c.get('train_ms',0):4.0f}ms) | "
                        f"${c['usd_per_1b']:5.2f}/1B | {c['hrs_per_10b']:4.2f}h/10B"
                    )
                else:
                    print(f"  {c['case']:14s} | FAILED")
        out_local = ROOT / "native/artifacts/rl/modal_bench.json"
        out_local.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved local bench report -> {out_local}", flush=True)

    elif mode == "bench-ada":
        configs = [
            ("L4", 12.0, 32.0),
            ("L4", 16.0, 32.0),
            ("L40S", 24.0, 48.0),
        ]
        print(f"Launching 3-way Ada (sm_89 cached!) bench in parallel: {configs}", flush=True)
        calls = [
            bench_gpu.with_options(gpu=g, cpu=c, memory=int(m * 1024)).spawn(g, c, m)
            for g, c, m in configs
        ]
        results = [call.get() for call in calls]
        print("\n================ MODAL ADA (L4 vs L40S-24c) BENCHMARK ================", flush=True)
        for r in results:
            print(f"\n{r['gpu_label']} ({r['gpu_name']}, {r['sm_arch']}, {r['cpus']}c, ${r['hr_cost']:.2f}/hr, build {r['build_s']}s):")
            for c in r["cases"]:
                if c.get("ok"):
                    print(
                        f"  {c['case']:14s} | {c['steady_sps']/1e3:6.1f}k sps "
                        f"(roll={c.get('rollout_ms',0):4.0f}ms tr={c.get('train_ms',0):4.0f}ms) | "
                        f"${c['usd_per_1b']:5.2f}/1B | {c['hrs_per_10b']:4.2f}h/10B"
                    )
                else:
                    print(f"  {c['case']:14s} | FAILED")
        out_local = ROOT / "native/artifacts/rl/modal_bench_ada.json"
        out_local.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved local bench report -> {out_local}", flush=True)

    elif mode == "arms":
        arm_list = [x.strip() for x in arms.split(",") if x.strip()]
        print(
            f"Launching {len(arm_list)} ablation arms in parallel on {gpu} (cpu={cpu}, w={workers}, "
            f"body={body_steps/1e9:.1f}B + anneal={anneal_steps/1e9:.1f}B, xl=h{xl_hidden}/ffn{xl_ffn}): {arm_list}",
            flush=True,
        )
        fn = run_ablation_arm.with_options(gpu=gpu, cpu=cpu, memory=49152)
        calls = [
            fn.spawn(
                arm, gpu, cpu, workers, body_steps, anneal_steps,
                init_ckpt, xl_hidden, xl_ffn, 201 + i * 10, run_tag,
            )
            for i, arm in enumerate(arm_list)
        ]
        results = [call.get() for call in calls]
        out_local = ROOT / f"native/artifacts/rl/modal_arms_{run_tag}.json"
        out_local.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nALL ARMS COMPLETE! Saved -> {out_local}", flush=True)

    elif mode == "swarm":
        specs = WAVE5_SPECS
        if only:
            wanted = {x.strip() for x in only.split(",") if x.strip()}
            specs = [s for s in specs if s[0] in wanted]
        print(
            f"Launching {len(specs)} Wave-{wave_tag} exploiters in parallel on {gpu} (cpu={cpu}, w={workers}, steps={steps/1e9:.2f}B)",
            flush=True,
        )
        fn = run_exploiter.with_options(gpu=gpu, cpu=cpu, memory=32768)
        calls = [fn.spawn(s, gpu, cpu, workers, steps, init_ckpt, wave_tag) for s in specs]
        results = [call.get() for call in calls]
        out_local = ROOT / f"native/artifacts/rl/modal_swarm_{wave_tag}.json"
        out_local.write_text(json.dumps(results, indent=2) + "\n")
        passed = [r for r in results if r.get("passed")]
        total_usd = sum(r.get("est_usd", 0.0) for r in results)
        print(
            f"\nSWARM {wave_tag} COMPLETE: {len(passed)}/{len(results)} PASSED (~${total_usd:.2f} total) -> {out_local}",
            flush=True,
        )
    else:
        raise SystemExit(f"Unknown --mode {mode!r}; expected bench|arms|swarm")
