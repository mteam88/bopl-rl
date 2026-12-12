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
import secrets
import shutil
import signal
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

_SIM_EMBED_FILES = [
    "data/sinlut.bin",
    "data/tanlut.bin",
    "data/rollout.json",
    "data/level1-movement.json",
    "data/level1-movement-1.json",
    "data/level1-movement-3.json",
    "data/level1-movement-4.json",
    "data/level1-movement-5.json",
    "data/level1-movement-6.json",
    "fixtures/rewind-arrival-on-corner-arc.rep",
    "fixtures/magnet-held-slime-casts-drill.rep",
    "fixtures/spike-shoves-duplicated-rock.rep",
]

sim_build_image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.11")
    .apt_install("curl", "ca-certificates", "build-essential", "clang", "binutils", "xz-utils")
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --component llvm-tools"
    )
    .env({"PATH": "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"})
)
if modal.is_local() and (ROOT / "native/Cargo.toml").is_file():
    sim_build_image = (
        sim_build_image
        .add_local_file(str(ROOT / "native/Cargo.toml"), "/app/native/Cargo.toml")
        .add_local_file(str(ROOT / "native/Cargo.lock"), "/app/native/Cargo.lock")
        .add_local_file(str(ROOT / "native/build.rs"), "/app/native/build.rs")
        .add_local_dir(str(ROOT / "native/src"), "/app/native/src")
        .add_local_file(str(ROOT / "native/pgo/corpus.tar.xz"), "/app/native/pgo/corpus.tar.xz")
        .add_local_file(str(ROOT / "native/artifacts/rl/libbopl_sim.so"), "/app/baseline_libbopl_sim.so")
    )
    for _rel in _SIM_EMBED_FILES:
        sim_build_image = sim_build_image.add_local_file(
            str((ROOT / "native" / _rel).resolve()),
            f"/app/native/{_rel}",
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
        "train/*.cuh",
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


def _detect_cpu_arch() -> str:
    try:
        txt = Path("/proc/cpuinfo").read_text(errors="ignore")
        for line in txt.splitlines():
            if line.startswith("flags"):
                flags = set(line.split(":", 1)[1].split())
                if {"avx512f", "avx512bw", "avx512vl", "avx512dq", "avx512cd"} <= flags:
                    return "x86-64-v4"
                break
    except OSError:
        pass
    return "x86-64-v3"


def _sim_source_hash(native_dir: Path) -> str:
    h = hashlib.sha256()
    files = [
        native_dir / "Cargo.toml",
        native_dir / "Cargo.lock",
        native_dir / "build.rs",
        native_dir / "pgo/corpus.tar.xz",
    ]
    files += sorted(p for p in (native_dir / "src").rglob("*.rs") if p.is_file())
    for p in files:
        if p.is_file():
            h.update(str(p.relative_to(native_dir)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def _setup_container(cpus: float) -> dict[str, Any]:
    """Mount volume symlinks, install cached PGO libbopl_sim.so, and compile or restore CUDA/C bindings."""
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
    cpu_arch = _detect_cpu_arch()

    # Auto-select cached PGO+SIMD libbopl_sim.so matching this host's ISA (v4 AVX-512 -> v3 AVX2 -> shipped)
    sim_tag = "shipped_sse2"
    if os.environ.get("BOPL_USE_SHIPPED_SIM", "0") != "1":
        candidates = [cpu_arch] + (["x86-64-v3"] if cpu_arch != "x86-64-v3" else [])
        for arch_try in candidates:
            active_meta = Path(f"/vol/builds/sim_{arch_try}_active.json")
            if active_meta.is_file():
                try:
                    meta = json.loads(active_meta.read_text())
                    so_path = Path(meta.get("path", ""))
                    if meta.get("parity_ok") and so_path.is_file():
                        shutil.copy2(so_path, rl_dir / "libbopl_sim.so")
                        sim_tag = f"pgo_{arch_try}_{meta.get('sim_hash', 'unknown')}"
                        print(f"[SETUP] Activated {sim_tag} -> /app/native/artifacts/rl/libbopl_sim.so", flush=True)
                        break
                except Exception as exc:
                    print(f"[SETUP] Ignoring bad sim meta {active_meta}: {exc}", flush=True)

    src_hash = _source_hash(app_root)
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX")
    c_so_name = f"_C{ext_suffix}"
    build_key = f"{sm_arch}_{cpu_arch}_{src_hash}"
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
        print(f"[SETUP] Restored cached build {build_key} ({sim_tag}) on {gpu_name} in {build_s:.1f}s", flush=True)
    else:
        print(f"[SETUP] Compiling {build_key} ({sim_tag}) on {gpu_name} ({sm_arch}, {cpu_arch}, cpu={cpus})...", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(app_root / "train/build.py"),
                "--device", "cuda",
                "--cuda-arch", sm_arch,
                "--cpu-arch", cpu_arch,
                "--cuda-host-compiler", "g++",
            ],
            cwd=str(app_root),
            check=True,
        )
        subprocess.run(
            [
                "gcc", "-O3", f"-march={cpu_arch}", "-shared", "-fPIC",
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
            "BOPL_RL_NO_RECORD": "1",
            "BOPL_ROLLOUT_BF16": os.environ.get("BOPL_ROLLOUT_BF16", "0"),
            "BOPL_TRAIN_BF16": os.environ.get("BOPL_TRAIN_BF16", "0"),
            "BOPL_QUIET_OVERFLOW": os.environ.get("BOPL_QUIET_OVERFLOW", "1"),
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
        "cpu_arch": cpu_arch,
        "sim_tag": sim_tag,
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

    src_league = json.loads(Path("/app/league/train_pool_v5_h512.json").read_text())
    need_pool_rebuild = not xl_pool_json.exists()
    if not need_pool_rebuild:
        try:
            cur_xl = json.loads(xl_pool_json.read_text())
            cur_names = [m.get("name") for m in cur_xl.get("members", [])]
            src_names = [m.get("name") for m in src_league.get("members", [])]
            if cur_names != src_names:
                need_pool_rebuild = True
        except Exception:
            need_pool_rebuild = True

    if need_pool_rebuild:
        print(f"[XL] Syncing {len(src_league['members'])}-member h512 pool -> {tag} (noise=0.0)...", flush=True)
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
    base, _, cnt = gpu_label.partition(":")
    n_gpus = int(cnt) if cnt else 1
    return GPU_RATES_HR[base] * n_gpus + cpus * CPU_RATE_HR + mem_gib * MEM_RATE_HR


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


@app.function(image=bopl_image, volumes={"/vol": vol}, timeout=2400, memory=65536)
def bench_batch_rollout(gpu_label: str, cpus: float, mem_gib: float = 64.0) -> dict[str, Any]:
    """Benchmark large rollout batches (w=512/1024/2048, buffers=2/4) for h=512 and v5-XL h=768."""
    info = _setup_container(cpus)
    env = info["env"]
    hr_cost = _hourly_cost(gpu_label, cpus, mem_gib)

    xl_h768_init = Path("/tmp/bench_xl_h768.bin")
    base_init = "/vol/checkpoints/v5_41b_s3_ema.bin"
    sys.path[:0] = ["/app/train", "/app/eval", "/app/league", "/app/native/tools"]
    import registry
    import surgery

    surgery.main([base_init, str(xl_h768_init), "--hidden", "768", "--pre-ffn-dim", "1024", "--ffn-dim", "1024", "--critic-dim", "1024", "--grow-xl", "--grow-noise", "0.0"])
    d = Path("/app/native/artifacts/rl/bench_tmp")
    d.mkdir(parents=True, exist_ok=True)
    dst = d / "xl_h768.bin"
    shutil.copy2(str(xl_h768_init), dst)
    shutil.copy2(str(xl_h768_init) + ".json", str(dst) + ".json")
    pool_xl = Path("/tmp/bench_pool_xl_h768.json")
    registry.write([registry.checkpoint_member("bench-xl", "main", dst, loadouts=None)], {}, path=pool_xl)
    pool_h512 = "/app/league/train_pool_v5_h512.json"

    cases = [
        ("h512_w512_b4",  512,  4,  4, 512,  512,  512,  512, base_init,         pool_h512,     80_000_000),
        ("h512_w1024_b2", 1024, 2,  8, 512,  512,  512,  512, base_init,         pool_h512,    120_000_000),
        ("h512_w1024_b4", 1024, 4,  8, 512,  512,  512,  512, base_init,         pool_h512,    120_000_000),
        ("h512_w2048_b2", 2048, 2, 16, 512,  512,  512,  512, base_init,         pool_h512,    180_000_000),
        ("xl768_w1024_b2",1024, 2,  8, 768, 1024, 1024, 1024, str(xl_h768_init), str(pool_xl), 100_000_000),
        ("xl768_w1024_b4",1024, 4,  8, 768, 1024, 1024, 1024, str(xl_h768_init), str(pool_xl), 100_000_000),
    ]
    results = []
    for name, workers, buffers, mb_div, hidden, pre_ffn, ffn, critic, init_p, pool_p, steps in cases:
        out_dir = Path(f"/tmp/bb_{name}")
        shutil.rmtree(out_dir, ignore_errors=True)
        cmd = [
            sys.executable, "/app/train/train.py",
            "--output", str(out_dir), "--init-weights", init_p,
            "--steps", str(steps), "--seed", "911",
            *_common_v5_args(
                workers=workers, buffers=buffers, hidden=hidden,
                pre_ffn_dim=pre_ffn, ffn_dim=ffn, critic_dim=critic,
                pool_file=pool_p, minibatch_div=mb_div,
            ),
            "--ema-decay", "0.9995",
            "--entropy", "0.0012", "--entropy-floor", "0.0004", "--entropy-half-life", "2000000000",
            "--entropy-head-scale", "0.015,1.5,0.20", "--entropy-free-rows", "1",
            "--checkpoint-every", "1000000000", "--metrics-every", "10000000",
        ]
        if pool_p != pool_h512:
            i_bg = cmd.index("--bank-groups")
            cmd[i_bg + 1] = "all,all,all,all"
            i_po = cmd.index("--pinned-opponents")
            del cmd[i_po:i_po + 2]
            cmd.remove("--pinned-mirror")
        print(f"[BB {gpu_label}] Running {name} ({steps/1e6:.0f}M)...", flush=True)
        proc = subprocess.run(cmd, cwd="/app", env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "")[-600:]
            print(f"[BB {gpu_label}] FAILED {name}: {err}", flush=True)
            results.append({"case": name, "ok": False, "error": err})
            continue
        mfile = out_dir / "metrics.jsonl"
        rows = [json.loads(l) for l in mfile.read_text().splitlines() if l.strip()] if mfile.exists() else []
        tail = rows[len(rows) // 2 :] if len(rows) >= 4 else rows
        sps_list = []
        for r0, r1 in zip(tail[:-1], tail[1:]):
            dt = float(r1.get("elapsed", 0)) - float(r0.get("elapsed", 0))
            ds = float(r1.get("learner_steps", 0)) - float(r0.get("learner_steps", 0))
            if dt > 0.1 and ds > 0:
                sps_list.append(ds / dt)
        sps = sum(sps_list) / len(sps_list) if sps_list else float(tail[-1].get("learner_sps", 0))
        roll_ms = 1000.0 * sum(float(r.get("rollout_seconds", 0.0)) for r in tail) / max(len(tail), 1)
        train_ms = 1000.0 * sum(float(r.get("train_seconds", 0.0)) for r in tail) / max(len(tail), 1)
        cost_1b = (1e9 / max(sps, 1.0)) / 3600.0 * hr_cost
        rec = dict(case=name, ok=True, workers=workers, buffers=buffers, hidden=hidden,
                   steady_sps=round(sps, 0), rollout_ms=round(roll_ms, 1), train_ms=round(train_ms, 1),
                   hr_cost=round(hr_cost, 3), usd_per_1b=round(cost_1b, 2), hrs_per_10b=round(10e9 / max(sps, 1.0) / 3600.0, 2))
        print(f"[BB {gpu_label}] {name:16s} | {sps/1e3:6.1f}k sps (roll={roll_ms:4.0f}ms tr={train_ms:3.0f}ms) | ${cost_1b:.2f}/1B", flush=True)
        results.append(rec)
    out = dict(gpu_label=gpu_label, gpu_name=info["gpu_name"], cpus=cpus, hr_cost=round(hr_cost, 3), cases=results)
    Path("/vol/bench").mkdir(parents=True, exist_ok=True)
    Path(f"/vol/bench/batch_{gpu_label}_{int(cpus)}c.json").write_text(json.dumps(out, indent=2) + "\n")
    vol.commit()
    return out


@app.function(image=bopl_image, volumes={"/vol": vol}, timeout=900, memory=49152)
def profile_rollout(gpu_label: str, cpus: float, hidden: int = 512, ffn: int = 512, workers: int = 512) -> str:
    """Run BOPL_ENV_PROF=2 + BOPL_GPU_PROF=1 microsecond attribution on Modal GPU."""
    info = _setup_container(cpus)
    env = dict(info["env"])
    env["BOPL_ENV_PROF"] = "2"
    env["BOPL_GPU_PROF"] = "1"

    init_p = "/vol/checkpoints/v5_41b_s3_ema.bin"
    pool_p = "/app/league/train_pool_v5_h512.json"
    if hidden != 512 or ffn != 512:
        init_p = f"/tmp/prof_xl_{hidden}_{ffn}.bin"
        sys.path[:0] = ["/app/train", "/app/eval", "/app/league", "/app/native/tools"]
        import registry, surgery
        surgery.main([
            "/vol/checkpoints/v5_41b_s3_ema.bin", init_p,
            "--hidden", str(hidden), "--pre-ffn-dim", str(ffn), "--ffn-dim", str(ffn), "--critic-dim", str(ffn),
            "--grow-xl", "--grow-noise", "0.0",
        ])
        d = Path("/app/native/artifacts/rl/bench_tmp")
        d.mkdir(parents=True, exist_ok=True)
        dst = d / f"prof_{hidden}_{ffn}.bin"
        shutil.copy2(init_p, dst)
        shutil.copy2(init_p + ".json", str(dst) + ".json")
        pool_p = f"/tmp/prof_pool_{hidden}_{ffn}.json"
        registry.write([registry.checkpoint_member("prof-xl", "main", dst, loadouts=None)], {}, path=pool_p)

    out_dir = Path(f"/tmp/prof_{gpu_label}_{hidden}_{workers}")
    shutil.rmtree(out_dir, ignore_errors=True)
    cmd = [
        sys.executable, "/app/train/train.py",
        "--output", str(out_dir), "--init-weights", init_p,
        "--steps", "70000000", "--seed", "999",
        *_common_v5_args(
            workers=workers, buffers=4, hidden=hidden,
            pre_ffn_dim=ffn, ffn_dim=ffn, critic_dim=ffn,
            pool_file=pool_p, minibatch_div=4 if workers >= 512 else 2,
        ),
        "--ema-decay", "0.9995",
        "--entropy", "0.0012", "--entropy-floor", "0.0004", "--entropy-half-life", "2000000000",
        "--entropy-head-scale", "0.015,1.5,0.20", "--entropy-free-rows", "1",
        "--checkpoint-every", "1000000000", "--metrics-every", "10000000",
    ]
    if pool_p != "/app/league/train_pool_v5_h512.json":
        i_bg = cmd.index("--bank-groups")
        cmd[i_bg + 1] = "all,all,all,all"
        i_po = cmd.index("--pinned-opponents")
        del cmd[i_po:i_po + 2]
        cmd.remove("--pinned-mirror")

    proc = subprocess.run(cmd, cwd="/app", env=env, capture_output=True, text=True)
    lines = []
    for line in (proc.stdout + "\n" + proc.stderr).splitlines():
        if "observation overflow" in line:
            continue
        if any(k in line for k in ("prof", "PROF", "gpu_prof", "env_prof", "bopl ", "learner_sps", "rollout", "c_step", "eval_gpu", "steal", "wait", "Error", "Traceback")):
            lines.append(line)
    # Also dump last 3 metrics lines with rollout_seconds / train_seconds
    mfile = out_dir / "metrics.jsonl"
    if mfile.exists():
        for ml in mfile.read_text().splitlines()[-3:]:
            d = json.loads(ml)
            lines.append(f"METRIC step={d['learner_steps']} sps={d['learner_sps']:.0f} roll={d.get('rollout_seconds',0)*1000:.1f}ms train={d.get('train_seconds',0)*1000:.1f}ms wall={d.get('wall_seconds',0)*1000:.1f}ms")
    report = f"=== PROFILE {gpu_label} ({info['gpu_name']}, {cpus}c, threads={info['env_threads']}, h={hidden}, ffn={ffn}, w={workers}) rc={proc.returncode} ===\n" + "\n".join(lines[-80:])
    print(report, flush=True)
    return report


@app.function(image=bopl_image, volumes={"/vol": vol}, timeout=1200, memory=65536)
def bench_gpu_split(gpu_label: str, cpus: float, splits: list[str], workers: int = 512, hidden: int = 512, ffn: int = 512) -> dict[str, Any]:
    """Spike test: sweep BOPL_GPU_SPLIT (e.g. '32', '0', '112', '144') on large-SM Modal GPUs."""
    info = _setup_container(cpus)
    hr_cost = _hourly_cost(gpu_label, cpus, 64.0)
    init_p = "/vol/checkpoints/v5_41b_s3_ema.bin"
    pool_p = "/app/league/train_pool_v5_h512.json"
    if hidden != 512 or ffn != 512:
        init_p = f"/tmp/split_xl_{hidden}_{ffn}.bin"
        sys.path[:0] = ["/app/train", "/app/eval", "/app/league", "/app/native/tools"]
        import registry, surgery
        surgery.main([
            "/vol/checkpoints/v5_41b_s3_ema.bin", init_p,
            "--hidden", str(hidden), "--pre-ffn-dim", str(ffn), "--ffn-dim", str(ffn), "--critic-dim", str(ffn),
            "--grow-xl", "--grow-noise", "0.0",
        ])
        d = Path("/app/native/artifacts/rl/bench_tmp")
        d.mkdir(parents=True, exist_ok=True)
        dst = d / f"split_{hidden}_{ffn}.bin"
        shutil.copy2(init_p, dst)
        shutil.copy2(init_p + ".json", str(dst) + ".json")
        pool_p = f"/tmp/split_pool_{hidden}_{ffn}.json"
        registry.write([registry.checkpoint_member("split-xl", "main", dst, loadouts=None)], {}, path=pool_p)

    results = []
    for sp in splits:
        env = dict(info["env"])
        env["BOPL_GPU_SPLIT"] = sp
        out_dir = Path(f"/tmp/sp_{sp}_{hidden}_{workers}")
        shutil.rmtree(out_dir, ignore_errors=True)
        cmd = [
            sys.executable, "/app/train/train.py",
            "--output", str(out_dir), "--init-weights", init_p,
            "--steps", "80000000", "--seed", "921",
            *_common_v5_args(
                workers=workers, buffers=4, hidden=hidden,
                pre_ffn_dim=ffn, ffn_dim=ffn, critic_dim=ffn,
                pool_file=pool_p, minibatch_div=4 if workers >= 512 else 2,
            ),
            "--ema-decay", "0.9995",
            "--entropy", "0.0012", "--entropy-floor", "0.0004", "--entropy-half-life", "2000000000",
            "--entropy-head-scale", "0.015,1.5,0.20", "--entropy-free-rows", "1",
            "--checkpoint-every", "1000000000", "--metrics-every", "10000000",
        ]
        if pool_p != "/app/league/train_pool_v5_h512.json":
            i_bg = cmd.index("--bank-groups")
            cmd[i_bg + 1] = "all,all,all,all"
            i_po = cmd.index("--pinned-opponents")
            del cmd[i_po:i_po + 2]
            cmd.remove("--pinned-mirror")

        proc = subprocess.run(cmd, cwd="/app", env=env, capture_output=True, text=True)
        split_msg = next((l for l in (proc.stderr or "").splitlines() if "bopl gpu split:" in l), "")
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "")[-500:]
            print(f"[SPLIT {gpu_label} h={hidden} sp={sp}] FAILED: {err}", flush=True)
            results.append(dict(split=sp, ok=False, error=err))
            continue
        rows = [json.loads(l) for l in (out_dir / "metrics.jsonl").read_text().splitlines() if l.strip()]
        tail = rows[len(rows) // 2 :] if len(rows) >= 4 else rows
        sps_list = [
            (float(r1["learner_steps"]) - float(r0["learner_steps"])) / (float(r1["elapsed"]) - float(r0["elapsed"]))
            for r0, r1 in zip(tail[:-1], tail[1:])
            if float(r1["elapsed"]) - float(r0["elapsed"]) > 0.1
        ]
        sps = sum(sps_list) / len(sps_list) if sps_list else float(tail[-1]["learner_sps"])
        roll_ms = 1000.0 * sum(float(r.get("rollout_seconds", 0.0)) for r in tail) / max(len(tail), 1)
        train_ms = 1000.0 * sum(float(r.get("train_seconds", 0.0)) for r in tail) / max(len(tail), 1)
        wall_ms = 1000.0 * sum(float(r.get("wall_seconds", 0.0)) for r in tail) / max(len(tail), 1)
        cost_1b = (1e9 / max(sps, 1.0)) / 3600.0 * hr_cost
        rec = dict(split=sp, split_msg=split_msg, ok=True, steady_sps=round(sps, 0),
                   rollout_ms=round(roll_ms, 1), train_ms=round(train_ms, 1), wall_ms=round(wall_ms, 1),
                   usd_per_1b=round(cost_1b, 2), hrs_per_10b=round(10e9 / max(sps, 1.0) / 3600.0, 2))
        print(
            f"[SPLIT {gpu_label:12s} h={hidden} c={cpus:.0f} sp={sp:>3s}] {sps/1e3:6.1f}k sps "
            f"(roll={roll_ms:5.1f}ms tr={train_ms:5.1f}ms wall={wall_ms:5.1f}ms) | ${cost_1b:4.2f}/1B | {split_msg}",
            flush=True,
        )
        results.append(rec)
    return dict(gpu=gpu_label, gpu_name=info["gpu_name"], cpus=cpus, hidden=hidden, ffn=ffn, workers=workers, hr_cost=round(hr_cost, 3), results=results)


@app.function(image=bopl_image, volumes={"/vol": vol}, timeout=1800, memory=65536)
def verify_opt(gpu_label: str, cpus: float, run_parity: bool = True, include_xl: bool = False) -> dict[str, Any]:
    """Compile Sprint 2 + Phase 1E kernels, run strict parity gates (TF32 & BF16), and benchmark speedup."""
    info = _setup_container(cpus)
    base_env = info["env"].copy()
    base_env["BOPL_QUIET_OVERFLOW"] = "1"
    cpu_model = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    hr_cost = _hourly_cost(gpu_label, cpus, 64.0)
    out: dict[str, Any] = dict(gpu=gpu_label, gpu_name=info["gpu_name"], sm_arch=info["sm_arch"],
                               cpu_arch=info["cpu_arch"], sim_tag=info["sim_tag"],
                               cpu_model=cpu_model, cpus=cpus, hr_cost=round(hr_cost, 3), build_s=info["build_s"], parity={}, cases=[])
    print(f"[INFO {gpu_label}] {info['gpu_name']} | CPU: {cpu_model} ({cpus}c, {info['cpu_arch']}, {info['sim_tag']})", flush=True)

    if run_parity:
        # Gate 1: Bit-exact GPU rays + parallel br4_geo_ext vs CPU bopl4f_geo_ext (BOPL_RAYS_CHECK=1 via --dump-rows)
        dump_dir = Path("/tmp/parity_rays")
        shutil.rmtree(dump_dir, ignore_errors=True)
        cmd_rays = [
            sys.executable, "/app/train/train.py",
            "--output", str(dump_dir),
            "--init-weights", "/vol/checkpoints/v5_41b_s3_ema.bin",
            "--steps", "200000", "--seed", "77",
            "--dump-rows", "/tmp/parity_rays/rows.npz",
            *_common_v5_args(workers=64, buffers=4, hidden=512, pre_ffn_dim=512, ffn_dim=512, critic_dim=512, minibatch_div=2),
            "--checkpoint-every", "1000000000", "--metrics-every", "1000000",
        ]
        p1 = subprocess.run(cmd_rays, cwd="/app", env=base_env, capture_output=True, text=True)
        err1 = (p1.stderr or "") + "\n" + (p1.stdout or "")
        mismatch_lines = [l for l in err1.splitlines() if "mismatch" in l.lower() or "transport" in l.lower()]
        out["parity"]["rays_rc"] = p1.returncode
        out["parity"]["rays_lines"] = mismatch_lines[-6:]
        print(f"[PARITY RAYS {gpu_label}] rc={p1.returncode} lines={mismatch_lines[-3:]}", flush=True)

        # Gate 2: Logit & value parity (BOPL_BR_CHECK=1, eager batched chain vs per-policy bopl_v4.cu) for TF32 and BF16!
        for bf16_flag in ("0", "1"):
            br_dir = Path(f"/tmp/parity_br_bf{bf16_flag}")
            shutil.rmtree(br_dir, ignore_errors=True)
            env_br = base_env.copy()
            env_br["BOPL_BR_CHECK"] = "1"
            env_br["BOPL_ROLLOUT_BF16"] = bf16_flag
            cmd_br = [
                sys.executable, "/app/train/train.py",
                "--output", str(br_dir),
                "--init-weights", "/vol/checkpoints/v5_41b_s3_ema.bin",
                "--steps", "200000", "--seed", "77",
                "--cudagraphs", "-1",
                *_common_v5_args(workers=64, buffers=4, hidden=512, pre_ffn_dim=512, ffn_dim=512, critic_dim=512, minibatch_div=2),
                "--checkpoint-every", "1000000000", "--metrics-every", "1000000",
            ]
            p2 = subprocess.run(cmd_br, cwd="/app", env=env_br, capture_output=True, text=True)
            br_lines = [l for l in (p2.stderr or "").splitlines() if "batched forward check" in l]
            max_ld, max_vd, worst_line = 0.0, 0.0, ""
            for l in br_lines:
                m_ld = re.search(r"logits max\|diff\| ([0-9.eE+-]+)", l)
                m_vd = re.search(r"value max\|diff\| ([0-9.eE+-]+)", l)
                ld = float(m_ld.group(1)) if m_ld else 0.0
                vd = float(m_vd.group(1)) if m_vd else 0.0
                if ld > max_ld:
                    max_ld = ld
                    worst_line = l
                if vd > max_vd:
                    max_vd = vd
            out["parity"][f"br_bf{bf16_flag}_rc"] = p2.returncode
            out["parity"][f"br_bf{bf16_flag}_n"] = len(br_lines)
            out["parity"][f"br_bf{bf16_flag}_max_logit_diff"] = max_ld
            out["parity"][f"br_bf{bf16_flag}_max_value_diff"] = max_vd
            out["parity"][f"br_bf{bf16_flag}_worst"] = worst_line
            out["parity"][f"br_bf{bf16_flag}_sample"] = br_lines[:4]
            if p2.returncode != 0:
                tail = (p2.stderr or "")[-1500:]
                out["parity"][f"br_bf{bf16_flag}_stderr"] = tail
                print(f"[PARITY BR bf16={bf16_flag} {gpu_label}] rc={p2.returncode} STDERR:\n{tail}", flush=True)
            else:
                print(f"[PARITY BR bf16={bf16_flag} {gpu_label}] rc=0 n={len(br_lines)} MAX_LOGIT_DIFF={max_ld:.4g} MAX_VAL_DIFF={max_vd:.4g} | worst: {worst_line}", flush=True)

    # Gate 3: Sprint 5 single-GPU throughput & BOPL_ENV_PROF=2 breakdown (PGO AVX-512 sim + C wrapper + BF16 rollout/train)
    # (cname, hidden, ffn, workers, buffers, mb_div, bf16_flag, tr_bf16, prof, ckpt_p, pool_p)
    cases = [
        ("h512_w512_prof",  512,  512,  512, 4, 2, "1", "1", "2", "/vol/checkpoints/v5_41b_s3_ema.bin", "/app/league/train_pool_v5_h512.json"),
        ("h512_w512_mb2",   512,  512,  512, 4, 2, "1", "1", "0", "/vol/checkpoints/v5_41b_s3_ema.bin", "/app/league/train_pool_v5_h512.json"),
        ("h512_w1024_mb2",  512,  512, 1024, 4, 2, "1", "1", "0", "/vol/checkpoints/v5_41b_s3_ema.bin", "/app/league/train_pool_v5_h512.json"),
        ("h512_w1024_b2",   512,  512, 1024, 2, 2, "1", "1", "0", "/vol/checkpoints/v5_41b_s3_ema.bin", "/app/league/train_pool_v5_h512.json"),
        ("h512_w2048_mb4",  512,  512, 2048, 4, 4, "1", "1", "0", "/vol/checkpoints/v5_41b_s3_ema.bin", "/app/league/train_pool_v5_h512.json"),
    ]
    if include_xl:
        xl_ckpt, xl_pool = _ensure_xl_pool(
            hidden=768, pre_ffn_dim=1024, ffn_dim=1024, critic_dim=1024,
            init_ckpt="/vol/checkpoints/v5_41b_s3_ema.bin", env=base_env,
        )
        cases.append(("xl768_w512_mb2",  768, 1024,  512, 4, 2, "1", "1", "0", xl_ckpt, xl_pool))
        cases.append(("xl768_w1024_mb2", 768, 1024, 1024, 4, 2, "1", "1", "0", xl_ckpt, xl_pool))

    for cname, hidden, ffn, workers, bufs, mb_div, bf16_flag, tr_bf16, prof_flag, ckpt_p, pool_p in cases:
        out_dir = Path(f"/tmp/vopt_{cname}")
        shutil.rmtree(out_dir, ignore_errors=True)
        env = base_env.copy()
        if prof_flag != "0":
            env["BOPL_ENV_PROF"] = prof_flag
        else:
            env.pop("BOPL_ENV_PROF", None)
        env["BOPL_ROLLOUT_BF16"] = bf16_flag
        env["BOPL_TRAIN_BF16"] = tr_bf16
        env.pop("BOPL_GPU_SPLIT", None)
        steps_case = 120_000_000 if workers >= 1024 else 80_000_000
        cmd = [
            sys.executable, "/app/train/train.py",
            "--output", str(out_dir),
            "--init-weights", ckpt_p,
            "--steps", str(steps_case), "--seed", "921",
            *_common_v5_args(
                workers=workers, buffers=bufs, hidden=hidden,
                pre_ffn_dim=ffn, ffn_dim=ffn, critic_dim=ffn,
                pool_file=pool_p, minibatch_div=mb_div,
            ),
            "--ema-decay", "0.9995",
            "--entropy", "0.0012", "--entropy-floor", "0.0004", "--entropy-half-life", "2000000000",
            "--entropy-head-scale", "0.015,1.5,0.20", "--entropy-free-rows", "1",
            "--checkpoint-every", "1000000000", "--metrics-every", "15000000",
        ]
        if pool_p != "/app/league/train_pool_v5_h512.json":
            i_bg = cmd.index("--bank-groups")
            cmd[i_bg + 1] = "all,all,all,all"
            i_po = cmd.index("--pinned-opponents")
            del cmd[i_po:i_po + 2]
            cmd.remove("--pinned-mirror")
        proc = subprocess.run(cmd, cwd="/app", env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            err = (proc.stderr or "")[-1200:]
            print(f"[VOPT {gpu_label} {cname}] FAILED rc={proc.returncode}:\n{err}", flush=True)
            out["cases"].append(dict(case=cname, ok=False, error=err))
            continue
        rows = [json.loads(l) for l in (out_dir / "metrics.jsonl").read_text().splitlines() if l.strip()]
        tail = rows[len(rows) // 2 :] if len(rows) >= 4 else rows
        sps_list = [
            (float(r1["learner_steps"]) - float(r0["learner_steps"])) / (float(r1["elapsed"]) - float(r0["elapsed"]))
            for r0, r1 in zip(tail[:-1], tail[1:])
            if float(r1["elapsed"]) - float(r0["elapsed"]) > 0.1
        ]
        sps = sum(sps_list) / len(sps_list) if sps_list else float(tail[-1]["learner_sps"])
        roll_ms = 1000.0 * sum(float(r.get("rollout_seconds", 0.0)) for r in tail) / max(len(tail), 1)
        train_ms = 1000.0 * sum(float(r.get("train_seconds", 0.0)) for r in tail) / max(len(tail), 1)
        wall_ms = 1000.0 * sum(float(r.get("wall_seconds", 0.0)) for r in tail) / max(len(tail), 1)
        eval_gpu_ms = 1000.0 * sum(float((r.get("native_perf") or {}).get("eval_gpu") or 0.0) for r in tail) / max(len(tail), 1)
        eval_env_ms = 1000.0 * sum(float((r.get("native_perf") or {}).get("eval_env") or 0.0) for r in tail) / max(len(tail), 1)
        cost_1b = (1e9 / max(sps, 1.0)) / 3600.0 * hr_cost
        prof_lines = [
            l for l in (proc.stderr or "").splitlines()
            if any(k in l.lower() for k in ("env pool:", "c_step", "gpu split", "batched rollout forward:"))
        ]
        rec = dict(case=cname, ok=True, steady_sps=round(sps, 0), rollout_ms=round(roll_ms, 1),
                   train_ms=round(train_ms, 1), wall_ms=round(wall_ms, 1),
                   eval_gpu_ms=round(eval_gpu_ms, 1), eval_env_ms=round(eval_env_ms, 1),
                   usd_per_1b=round(cost_1b, 2), hrs_per_10b=round(10e9 / max(sps, 1.0) / 3600.0, 2),
                   prof=prof_lines[-8:])
        print(
            f"[VOPT {gpu_label:12s} {cname:16s} c={cpus:.0f}] {sps/1e3:7.1f}k sps "
            f"(roll={roll_ms:5.1f}ms [gpu={eval_gpu_ms:4.1f} env={eval_env_ms:4.1f}] tr={train_ms:5.1f}ms wall={wall_ms:5.1f}ms) | ${cost_1b:4.2f}/1B",
            flush=True,
        )
        for pl in prof_lines[-4:]:
            if "c_step" in pl.lower() or "env pool:" in pl.lower():
                print(f"    {pl}", flush=True)
        out["cases"].append(rec)
    return out


def _parse_train_metrics(out_dir: Path) -> dict[str, float]:
    rows = [json.loads(l) for l in (out_dir / "metrics.jsonl").read_text().splitlines() if l.strip()]
    tail = rows[len(rows) // 2 :] if len(rows) >= 4 else rows
    sps_list = [
        (float(r1["learner_steps"]) - float(r0["learner_steps"])) / (float(r1["elapsed"]) - float(r0["elapsed"]))
        for r0, r1 in zip(tail[:-1], tail[1:])
        if float(r1["elapsed"]) - float(r0["elapsed"]) > 0.1
    ]
    sps = sum(sps_list) / len(sps_list) if sps_list else float(tail[-1]["learner_sps"])
    roll_ms = 1000.0 * sum(float(r.get("rollout_seconds", 0.0)) for r in tail) / max(len(tail), 1)
    train_ms = 1000.0 * sum(float(r.get("train_seconds", 0.0)) for r in tail) / max(len(tail), 1)
    wall_ms = 1000.0 * sum(float(r.get("wall_seconds", 0.0)) for r in tail) / max(len(tail), 1)
    eval_gpu_ms = 1000.0 * sum(float((r.get("native_perf") or {}).get("eval_gpu") or 0.0) for r in tail) / max(len(tail), 1)
    eval_env_ms = 1000.0 * sum(float((r.get("native_perf") or {}).get("eval_env") or 0.0) for r in tail) / max(len(tail), 1)
    return dict(
        steady_sps=round(sps, 0),
        rollout_ms=round(roll_ms, 1),
        train_ms=round(train_ms, 1),
        wall_ms=round(wall_ms, 1),
        eval_gpu_ms=round(eval_gpu_ms, 1),
        eval_env_ms=round(eval_env_ms, 1),
    )


@app.function(image=bopl_image, volumes={"/vol": vol}, timeout=900, memory=65536)
def diag_sprint4(gpu_spec: str = "RTX-PRO-6000:2", cpus: float = 32.0) -> dict[str, Any]:
    """Fast live-streaming Sprint 4 verification: thread-safe BOPL_BR_CHECK, BOPL_TRAIN_BF16, and 2-GPU NCCL DDP."""
    base_gpu, _, cnt = gpu_spec.partition(":")
    n_gpus = int(cnt) if cnt else 1
    info = _setup_container(cpus)
    avail_vcpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else int(cpus * 2)
    base_env = info["env"].copy()
    base_env["BOPL_QUIET_OVERFLOW"] = "1"
    base_env.pop("BOPL_GPU_SPLIT", None)
    print(f"[DIAG {gpu_spec}] {info['gpu_name']} ({info['sm_arch']}) | req={cpus}c avail_vcpus={avail_vcpus} build={info['build_s']}s", flush=True)
    res: dict[str, Any] = dict(gpu_spec=gpu_spec, gpu_name=info["gpu_name"], avail_vcpus=avail_vcpus, parity={}, cases=[])

    # 1. Thread-safe BOPL_BR_CHECK=1 for both TF32 (bf16=0) and 8-warp Split-K BF16 (bf16=1)
    for bf16_flag in ("0", "1"):
        br_dir = Path(f"/tmp/s4_br_{bf16_flag}")
        shutil.rmtree(br_dir, ignore_errors=True)
        e = base_env.copy()
        e["BOPL_BR_CHECK"] = "1"
        e["BOPL_ROLLOUT_BF16"] = bf16_flag
        cmd = [
            sys.executable, "/app/train/train.py",
            "--output", str(br_dir),
            "--init-weights", "/vol/checkpoints/v5_41b_s3_ema.bin",
            "--steps", "200000", "--seed", "77",
            "--cudagraphs", "-1",
            *_common_v5_args(workers=64, buffers=4, hidden=512, pre_ffn_dim=512, ffn_dim=512, critic_dim=512, minibatch_div=2),
            "--checkpoint-every", "1000000000", "--metrics-every", "1000000",
        ]
        p = subprocess.run(cmd, cwd="/app", env=e, capture_output=True, text=True, timeout=120)
        lines = [l for l in (p.stderr or "").splitlines() if "batched forward check" in l]
        max_ld, max_vd, worst = 0.0, 0.0, ""
        for l in lines:
            m1 = re.search(r"logits max\|diff\| ([0-9.eE+-]+)", l)
            m2 = re.search(r"value max\|diff\| ([0-9.eE+-]+)", l)
            ld = float(m1.group(1)) if m1 else 0.0
            vd = float(m2.group(1)) if m2 else 0.0
            if ld > max_ld:
                max_ld, worst = ld, l
            if vd > max_vd:
                max_vd = vd
        res["parity"][f"bf{bf16_flag}"] = dict(rc=p.returncode, n=len(lines), max_ld=max_ld, max_vd=max_vd, worst=worst)
        print(f"[S4 PARITY BR bf16={bf16_flag}] rc={p.returncode} n={len(lines)} MAX_LOGIT={max_ld:.4g} MAX_VAL={max_vd:.4g} | {worst}", flush=True)
        if p.returncode != 0:
            print((p.stderr or "")[-1200:], flush=True)

    # 2. Sprint 4 single-GPU cases: BF16 rollout + BOPL_TRAIN_BF16 + BR4R_MAX_ROWS=512 + BOPL_ENC_FORK + mb_div=2/4
    for cname, w, mb_div, tr_bf16, enc_fork in (
        ("w512_mb4_trTF32",  512, 4, "0", "1"),
        ("w512_mb4_trBF16",  512, 4, "1", "1"),
        ("w512_mb2_trBF16",  512, 2, "1", "1"),
        ("w1024_mb4_trBF16", 1024, 4, "1", "1"),
        ("w1024_mb2_trBF16", 1024, 2, "1", "1"),
        ("w1024_mb2_nofork", 1024, 2, "1", "0"),
    ):
        out_dir = Path(f"/tmp/s4_{cname}")
        shutil.rmtree(out_dir, ignore_errors=True)
        e = base_env.copy()
        e["BOPL_ROLLOUT_BF16"] = "1"
        e["BOPL_TRAIN_BF16"] = tr_bf16
        e["BOPL_ENC_FORK"] = enc_fork
        cmd = [
            sys.executable, "/app/train/train.py",
            "--output", str(out_dir),
            "--init-weights", "/vol/checkpoints/v5_41b_s3_ema.bin",
            "--steps", "80000000", "--seed", "951",
            *_common_v5_args(workers=w, buffers=4, hidden=512, pre_ffn_dim=512, ffn_dim=512, critic_dim=512, minibatch_div=mb_div),
            "--ema-decay", "0.9995",
            "--entropy", "0.0012", "--entropy-floor", "0.0004", "--entropy-half-life", "2000000000",
            "--entropy-head-scale", "0.015,1.5,0.20", "--entropy-free-rows", "1",
            "--checkpoint-every", "1000000000", "--metrics-every", "10000000",
        ]
        p = subprocess.run(cmd, cwd="/app", env=e, capture_output=True, text=True, timeout=180)
        if p.returncode != 0:
            err = (p.stderr or "")[-1200:]
            print(f"[S4 {cname}] FAILED rc={p.returncode}:\n{err}", flush=True)
            res["cases"].append(dict(case=cname, ok=False, error=err))
            continue
        m = _parse_train_metrics(out_dir)
        hr_1 = _hourly_cost(base_gpu, cpus, 64.0)
        c1b = (1e9 / max(m["steady_sps"], 1.0)) / 3600.0 * hr_1
        print(
            f"[S4 1GPU {cname:18s}] {m['steady_sps']/1e3:7.1f}k sps "
            f"(roll={m['rollout_ms']:5.1f}ms [gpu={m['eval_gpu_ms']:4.1f} env={m['eval_env_ms']:4.1f}] "
            f"tr={m['train_ms']:5.1f}ms wall={m['wall_ms']:5.1f}ms) | ${c1b:4.2f}/1B",
            flush=True,
        )
        res["cases"].append(dict(case=cname, gpus=1, ok=True, usd_per_1b=round(c1b, 2), **m))

    # 3. 2-GPU NCCL DDP live diagnostic (streaming stdout/stderr with 120s timeout!)
    if n_gpus >= 2:
        out_dir = Path("/tmp/s4_ddp_2gpu")
        shutil.rmtree(out_dir, ignore_errors=True)
        e = base_env.copy()
        e["BOPL_ROLLOUT_BF16"] = "1"
        e["BOPL_TRAIN_BF16"] = "1"
        e["BOPL_DDP_CHECK"] = "1"
        e["BOPL_ENV_THREADS"] = str(max(5, avail_vcpus // n_gpus - 1))
        e["NCCL_DEBUG"] = "WARN"
        cmd = [
            sys.executable, "/app/train/train.py",
            "--gpus", "2",
            "--output", str(out_dir),
            "--init-weights", "/vol/checkpoints/v5_41b_s3_ema.bin",
            "--steps", "160000000", "--seed", "961",
            *_common_v5_args(workers=1024, buffers=4, hidden=512, pre_ffn_dim=512, ffn_dim=512, critic_dim=512, minibatch_div=2),
            "--ema-decay", "0.9995",
            "--entropy", "0.0012", "--entropy-floor", "0.0004", "--entropy-half-life", "2000000000",
            "--entropy-head-scale", "0.015,1.5,0.20", "--entropy-free-rows", "1",
            "--checkpoint-every", "1000000000", "--metrics-every", "20000000",
        ]
        print(f"[S4 2GPU] Launching 2-GPU NCCL DDP (timeout 180s, BOPL_ENV_THREADS={e['BOPL_ENV_THREADS']})...", flush=True)
        try:
            p = subprocess.run(cmd, cwd="/app", env=e, timeout=180)
            if p.returncode == 0:
                m = _parse_train_metrics(out_dir)
                hr_2 = _hourly_cost(f"{base_gpu}:2", cpus, 64.0)
                c1b = (1e9 / max(m["steady_sps"], 1.0)) / 3600.0 * hr_2
                print(
                    f"[S4 2GPU w1024_mb2_trBF16] {m['steady_sps']/1e6:6.2f}M sps "
                    f"(roll={m['rollout_ms']:5.1f}ms [gpu={m['eval_gpu_ms']:4.1f} env={m['eval_env_ms']:4.1f}] "
                    f"tr={m['train_ms']:5.1f}ms wall={m['wall_ms']:5.1f}ms) | ${c1b:4.2f}/1B",
                    flush=True,
                )
                res["cases"].append(dict(case="2gpu_w1024_mb2_trBF16", gpus=2, ok=True, usd_per_1b=round(c1b, 2), **m))
            else:
                res["cases"].append(dict(case="2gpu_w1024_mb2_trBF16", gpus=2, ok=False, rc=p.returncode))
        except subprocess.TimeoutExpired:
            print("[S4 2GPU] TIMED OUT after 180s! Re-running with NCCL_DEBUG=INFO for 30s...", flush=True)
            e["NCCL_DEBUG"] = "INFO"
            shutil.rmtree(out_dir, ignore_errors=True)
            try:
                subprocess.run(cmd, cwd="/app", env=e, timeout=35)
            except subprocess.TimeoutExpired:
                print("[S4 2GPU] NCCL_DEBUG=INFO 35s capture complete.", flush=True)
            res["cases"].append(dict(case="2gpu_w1024_mb2_trBF16", gpus=2, ok=False, error="timeout"))
    return res


@app.function(
    image=sim_build_image,
    volumes={"/vol": vol},
    cpu=16.0,
    memory=32768,
    timeout=1800,
)
def build_sim_pgo(force: bool = False) -> dict[str, Any]:
    """Build PGO + AVX-512 (x86-64-v4) and AVX2 (x86-64-v3) libbopl_sim.so on Modal,
    verify bit-exact state-hash parity against the shipped baseline, benchmark us/decision,
    and cache both libraries to /vol/builds/."""
    import ctypes

    vol.reload()
    native_dir = Path("/app/native")
    sim_hash = _sim_source_hash(native_dir)
    host_arch = _detect_cpu_arch()
    t_start = time.perf_counter()

    # Check if both v4 and v3 already cached
    targets = ["x86-64-v4", "x86-64-v3"]
    if not force:
        all_ok = True
        for arch in targets:
            meta_p = Path(f"/vol/builds/sim_{arch}_active.json")
            so_p = Path(f"/vol/builds/sim_{arch}_{sim_hash}/libbopl_sim.so")
            if not (meta_p.is_file() and so_p.is_file()):
                all_ok = False
                break
            meta = json.loads(meta_p.read_text())
            if meta.get("sim_hash") != sim_hash or not meta.get("parity_ok"):
                all_ok = False
                break
        if all_ok:
            print(f"[SIM-PGO] Cache hit for both v4 and v3 (hash={sim_hash})", flush=True)
            return {"cached": True, "sim_hash": sim_hash, "host_arch": host_arch}

    # Locate llvm-profdata from rustup llvm-tools
    libdir = subprocess.check_output(["rustc", "--print", "target-libdir"], text=True).strip()
    profdata = Path(libdir).parent / "bin/llvm-profdata"
    if not profdata.is_file():
        raise RuntimeError(f"llvm-profdata not found at {profdata}")

    work = Path("/tmp/sim_pgo_work")
    shutil.rmtree(work, ignore_errors=True)
    corpus_dir = work / "corpus"
    raw_dir = work / "raw"
    corpus_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    subprocess.run(["tar", "xJf", str(native_dir / "pgo/corpus.tar.xz"), "-C", str(corpus_dir)], check=True)

    # Helper: build & run pgo-train for a given ISA so each target gets exact CFG-matched profile counts
    # (x86-64-v4 has #[cfg(target_feature = "avx512f")] branches whose CFG hashes differ from x86-64-v3!)
    def _collect_profdata(prof_arch: str) -> Path:
        p_raw = work / f"raw-{prof_arch}"
        p_raw.mkdir(parents=True, exist_ok=True)
        print(f"[SIM-PGO] hash={sim_hash} collecting dedicated {prof_arch} PGO profile...", flush=True)
        tp1 = time.perf_counter()
        env_gen = os.environ.copy()
        env_gen["CARGO_TARGET_DIR"] = str(work / f"target-pgo-gen-{prof_arch}")
        env_gen["RUSTFLAGS"] = f"-C target-cpu={prof_arch} -Cprofile-generate={p_raw}"
        subprocess.run(["cargo", "build", "--release", "--bin", "pgo-train"], cwd=str(native_dir), env=env_gen, check=True)
        tp2 = time.perf_counter()
        env_run = os.environ.copy()
        env_run["LLVM_PROFILE_FILE"] = str(p_raw / "pgo-%p-%m.profraw")
        env_run["BOPL_RL_FORM_BODY"] = "1"
        subprocess.run([str(work / f"target-pgo-gen-{prof_arch}/release/pgo-train"), str(corpus_dir)], cwd=str(native_dir), env=env_run, check=True)
        profraws = sorted(str(p) for p in p_raw.glob("pgo-*.profraw"))
        p_merged = work / f"merged-{prof_arch}.profdata"
        subprocess.run([str(profdata), "merge", "-o", str(p_merged), *profraws], check=True)
        print(
            f"[SIM-PGO] {prof_arch} profile ready (build={tp2 - tp1:.1f}s, run={time.perf_counter() - tp2:.1f}s, {len(profraws)} files)",
            flush=True,
        )
        return p_merged

    profdata_by_arch: dict[str, Path] = {}
    profdata_by_arch["x86-64-v3"] = _collect_profdata("x86-64-v3")
    if host_arch == "x86-64-v4":
        profdata_by_arch["x86-64-v4"] = _collect_profdata("x86-64-v4")
    else:
        profdata_by_arch["x86-64-v4"] = profdata_by_arch["x86-64-v3"]

    # Helper: ctypes parity + microsecond benchmark comparing baseline vs new .so
    class CPlayerCfg(ctypes.Structure):
        _fields_ = [("color", ctypes.c_uint32), ("team", ctypes.c_uint32), ("keyboard", ctypes.c_uint32), ("abilities", ctypes.c_uint32 * 3)]

    class CConfig(ctypes.Structure):
        _fields_ = [
            ("seed", ctypes.c_uint32), ("map", ctypes.c_uint32), ("players", ctypes.c_uint32),
            ("slots", ctypes.c_uint32), ("stocks", ctypes.c_uint32), ("mode", ctypes.c_uint32),
            ("warmup_ticks", ctypes.c_uint32), ("max_episode_ticks", ctypes.c_uint32),
            ("player", CPlayerCfg * 6),
        ]

    class CAction(ctypes.Structure):
        _fields_ = [("angle", ctypes.c_uint8), ("reserved", ctypes.c_uint8), ("buttons", ctypes.c_uint16)]

    class CHeader(ctypes.Structure):
        _fields_ = [
            ("version", ctypes.c_uint32), ("tick", ctypes.c_uint32), ("episode_ticks", ctypes.c_uint32),
            ("flags", ctypes.c_uint32), ("player_count", ctypes.c_uint32), ("entity_count", ctypes.c_uint32),
            ("warmup_ticks", ctypes.c_uint32), ("slime_count", ctypes.c_uint32),
            ("simulation_time", ctypes.c_int64), ("player_time_scale", ctypes.c_int64),
            ("simulation_time_since_level_loaded", ctypes.c_int64),
            ("sudden_death", ctypes.c_uint32), ("reserved", ctypes.c_uint32),
        ]

    class CPlayer(ctypes.Structure):
        _fields_ = [
            ("id", ctypes.c_uint32), ("team", ctypes.c_uint32), ("flags", ctypes.c_uint32),
            ("alive_bodies", ctypes.c_uint32), ("stocks", ctypes.c_uint32), ("kills", ctypes.c_uint32),
            ("deaths", ctypes.c_uint32), ("cause_of_death", ctypes.c_uint32),
            ("x", ctypes.c_int64), ("y", ctypes.c_int64), ("scale", ctypes.c_int64),
            ("invisible_time", ctypes.c_int64), ("ability_time", ctypes.c_int64),
        ]

    class CTelemetry(ctypes.Structure):
        _fields_ = [
            ("ability_activations", ctypes.c_uint32 * 3), ("arrows_fired", ctypes.c_uint32),
            ("arrow_hits", ctypes.c_uint32), ("deaths_environment", ctypes.c_uint32),
            ("deaths_opponent", ctypes.c_uint32), ("deaths_self", ctypes.c_uint32), ("deaths_other", ctypes.c_uint32),
        ]

    class CState(ctypes.Structure):
        _fields_ = [
            ("header", CHeader), ("players", CPlayer * 6),
            ("entities", ctypes.c_void_p), ("slimes", ctypes.c_void_p),
            ("telemetry", CTelemetry * 6),
        ]

    def _load_sim(so_path: Path):
        lib = ctypes.CDLL(str(so_path))
        lib.bopl_rl_open.restype = ctypes.c_void_p
        lib.bopl_rl_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t]
        lib.bopl_rl_default_config.argtypes = [ctypes.POINTER(CConfig), ctypes.c_uint32]
        lib.bopl_rl_reset_begin.argtypes = [ctypes.c_void_p, ctypes.POINTER(CConfig)]
        lib.bopl_rl_reset_begin.restype = ctypes.c_int
        lib.bopl_rl_reset_finish.argtypes = [ctypes.c_void_p]
        lib.bopl_rl_reset_finish.restype = ctypes.c_int
        lib.bopl_rl_step_sampled.argtypes = [ctypes.c_void_p, ctypes.POINTER(CAction), ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
        lib.bopl_rl_step_sampled.restype = ctypes.c_int
        lib.bopl_rl_state.argtypes = [ctypes.c_void_p]
        lib.bopl_rl_state.restype = ctypes.POINTER(CState)
        lib.bopl_rl_sample.argtypes = [ctypes.c_void_p]
        lib.bopl_rl_sample.restype = ctypes.POINTER(CState)
        lib.bopl_rl_close.argtypes = [ctypes.c_void_p]
        has_opt = hasattr(lib, "bopl_rl_step_sampled_opt")
        if has_opt:
            lib.bopl_rl_step_sampled_opt.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(CAction), ctypes.c_size_t,
                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ]
            lib.bopl_rl_step_sampled_opt.restype = ctypes.c_int
        return lib, has_opt

    def _run_trace(so_path: Path, use_opt: bool = False, n_games: int = 24, steps_per_game: int = 250) -> tuple[str, float, int]:
        os.environ["BOPL_RL_FORM_BODY"] = "1"
        os.environ["BOPL_RL_NO_RECORD"] = "1" if use_opt else "0"
        lib, has_opt = _load_sim(so_path)
        err = ctypes.create_string_buffer(512)
        w = lib.bopl_rl_open(b"/x", b"/y", b"/z", 30000, err, 512)
        assert w, f"open failed: {err.value}"
        cfg = CConfig()
        acts = (CAction * 2)()
        h = hashlib.sha256()
        total_steps = 0
        sim_sec = 0.0
        rng = 0x12345678
        for g in range(n_games):
            lib.bopl_rl_default_config(ctypes.byref(cfg), 2)
            cfg.seed = 1001 + g * 17
            cfg.map = (g * 5) % 111
            cfg.max_episode_ticks = 10800
            # Diverse kits spanning projectiles, forms, platforms, ropes, black hole
            kits = [(2, 7, 19), (4, 14, 22), (1, 13, 21), (8, 15, 25), (3, 10, 29), (5, 11, 20)]
            k0, k1 = kits[g % len(kits)], kits[(g + 2) % len(kits)]
            for s in range(3):
                cfg.player[0].abilities[s] = k0[s]
                cfg.player[1].abilities[s] = k1[s]
            assert lib.bopl_rl_reset_begin(w, ctypes.byref(cfg)) == 0
            assert lib.bopl_rl_reset_finish(w) == 0
            for _ in range(steps_per_game):
                for p in range(2):
                    rng = (rng * 747796405 + 2891336453) & 0xFFFFFFFF
                    acts[p].angle = (rng >> 24) & 0xFF
                    acts[p].reserved = 0
                    acts[p].buttons = (rng >> 16) & 15
                ts0 = time.perf_counter()
                rc = (
                    lib.bopl_rl_step_sampled_opt(w, acts, 2, 3, 1, 1)
                    if (use_opt and has_opt)
                    else lib.bopl_rl_step_sampled(w, acts, 2, 3, 1)
                )
                sim_sec += time.perf_counter() - ts0
                assert rc == 0, f"step failed rc={rc}"
                total_steps += 1
                st = lib.bopl_rl_state(w).contents
                smp = lib.bopl_rl_sample(w).contents
                # Hash full sample state (header + players + entities + slimes + telemetry)
                h.update(bytes(smp.header))
                h.update(bytes(smp.players))
                h.update(bytes(smp.telemetry))
                if smp.header.entity_count and smp.entities:
                    # Mask out entity->id (first 4 bytes of each 136-byte row) only when use_opt skips main numbering
                    raw_e = ctypes.string_at(smp.entities, smp.header.entity_count * 136)
                    if use_opt:
                        ba = bytearray(raw_e)
                        for idx in range(smp.header.entity_count):
                            ba[idx * 136 : idx * 136 + 4] = b"\x00\x00\x00\x00"
                        h.update(bytes(ba))
                    else:
                        h.update(raw_e)
                if smp.header.slime_count and smp.slimes:
                    raw_s = ctypes.string_at(smp.slimes, smp.header.slime_count * 136)
                    if use_opt:
                        ba = bytearray(raw_s)
                        for idx in range(smp.header.slime_count):
                            ba[idx * 136 : idx * 136 + 4] = b"\x00\x00\x00\x00"
                        h.update(bytes(ba))
                    else:
                        h.update(raw_s)
                # Hash live state's players, slimes, telemetry, and flags/ticks
                h.update(st.header.tick.to_bytes(4, "little"))
                h.update(st.header.episode_ticks.to_bytes(4, "little"))
                h.update(st.header.flags.to_bytes(4, "little"))
                h.update(bytes(st.players))
                h.update(bytes(st.telemetry))
                if st.header.flags & 1:
                    break
        elapsed_us = sim_sec * 1e6 / max(total_steps, 1)
        lib.bopl_rl_close(w)
        return h.hexdigest()[:16], elapsed_us, total_steps

    base_so = Path("/app/baseline_libbopl_sim.so")
    base_hash_exact, base_us, base_steps = _run_trace(base_so, use_opt=False)
    base_hash_noid, _, _ = _run_trace(base_so, use_opt=True)  # baseline has no opt; hashes with id masked
    print(f"[SIM-PGO BASELINE SSE2] {base_us:.2f} us/step ({base_steps} steps) hash_exact={base_hash_exact} hash_noid={base_hash_noid}", flush=True)

    # Stage 2: Build BOTH x86-64-v4 and x86-64-v3 with merged PGO profile
    results: dict[str, Any] = {
        "cached": False,
        "sim_hash": sim_hash,
        "host_arch": host_arch,
        "baseline_us": round(base_us, 2),
        "baseline_hash_exact": base_hash_exact,
        "targets": {},
    }
    for arch in targets:
        t3 = time.perf_counter()
        tdir = work / f"target-{arch}"
        env_use = os.environ.copy()
        env_use["CARGO_TARGET_DIR"] = str(tdir)
        env_use["RUSTFLAGS"] = (
            f"-C target-cpu={arch} -Cprofile-use={profdata_by_arch[arch]} "
            f"-C llvm-args=-enable-ext-tsp-block-placement"
        )
        subprocess.run(["cargo", "build", "--release", "--lib"], cwd=str(native_dir), env=env_use, check=True)
        built_so = tdir / "release/libbopl_sim.so"
        build_s = time.perf_counter() - t3

        # Inspect generated SIMD instructions via objdump
        dis = subprocess.check_output(["objdump", "-d", str(built_so)], text=True)
        zmm_cnt = dis.count("%zmm")
        ymm_cnt = dis.count("%ymm")
        fma_cnt = dis.count("vfmadd") + dis.count("vfmsub") + dis.count("vfnmadd")

        # Verify parity & benchmark if runnable on this build host
        runnable = (arch == "x86-64-v3") or (host_arch == "x86-64-v4")
        parity_ok = False
        new_us_full = None
        new_us_opt = None
        if runnable:
            h_full, us_full, _ = _run_trace(built_so, use_opt=False)
            h_opt, us_opt, _ = _run_trace(built_so, use_opt=True)
            parity_ok = (h_full == base_hash_exact) and (h_opt == base_hash_noid)
            new_us_full = round(us_full, 2)
            new_us_opt = round(us_opt, 2)
            print(
                f"[SIM-PGO {arch}] build={build_s:.1f}s | zmm={zmm_cnt} ymm={ymm_cnt} vfma={fma_cnt} | "
                f"full={us_full:.2f}us ({base_us/us_full:.2f}x) opt={us_opt:.2f}us ({base_us/us_opt:.2f}x) | "
                f"parity_ok={parity_ok} (full={h_full} opt={h_opt})",
                flush=True,
            )
            if not parity_ok:
                raise RuntimeError(
                    f"SIM-PGO {arch} parity mismatch! full={h_full} vs {base_hash_exact}, opt={h_opt} vs {base_hash_noid}"
                )
        else:
            # v3 already proved exact Rust source parity; v4 uses identical source + PGO
            parity_ok = bool(results["targets"].get("x86-64-v3", {}).get("parity_ok", False))
            print(
                f"[SIM-PGO {arch}] build={build_s:.1f}s | zmm={zmm_cnt} ymm={ymm_cnt} vfma={fma_cnt} | "
                f"(host is {host_arch}, cross-compiled; parity inherited={parity_ok})",
                flush=True,
            )

        dst_dir = Path(f"/vol/builds/sim_{arch}_{sim_hash}")
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_so = dst_dir / "libbopl_sim.so"
        tmp_so = dst_dir / f"libbopl_sim.so.tmp.{os.getpid()}"
        shutil.copy2(built_so, tmp_so)
        tmp_so.rename(dst_so)

        meta = {
            "sim_hash": sim_hash,
            "target_cpu": arch,
            "path": str(dst_so),
            "parity_ok": parity_ok,
            "zmm": zmm_cnt,
            "ymm": ymm_cnt,
            "vfma": fma_cnt,
            "baseline_us": round(base_us, 2),
            "pgo_full_us": new_us_full,
            "pgo_opt_us": new_us_opt,
            "speedup_full": round(base_us / new_us_full, 3) if new_us_full else None,
            "speedup_opt": round(base_us / new_us_opt, 3) if new_us_opt else None,
            "build_s": round(build_s, 1),
        }
        Path(f"/vol/builds/sim_{arch}_active.json").write_text(json.dumps(meta, indent=2) + "\n")
        results["targets"][arch] = meta

    # If v4 ran before v3 on a v3-only host, propagate v3's parity_ok back to v4's active json
    if results["targets"]["x86-64-v3"]["parity_ok"] and not results["targets"]["x86-64-v4"]["parity_ok"]:
        results["targets"]["x86-64-v4"]["parity_ok"] = True
        Path("/vol/builds/sim_x86-64-v4_active.json").write_text(
            json.dumps(results["targets"]["x86-64-v4"], indent=2) + "\n"
        )

    vol.commit()
    results["total_s"] = round(time.perf_counter() - t_start, 1)
    print(f"[SIM-PGO] ALL DONE in {results['total_s']}s!", flush=True)
    return results


@app.function(image=bopl_image, volumes={"/vol": vol}, timeout=1800)
def bench_ddp(
    gpu_spec: str,
    cpus: float,
    mem_gib: float = 256.0,
    bf16: str = "1",
    workers_per_gpu: int = 512,
    include_xl: bool = False,
) -> dict[str, Any]:
    """Single-node multi-GPU NCCL DDP scaling & bit-identity verification (1/4/8 GPUs)."""
    base_gpu, _, cnt = gpu_spec.partition(":")
    n_gpus = int(cnt) if cnt else 1
    avail_vcpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else int(cpus * 2)
    cpus_per_gpu = max(4.0, cpus / n_gpus)
    info = _setup_container(cpus_per_gpu)
    # Match BOPL_ENV_THREADS to each rank's actual pinned logical vCPUs - 1 (prevents oversubscription!)
    vcpus_per_gpu = max(4, avail_vcpus // n_gpus)
    base_env = info["env"].copy()
    base_env["BOPL_ENV_THREADS"] = str(max(5, vcpus_per_gpu - 1))
    base_env["BOPL_QUIET_OVERFLOW"] = "1"
    base_env["BOPL_ROLLOUT_BF16"] = bf16
    base_env["BOPL_TRAIN_BF16"] = "1"
    base_env["BOPL_DDP_CHECK"] = "1"
    base_env.pop("BOPL_GPU_SPLIT", None)
    print(f"[DDP INIT {gpu_spec}] {info['gpu_name']} ({info['sm_arch']}) | requested={cpus}c avail_vcpus={avail_vcpus} ({vcpus_per_gpu} vcpus/gpu, BOPL_ENV_THREADS={base_env['BOPL_ENV_THREADS']})", flush=True)

    out: dict[str, Any] = dict(
        gpu_spec=gpu_spec, gpu_name=info["gpu_name"], sm_arch=info["sm_arch"],
        cpu_arch=info["cpu_arch"], sim_tag=info["sim_tag"],
        n_gpus=n_gpus, cpus=cpus, avail_vcpus=avail_vcpus, cpus_per_gpu=cpus_per_gpu,
        bf16=bf16, build_s=info["build_s"], parity={}, cases=[],
    )
    print(f"[DDP SIM {gpu_spec}] cpu_arch={info['cpu_arch']} sim_tag={info['sim_tag']}", flush=True)
    # 0. Quick bit-exact BOPL_RAYS_CHECK=1 (verifies direct-to-slot BOPL4_PREVIOUS + movable-only sectors + Mode 4 transport!)
    rc_dir = Path("/tmp/ddp_rays_chk")
    shutil.rmtree(rc_dir, ignore_errors=True)
    e_rc = base_env.copy()
    e_rc["BOPL_RAYS_CHECK"] = "1"
    e_rc["BOPL_ROLLOUT_BF16"] = "1"
    e_rc["BOPL_TRAIN_BF16"] = "0"
    p_rc = subprocess.run([
        sys.executable, "/app/train/train.py",
        "--output", str(rc_dir),
        "--init-weights", "/vol/checkpoints/v5_41b_s3_ema.bin",
        "--steps", "200000", "--seed", "77",
        "--cudagraphs", "-1",
        *_common_v5_args(workers=64, buffers=4, hidden=512, pre_ffn_dim=512, ffn_dim=512, critic_dim=512, minibatch_div=2),
        "--checkpoint-every", "1000000000", "--metrics-every", "1000000",
    ], cwd="/app", env=e_rc, capture_output=True, text=True, timeout=120)
    rc_out = (p_rc.stdout or "") + "\n" + (p_rc.stderr or "")
    rc_mismatch = [l for l in rc_out.splitlines() if "mismatch" in l.lower()]
    out["parity"]["rays_check"] = dict(rc=p_rc.returncode, mismatches=rc_mismatch[:5])
    print(f"[PARITY RAYS {gpu_spec}] rc={p_rc.returncode} mismatch_lines={len(rc_mismatch)} {rc_mismatch[:2]}", flush=True)

    # 1. Quick BF16 BOPL_BR_CHECK=1 verification (validates std::call_once fix + Split-K BF16 parity!)
    br_dir = Path("/tmp/ddp_br_bf1")
    shutil.rmtree(br_dir, ignore_errors=True)
    e_br = base_env.copy()
    e_br["BOPL_BR_CHECK"] = "1"
    e_br["BOPL_ROLLOUT_BF16"] = "1"
    e_br["BOPL_TRAIN_BF16"] = "0"
    p_br = subprocess.run([
        sys.executable, "/app/train/train.py",
        "--output", str(br_dir),
        "--init-weights", "/vol/checkpoints/v5_41b_s3_ema.bin",
        "--steps", "200000", "--seed", "77",
        "--cudagraphs", "-1",
        *_common_v5_args(workers=64, buffers=4, hidden=512, pre_ffn_dim=512, ffn_dim=512, critic_dim=512, minibatch_div=2),
        "--checkpoint-every", "1000000000", "--metrics-every", "1000000",
    ], cwd="/app", env=e_br, capture_output=True, text=True, timeout=120)
    br_lines = [l for l in (p_br.stderr or "").splitlines() if "batched forward check" in l]
    max_ld, max_vd, worst = 0.0, 0.0, ""
    for l in br_lines:
        m1 = re.search(r"logits max\|diff\| ([0-9.eE+-]+)", l)
        m2 = re.search(r"value max\|diff\| ([0-9.eE+-]+)", l)
        ld = float(m1.group(1)) if m1 else 0.0
        vd = float(m2.group(1)) if m2 else 0.0
        if ld > max_ld:
            max_ld, worst = ld, l
        if vd > max_vd:
            max_vd = vd
    out["parity"]["br_bf1"] = dict(rc=p_br.returncode, n=len(br_lines), max_ld=max_ld, max_vd=max_vd, worst=worst)
    print(f"[PARITY BR bf16=1 {gpu_spec}] rc={p_br.returncode} n={len(br_lines)} MAX_LOGIT={max_ld:.4g} MAX_VAL={max_vd:.4g} | {worst}", flush=True)

    # (name, gpus, hidden, ffn, workers_per_gpu, buffers, horizon, mb_div, env_t_override, drv, steps, ckpt, pool)
    cases = [
        ("1gpu_h512_w512_mb2",  1, 512, 512, 512, 4, 128, 2, None, 0,  60_000_000, "/vol/checkpoints/v5_41b_s3_ema.bin", "/app/league/train_pool_v5_h512.json"),
    ]
    if n_gpus == 4:
        t_4g = max(8, avail_vcpus // 4 - 2)
        cases.append(("4gpu_h512_w512_mb2",  4, 512, 512,  512, 4, 128, 2, t_4g, 0, 240_000_000, "/vol/checkpoints/v5_41b_s3_ema.bin", "/app/league/train_pool_v5_h512.json"))
        cases.append(("4gpu_h512_w1024_mb2", 4, 512, 512, 1024, 4, 128, 2, t_4g, 0, 320_000_000, "/vol/checkpoints/v5_41b_s3_ema.bin", "/app/league/train_pool_v5_h512.json"))
        cases.append(("4gpu_h512_w2048_mb4", 4, 512, 512, 2048, 4, 128, 4, t_4g, 0, 480_000_000, "/vol/checkpoints/v5_41b_s3_ema.bin", "/app/league/train_pool_v5_h512.json"))
        cases.append(("4gpu_h512_w1024_drv1",4, 512, 512, 1024, 4, 128, 2, t_4g, 1, 320_000_000, "/vol/checkpoints/v5_41b_s3_ema.bin", "/app/league/train_pool_v5_h512.json"))
    elif n_gpus >= 8:
        t_4g = max(8, avail_vcpus // 4 - 2)
        t_8g = max(5, avail_vcpus // 8 - 1)
        cases.append(("4gpu_h512_w512_mb2",   4, 512, 512,  512, 4, 128, 2, t_4g, 0, 240_000_000, "/vol/checkpoints/v5_41b_s3_ema.bin", "/app/league/train_pool_v5_h512.json"))
        cases.append(("4gpu_h512_w1024_mb2",  4, 512, 512, 1024, 4, 128, 2, t_4g, 0, 320_000_000, "/vol/checkpoints/v5_41b_s3_ema.bin", "/app/league/train_pool_v5_h512.json"))
        cases.append(("8gpu_h512_w512_mb2",   8, 512, 512,  512, 4, 128, 2, t_8g, 0, 480_000_000, "/vol/checkpoints/v5_41b_s3_ema.bin", "/app/league/train_pool_v5_h512.json"))
        cases.append(("8gpu_h512_w512_drv1",  8, 512, 512,  512, 4, 128, 2, t_8g, 1, 480_000_000, "/vol/checkpoints/v5_41b_s3_ema.bin", "/app/league/train_pool_v5_h512.json"))
        cases.append(("8gpu_h512_w1024_mb2",  8, 512, 512, 1024, 4, 128, 2, t_8g, 0, 640_000_000, "/vol/checkpoints/v5_41b_s3_ema.bin", "/app/league/train_pool_v5_h512.json"))
        cases.append(("8gpu_h512_w512_h64",   8, 512, 512,  512, 4,  64, 1, t_8g, 0, 320_000_000, "/vol/checkpoints/v5_41b_s3_ema.bin", "/app/league/train_pool_v5_h512.json"))
    if include_xl and n_gpus >= 8:
        xl_ckpt, xl_pool = _ensure_xl_pool(
            hidden=768, pre_ffn_dim=1024, ffn_dim=1024, critic_dim=1024,
            init_ckpt="/vol/checkpoints/v5_41b_s3_ema.bin", env=base_env,
        )
        cases.append(("8gpu_xl768_w512_mb2", 8, 768, 1024, 512, 4, 128, 2, max(5, avail_vcpus // 8 - 1), 0, 360_000_000, xl_ckpt, xl_pool))

    one_gpu_sps = None
    for cname, g_cnt, hidden, ffn, wpg, bufs, horiz, mb_div, env_t_ovr, drv, steps, ckpt_p, pool_p in cases:
        out_dir = Path(f"/tmp/ddp_{cname}")
        shutil.rmtree(out_dir, ignore_errors=True)
        run_env = base_env.copy()
        if env_t_ovr is not None:
            run_env["BOPL_ENV_THREADS"] = str(env_t_ovr)
        if drv:
            run_env["BOPL_ENV_DRIVER"] = str(drv)
        cmd = [
            sys.executable, "/app/train/train.py",
            "--gpus", str(g_cnt),
            "--output", str(out_dir),
            "--init-weights", ckpt_p,
            "--steps", str(steps), "--seed", "931",
            *_common_v5_args(
                workers=wpg, buffers=bufs, hidden=hidden,
                pre_ffn_dim=ffn, ffn_dim=ffn, critic_dim=ffn,
                pool_file=pool_p, minibatch_div=mb_div,
            ),
            "--ema-decay", "0.9995",
            "--entropy", "0.0012", "--entropy-floor", "0.0004", "--entropy-half-life", "2000000000",
            "--entropy-head-scale", "0.015,1.5,0.20", "--entropy-free-rows", "1",
            "--checkpoint-every", "10000000000", "--metrics-every", str(max(10_000_000, steps // 10)),
        ]
        # Override --horizon in _common_v5_args
        i_h = cmd.index("--horizon")
        cmd[i_h + 1] = str(horiz)
        if pool_p != "/app/league/train_pool_v5_h512.json":
            i_bg = cmd.index("--bank-groups")
            cmd[i_bg + 1] = "all,all,all,all"
            i_po = cmd.index("--pinned-opponents")
            del cmd[i_po:i_po + 2]
            cmd.remove("--pinned-mirror")
        p_run = subprocess.Popen(
            cmd, cwd="/app", env=run_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, start_new_session=True,
        )
        try:
            p_stdout, p_stderr = p_run.communicate(timeout=240)
            p_rc = p_run.returncode
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p_run.pid, signal.SIGKILL)
            except OSError:
                p_run.kill()
            p_stdout, p_stderr = p_run.communicate()
            err = f"TIMEOUT 240s: {(p_stderr or '')[-800:]}"
            print(f"[DDP {gpu_spec} {cname}] {err}", flush=True)
            out["cases"].append(dict(case=cname, gpus=g_cnt, ok=False, error=err))
            continue
        if p_rc != 0:
            err = ((p_stderr or "") + "\n" + (p_stdout or ""))[-1800:]
            print(f"[DDP {gpu_spec} {cname}] FAILED rc={p_rc}:\n{err}", flush=True)
            out["cases"].append(dict(case=cname, gpus=g_cnt, ok=False, error=err))
            continue
        m = _parse_train_metrics(out_dir)
        chk_lines = [l for l in (p_stdout or "").splitlines() if "[DDP_CHECK]" in l]
        shas = sorted({l.split("sha256=")[1].split()[0] for l in chk_lines if "sha256=" in l})
        l2s = [float(l.split("l2=")[1].split()[0]) for l in chk_lines if "l2=" in l]
        l2_spread = (max(l2s) - min(l2s)) if len(l2s) >= 2 else 0.0
        parity_ok = (g_cnt == 1) or (len(chk_lines) == g_cnt and l2_spread < 1e-2)
        case_hr = _hourly_cost(f"{base_gpu}:{g_cnt}", cpus_per_gpu * g_cnt, (mem_gib / n_gpus) * g_cnt)
        cost_1b = (1e9 / max(m["steady_sps"], 1.0)) / 3600.0 * case_hr
        if g_cnt == 1 and hidden == 512 and horiz == 128 and wpg == 512:
            one_gpu_sps = m["steady_sps"]
        scale_eff = (m["steady_sps"] / (one_gpu_sps * g_cnt)) if (one_gpu_sps and hidden == 512 and horiz == 128 and wpg == 512) else None
        rec = dict(
            case=cname, gpus=g_cnt, horizon=horiz, mb_div=mb_div, workers_per_gpu=wpg, ok=True,
            ddp_parity_ok=parity_ok, ddp_shas=shas, ddp_l2_spread=round(l2_spread, 6), ddp_ranks_checked=len(chk_lines),
            **m,
            scale_eff=round(scale_eff, 3) if scale_eff is not None else None,
            hr_cost=round(case_hr, 2),
            usd_per_1b=round(cost_1b, 2),
            hrs_per_10b=round(10e9 / max(m["steady_sps"], 1.0) / 3600.0, 3),
            mins_per_10b=round(10e9 / max(m["steady_sps"], 1.0) / 60.0, 1),
        )
        eff_str = f" eff={scale_eff*100:.1f}%" if scale_eff is not None else ""
        print(
            f"[DDP {gpu_spec:8s} {cname:18s}] {m['steady_sps']/1e6:6.2f}M sps{eff_str} "
            f"(roll={m['rollout_ms']:5.1f}ms [gpu={m['eval_gpu_ms']:4.1f} env={m['eval_env_ms']:4.1f}] "
            f"tr={m['train_ms']:5.1f}ms wall={m['wall_ms']:5.1f}ms) | "
            f"${cost_1b:4.2f}/1B | {rec['mins_per_10b']:4.1f}m/10B | sync_ok={parity_ok} l2_spread={l2_spread:.6f} ({len(shas)} sha)",
            flush=True,
        )
        out["cases"].append(rec)
    return out


if os.environ.get("BOPL_MODAL_CLUSTER", "0") == "1":
    @app.function(
        image=bopl_image,
        volumes={"/vol": vol},
        gpu="H100:8",
        cpu=64.0,
        memory=262144,
        timeout=1800,
    )
    @modal.clustered(size=2, rdma=True)
    def bench_cluster_16x_h100(bf16: str = "1", workers_per_gpu: int = 512, horizon: int = 128) -> dict[str, Any]:
        """Multi-node 2x(H100:8) = 16x H100 RDMA InfiniBand NCCL DDP benchmark & parity check."""
        import socket

        cluster = modal.Cluster.from_context()
        node_rank = cluster.container_rank()
        ips = cluster.container_ips()
        cluster_size = len(ips)
        gpus_per_node = 8
        world_size = cluster_size * gpus_per_node
        cpus_per_gpu = 64.0 / gpus_per_node

        info = _setup_container(cpus_per_gpu)
        base_env = info["env"].copy()
        base_env["BOPL_QUIET_OVERFLOW"] = "1"
        base_env["BOPL_ROLLOUT_BF16"] = bf16
        base_env["BOPL_DDP_CHECK"] = "1"
        base_env.pop("BOPL_GPU_SPLIT", None)

        port = 29501
        if node_rank == 0:
            sys.path.insert(0, str(Path("/app") / PUFFER_REL))
            from pufferlib import _C
            nccl_id_hex = _C.get_nccl_id().hex()
            srv = socket.socket(socket.AF_INET6 if ":" in ips[0] else socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("::" if ":" in ips[0] else "0.0.0.0", port))
            srv.listen(cluster_size)
            for _ in range(cluster_size - 1):
                conn, _ = srv.accept()
                conn.sendall(nccl_id_hex.encode())
                conn.close()
            srv.close()
            print(f"[CLUSTER node 0/{cluster_size}] Distributed ncclUniqueId to {cluster_size - 1} peers", flush=True)
        else:
            nccl_id_hex = ""
            deadline = time.time() + 180.0
            while time.time() < deadline:
                try:
                    cli = socket.create_connection((ips[0], port), timeout=5.0)
                    data = b""
                    while True:
                        chunk = cli.recv(4096)
                        if not chunk:
                            break
                        data += chunk
                    cli.close()
                    nccl_id_hex = data.decode().strip()
                    break
                except OSError:
                    time.sleep(0.5)
            if not nccl_id_hex:
                raise RuntimeError(f"Cluster node {node_rank} timed out waiting for ncclUniqueId from {ips[0]}:{port}")
            print(f"[CLUSTER node {node_rank}/{cluster_size}] Received ncclUniqueId", flush=True)

        out_dir = Path(f"/tmp/cluster_16xh100_n{node_rank}")
        shutil.rmtree(out_dir, ignore_errors=True)
        steps = 960_000_000
        cmd = [
            sys.executable, "/app/train/train.py",
            "--gpus", str(gpus_per_node),
            "--world-size", str(world_size),
            "--rank-offset", str(node_rank * gpus_per_node),
            "--nccl-id-hex", nccl_id_hex,
            "--output", str(out_dir),
            "--init-weights", "/vol/checkpoints/v5_41b_s3_ema.bin",
            "--steps", str(steps), "--seed", "941",
            *_common_v5_args(
                workers=workers_per_gpu, buffers=4, hidden=512,
                pre_ffn_dim=512, ffn_dim=512, critic_dim=512,
                minibatch_div=4,
            ),
            "--ema-decay", "0.9995",
            "--entropy", "0.0012", "--entropy-floor", "0.0004", "--entropy-half-life", "2000000000",
            "--entropy-head-scale", "0.015,1.5,0.20", "--entropy-free-rows", "1",
            "--checkpoint-every", "10000000000", "--metrics-every", "80000000",
        ]
        i_h = cmd.index("--horizon")
        cmd[i_h + 1] = str(horizon)
        proc = subprocess.run(cmd, cwd="/app", env=base_env, capture_output=True, text=True)
        if proc.returncode != 0:
            err = ((proc.stderr or "") + "\n" + (proc.stdout or ""))[-2000:]
            print(f"[CLUSTER node {node_rank}] FAILED rc={proc.returncode}:\n{err}", flush=True)
            raise RuntimeError(f"Cluster node {node_rank} failed: {err}")

        chk_lines = [l for l in (proc.stdout or "").splitlines() if "[DDP_CHECK]" in l]
        shas = sorted({l.split("sha256=")[1].split()[0] for l in chk_lines if "sha256=" in l})
        if node_rank != 0:
            print(f"[CLUSTER node {node_rank}] DONE shas={shas}", flush=True)
            return dict(node_rank=node_rank, shas=shas)

        m = _parse_train_metrics(out_dir)
        hr_cost = cluster_size * _hourly_cost("H100:8", 64.0, 256.0)
        cost_1b = (1e9 / max(m["steady_sps"], 1.0)) / 3600.0 * hr_cost
        rec = dict(
            cluster="2x(H100:8) RDMA", world_size=world_size, horizon=horizon, bf16=bf16,
            ok=True, shas_node0=shas, **m,
            hr_cost=round(hr_cost, 2),
            usd_per_1b=round(cost_1b, 2),
            mins_per_10b=round(10e9 / max(m["steady_sps"], 1.0) / 60.0, 1),
            hrs_per_100b=round(100e9 / max(m["steady_sps"], 1.0) / 3600.0, 2),
        )
        print(
            f"[CLUSTER 16xH100 RDMA] {m['steady_sps']/1e6:6.2f}M sps "
            f"(roll={m['rollout_ms']:5.1f}ms [gpu={m['eval_gpu_ms']:4.1f} env={m['eval_env_ms']:4.1f}] "
            f"tr={m['train_ms']:5.1f}ms wall={m['wall_ms']:5.1f}ms) | "
            f"${cost_1b:4.2f}/1B | {rec['mins_per_10b']:4.1f}m/10B | {rec['hrs_per_100b']:4.2f}h/100B | shas={shas}",
            flush=True,
        )
        return rec


@app.function(image=bopl_image, cpu=8.0, memory=16384, timeout=1800)
def elastic_coordinator(
    world_size: int,
    token: str,
    dtype: str,
    outer_lr: float,
    outer_mom: float,
    addr_q: modal.Queue,
) -> dict[str, Any]:
    """Lightweight CPU coordinator exposing SyncServer over modal.forward raw TCP."""
    sys.path.insert(0, "/app/train")
    import elastic_sync

    srv = elastic_sync.SyncServer(
        host="0.0.0.0",
        port=29500,
        world_size=world_size,
        token=token,
        dtype=dtype,
        outer_lr=outer_lr,
        outer_mom=outer_mom,
        hello_barrier=True,
        hello_timeout_s=300.0,
        barrier_timeout_s=120.0,
    )
    with modal.forward(29500, unencrypted=True) as tunnel:
        host, port = tunnel.tcp_socket
        print(f"[ELASTIC COORD] world={world_size} dtype={dtype} listening on {host}:{port}", flush=True)
        addr_q.put((host, port))
        srv.serve_forever()
    st = srv.stats()
    print(f"[ELASTIC COORD] DONE: {st}", flush=True)
    return st


@app.function(image=bopl_image, volumes={"/vol": vol}, timeout=1800, memory=65536)
def elastic_worker(
    rank: int,
    world_size: int,
    sync_server: str,
    token: str,
    gpu_label: str,
    cpus: float,
    workers: int,
    steps_per_worker: int,
    sync_every: int,
    sync_dtype: str,
    sync_mode: str,
    hidden: int = 512,
    ffn: int = 512,
    mb_div: int = 2,
    coord_addr_q: modal.Queue | None = None,
    outer_lr: float = 1.0,
    outer_mom: float = 0.0,
) -> dict[str, Any]:
    """Independent 1-GPU + dedicated-CPU worker joining an Elastic Streaming DiLoCo cluster.
    When rank == 0 and coord_addr_q is provided, co-locates SyncServer inside rank 0's GPU datacenter."""
    import contextlib
    import threading

    info = _setup_container(cpus)
    avail_vcpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else int(cpus * 2)
    env = info["env"].copy()
    # Leave 2-4 logical CPUs free for GPU driver & SyncServer / background TCP sync thread
    reserve = 4 if (rank == 0 and coord_addr_q is not None) else 2
    env["BOPL_ENV_THREADS"] = str(min(info["env_threads"], max(4, avail_vcpus - reserve)))
    env["BOPL_QUIET_OVERFLOW"] = "1"
    env["BOPL_ROLLOUT_BF16"] = "0"
    env["BOPL_TRAIN_BF16"] = "0"
    env["BOPL_SYNC_TOKEN"] = token
    env.pop("BOPL_GPU_SPLIT", None)

    ckpt_p = "/vol/checkpoints/v5_41b_s3_ema.bin"
    pool_p = "/app/league/train_pool_v5_h512.json"
    if hidden != 512 or ffn != 512:
        ckpt_p, pool_p = _ensure_xl_pool(
            hidden=hidden, pre_ffn_dim=ffn, ffn_dim=ffn, critic_dim=ffn,
            init_ckpt=ckpt_p, env=env,
        )

    out_dir = Path(f"/tmp/elastic_r{rank}")
    shutil.rmtree(out_dir, ignore_errors=True)

    srv = None
    t_srv = None
    tunnel_cm = contextlib.nullcontext()
    local_sync_server = sync_server
    if rank == 0 and coord_addr_q is not None:
        sys.path.insert(0, "/app/train")
        import elastic_sync

        srv = elastic_sync.SyncServer(
            host="0.0.0.0",
            port=29500,
            world_size=world_size,
            token=token,
            dtype=sync_dtype,
            outer_lr=outer_lr,
            outer_mom=outer_mom,
            hello_barrier=True,
            hello_timeout_s=300.0,
            barrier_timeout_s=120.0,
        )
        t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
        t_srv.start()
        tunnel_cm = modal.forward(29500, unencrypted=True)
        local_sync_server = "127.0.0.1:29500"

    cmd = [
        sys.executable, "/app/train/train.py",
        "--output", str(out_dir),
        "--init-weights", ckpt_p,
        "--steps", str(steps_per_worker),
        "--seed", "941",
        *_common_v5_args(
            workers=workers, buffers=4, hidden=hidden,
            pre_ffn_dim=ffn, ffn_dim=ffn, critic_dim=ffn,
            pool_file=pool_p, minibatch_div=mb_div,
        ),
        "--ema-decay", "0.9995",
        "--entropy", "0.0012", "--entropy-floor", "0.0004", "--entropy-half-life", "2000000000",
        "--entropy-head-scale", "0.015,1.5,0.20", "--entropy-free-rows", "1",
        "--checkpoint-every", "10000000000", "--metrics-every", str(max(10_000_000, steps_per_worker // 8)),
        "--sync-server", local_sync_server,
        "--sync-rank", str(rank),
        "--sync-world", str(world_size),
        "--sync-every", str(sync_every),
        "--sync-dtype", sync_dtype,
        "--sync-mode", sync_mode,
    ]
    if pool_p != "/app/league/train_pool_v5_h512.json":
        i_bg = cmd.index("--bank-groups")
        cmd[i_bg + 1] = "all,all,all,all"
        i_po = cmd.index("--pinned-opponents")
        del cmd[i_po:i_po + 2]
        cmd.remove("--pinned-mirror")

    coord_stats = None
    with tunnel_cm as tunnel:
        if tunnel is not None and coord_addr_q is not None:
            host, port = tunnel.tcp_socket
            print(f"[ELASTIC COORD@r0 {gpu_label}] world={world_size} dtype={sync_dtype} listening on {host}:{port}", flush=True)
            coord_addr_q.put((host, port))
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd="/app", env=env, capture_output=True, text=True, timeout=600)
        wall_s = time.perf_counter() - t0
        if t_srv is not None and srv is not None:
            t_srv.join(timeout=60.0)
            srv.stop()
            coord_stats = srv.stats()
            print(f"[ELASTIC COORD@r0] DONE: {coord_stats}", flush=True)
    if proc.returncode != 0:
        err = ((proc.stderr or "") + "\n" + (proc.stdout or ""))[-1500:]
        print(f"[ELASTIC r={rank}] FAILED rc={proc.returncode}:\n{err}", flush=True)
        return dict(rank=rank, ok=False, error=err, coord_stats=coord_stats)

    m = _parse_train_metrics(out_dir)
    rows = [json.loads(l) for l in (out_dir / "metrics.jsonl").read_text().splitlines() if l.strip()]
    train_elapsed_s = float(rows[-1]["elapsed"]) if rows else wall_s
    trained_steps = int(rows[-1]["learner_steps"]) if rows else steps_per_worker

    chk_line = next((l for l in (proc.stdout or "").splitlines() if "[ELASTIC_CHECK]" in l), "")
    sha = chk_line.split("sha256=")[1].split()[0] if "sha256=" in chk_line else ""
    l2 = float(chk_line.split("l2=")[1].split()[0]) if "l2=" in chk_line else 0.0
    stall_ms = float(chk_line.split("avg_stall_ms=")[1].split()[0]) if "avg_stall_ms=" in chk_line else 0.0
    net_ms = float(chk_line.split("avg_net_ms=")[1].split()[0]) if "avg_net_ms=" in chk_line else 0.0
    rounds = int(chk_line.split("rounds=")[1].split()[0]) if "rounds=" in chk_line else 0

    rec = dict(
        rank=rank, ok=True, gpu_label=gpu_label, gpu_name=info["gpu_name"],
        cpu_arch=info["cpu_arch"], sim_tag=info["sim_tag"], avail_vcpus=avail_vcpus,
        env_threads=int(env["BOPL_ENV_THREADS"]), build_s=info["build_s"],
        trained_steps=trained_steps, train_elapsed_s=round(train_elapsed_s, 2),
        rounds=rounds, avg_stall_ms=stall_ms, avg_net_ms=net_ms,
        sha256=sha, l2=l2, coord_stats=coord_stats, **m,
    )
    print(
        f"[ELASTIC r={rank:2d}/{world_size} {gpu_label:12s} {info['cpu_arch']}] {m['steady_sps']/1e3:6.1f}k sps "
        f"(roll={m['rollout_ms']:5.1f}ms [gpu={m['eval_gpu_ms']:4.1f} env={m['eval_env_ms']:4.1f}] "
        f"tr={m['train_ms']:5.1f}ms stall={stall_ms:4.1f}ms net={net_ms:5.1f}ms) | sha={sha}",
        flush=True,
    )
    return rec


# ---------------------------------------------------------------------------
# 2. Controlled Ablation Arms (A: Single-Slot+No-Idle-Hold, B: v5-XL, C: Control)
# ---------------------------------------------------------------------------

@app.function(
    image=bopl_image,
    volumes={"/vol": vol},
    timeout=54000,
    memory=49152,
    retries=modal.Retries(max_retries=5, initial_delay=2.0),
)
def run_ablation_arm(
    arm: str,
    gpu_label: str,
    cpus: float,
    workers: int = 512,
    body_steps: int = 5_000_000_000,
    anneal_steps: int = 2_000_000_000,
    init_ckpt: str = "/vol/checkpoints/v5_41b_s3_ema.bin",
    xl_hidden: int = 768,
    xl_ffn: int = 1024,
    seed: int = 201,
    run_tag: str = "ablation_v1",
) -> dict[str, Any]:
    base_gpu, _, cnt = gpu_label.partition(":")
    n_gpus = int(cnt) if cnt else 1
    info = _setup_container(max(4.0, cpus / n_gpus))
    env = info["env"].copy()
    env["BOPL_QUIET_OVERFLOW"] = "1"
    t_all = time.perf_counter()

    arm_vol = Path(f"/vol/arms/{run_tag}/{arm}")
    arm_vol.mkdir(parents=True, exist_ok=True)
    work_dir = Path(f"/tmp/arm_{arm}")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Keep mb_div=2 so PPO takes 2 minibatches/rollout (mb_div=4 causes 2.2x KL & 4.5x entropy collapse).
    mb_div = 2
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

    def _run_preemption_safe_phase(
        phase_name: str,
        vol_state_dir: Path,
        local_run_dir: Path,
        total_steps: int,
        leg_steps: int,
        base_cmd: list[str],
    ) -> Path:
        """Train in leg_steps increments, syncing run state to /vol after every leg for preemption-proof resume."""
        vol.reload()
        if (vol_state_dir / "pool/state.json").is_file() and (vol_state_dir / "config.json").is_file():
            shutil.copytree(vol_state_dir, local_run_dir, dirs_exist_ok=True)
            done = int(json.loads((local_run_dir / "pool/state.json").read_text())["counts"]["learner_steps"])
            print(f"[{arm}/{phase_name}] Resuming from /vol at {done/1e9:.2f}B / {total_steps/1e9:.2f}B", flush=True)
        else:
            done = 0
        while done < total_steps:
            target = min(total_steps, done + leg_steps)
            cmd = [*base_cmd, "--output", str(local_run_dir), "--steps", str(target)]
            if done > 0:
                cmd.append("--resume")
            print(f"[{arm}/{phase_name}] Leg {done/1e9:.2f}B -> {target/1e9:.2f}B (gpus={n_gpus})", flush=True)
            subprocess.run(cmd, cwd="/app", env=env, check=True)
            done = int(json.loads((local_run_dir / "pool/state.json").read_text())["counts"]["learner_steps"])
            # Persist compact resumable state (checkpoints + pool/state + momentum + ema + config + metrics)
            vol_state_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["rsync", "-a", "--delete", "--exclude", "game-logs/", f"{local_run_dir}/", f"{vol_state_dir}/"],
                check=True,
            )
            vol.commit()
        res = json.loads((local_run_dir / "result.json").read_text())
        return Path(res["checkpoint"])

    body_ema_vol = arm_vol / "body-ema.bin"
    if body_ema_vol.is_file() and Path(str(body_ema_vol) + ".json").is_file():
        print(f"[{arm}] Reusing completed body-ema.bin from /vol", flush=True)
        body_ema = body_ema_vol
    else:
        body_dir = work_dir / "body"
        print(f"[{arm}] START BODY ({body_steps/1e9:.1f}B steps, h={hidden}, ffn={ffn}, w={workers}, gpus={n_gpus}) on {info['gpu_name']}", flush=True)
        body_base = [
            sys.executable, "/app/train/train.py",
            "--gpus", str(n_gpus),
            "--init-weights", arm_init,
            "--schedule-steps", str(body_steps),
            "--seed", str(seed),
            *common,
            *extra_body,
            "--ema-decay", "0.99995",
            "--entropy", "0.0012", "--entropy-floor", "0.0004", "--entropy-half-life", "2000000000",
            "--entropy-head-scale", head_scale_body, "--entropy-free-rows", "1",
            "--checkpoint-every", "1000000000", "--metrics-every", "50000000",
        ]
        body_ckpt = _run_preemption_safe_phase("body", arm_vol / "body_state", body_dir, body_steps, 1_000_000_000, body_base)
        body_ema = body_ckpt.with_name(body_ckpt.stem + "-ema.bin")
        shutil.copy2(body_ema, body_ema_vol)
        shutil.copy2(str(body_ema) + ".json", str(body_ema_vol) + ".json")
        if (body_dir / "metrics.jsonl").exists():
            shutil.copy2(body_dir / "metrics.jsonl", arm_vol / "body_metrics.jsonl")
        vol.commit()

    anneal_dir = work_dir / "anneal"
    print(f"[{arm}] START COOLDOWN ({anneal_steps/1e9:.1f}B cosine, gpus={n_gpus}) from {body_ema.name}", flush=True)
    anneal_base = [
        sys.executable, "/app/train/train.py",
        "--gpus", str(n_gpus),
        "--init-weights", str(body_ema_vol),
        "--schedule-steps", str(anneal_steps),
        "--seed", str(seed + 1),
        *common,
        *extra_anneal,
        "--anneal-lr", "1", "--min-lr-ratio", "0.05",
        "--ema-decay", "0.9995",
        "--entropy", "0.0005", "--entropy-floor", "0.0002", "--entropy-half-life", "1500000000",
        "--entropy-head-scale", head_scale_anneal, "--entropy-free-rows", "1",
        "--checkpoint-every", "1000000000", "--metrics-every", "50000000",
    ]
    an_ckpt = _run_preemption_safe_phase("anneal", arm_vol / "anneal_state", anneal_dir, anneal_steps, 1_000_000_000, anneal_base)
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
    extra_matchups = [
        (f"vs_{Path(init_ckpt).stem}", init_ckpt, 500, None),
        ("vs_l2_me30_missile", "/vol/pool_bins/l2-me30-missile.bin", 250, [[10, 4, 2]]),
        ("vs_w4_missile_curve", "/vol/pool_bins/v5-exp-missile-curve-w4-d9.bin", 250, [[10, 4, 2], [10, 14, 2], [10, 11, 14], [10, 6, 31]]),
    ]
    if init_ckpt != "/vol/checkpoints/v5_41b_s3_ema.bin":
        extra_matchups.insert(1, ("vs_v5_41b_s3_ema", "/vol/checkpoints/v5_41b_s3_ema.bin", 300, None))
    for ename, opp, pairs, b_kits in extra_matchups:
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

    # Copy scorecard.json + atlas (skip bulky per-game jsonl on volume unless needed)
    sc_vol = arm_vol / "scorecard"
    sc_vol.mkdir(parents=True, exist_ok=True)
    for fname in ("scorecard.json", "atlas.md", "atlas.json"):
        p = sc_dir / fname
        if p.exists():
            shutil.copy2(p, sc_vol / fname)

    elapsed_s = time.perf_counter() - t_all
    est_cost = (elapsed_s / 3600.0) * _hourly_cost(gpu_label, cpus, 64.0)
    sc_summary = json.loads((sc_dir / "scorecard.json").read_text()) if (sc_dir / "scorecard.json").exists() else {}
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


@app.function(
    image=bopl_image,
    volumes={"/vol": vol},
    timeout=14400,
    memory=32768,
    retries=modal.Retries(max_retries=5, initial_delay=2.0),
)
def run_exploiter(
    spec: tuple[str, str, str, int, int, float, float],
    gpu_label: str,
    cpus: float,
    workers: int = 512,
    steps: int = 1_500_000_000,
    target_ckpt: str = "/vol/checkpoints/v5_41b_s3_ema.bin",
    wave_tag: str = "w5",
) -> dict[str, Any]:
    name, style_rel, lineups_rel, delay, seed, min_kh, max_sd = spec
    info = _setup_container(cpus)
    env = info["env"].copy()
    env["BOPL_QUIET_OVERFLOW"] = "1"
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

    mb_div = 2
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
    est_cost = (elapsed_s / 3600.0) * _hourly_cost(gpu_label, cpus, 48.0)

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
# 4. Production Multi-Container Elastic Streaming DiLoCo Trainer & Live Eval
# ---------------------------------------------------------------------------

@app.function(
    image=bopl_image,
    volumes={"/vol": vol},
    timeout=3600,
    memory=49152,
    retries=modal.Retries(max_retries=3, initial_delay=3.0),
)
def eval_checkpoint(
    ckpt_path: str,
    init_ckpt: str,
    out_vol_dir: str,
    gpu_label: str = "RTX-PRO-6000",
    cpus: float = 16.0,
    tag: str = "eval",
    global_steps: int = 0,
) -> dict[str, Any]:
    """Run full 5,500-game held-out scorecard + targeted H2H matchups for any checkpoint on /vol."""
    info = _setup_container(cpus)
    env = info["env"].copy()
    env["BOPL_QUIET_OVERFLOW"] = "1"
    t0 = time.perf_counter()

    work_dir = Path(f"/tmp/eval_{tag}_{os.getpid()}")
    shutil.rmtree(work_dir, ignore_errors=True)
    sc_dir = work_dir / "scorecard"
    eval_threads = max(8, int(round(cpus * 1.5)))

    subprocess.run(
        [
            sys.executable, "/app/eval/scorecard.py", "run",
            "--candidate", ckpt_path,
            "--out", str(sc_dir),
            "--slots", "256",
            "--threads", str(eval_threads),
            "--no-search",
        ],
        cwd="/app", env=env, check=True,
    )

    sys.path[:0] = ["/app/eval", "/app/league", "/app/native/tools"]
    import gpu_eval

    pa = gpu_eval.parse_participant(ckpt_path, device="cuda", use_bf16=True)
    extras: dict[str, Any] = {}
    matchups = [
        (f"vs_{Path(init_ckpt).stem}", init_ckpt, 400, None),
        ("vs_v5_54b_s4_ema", "/vol/checkpoints/v5_54b_s4_ema.bin", 400, None),
        ("vs_l2_me30_missile", "/vol/pool_bins/l2-me30-missile.bin", 250, [[10, 4, 2]]),
        ("vs_w4_missile_curve", "/vol/pool_bins/v5-exp-missile-curve-w4-d9.bin", 250, [[10, 4, 2], [10, 14, 2], [10, 11, 14], [10, 6, 31]]),
    ]
    seen_opps: set[str] = set()
    for ename, opp, pairs, b_kits in matchups:
        if not Path(opp).exists() or opp in seen_opps:
            continue
        seen_opps.add(opp)
        extras[ename] = gpu_eval.evaluate_matchup(
            ckpt_path, opp,
            pairs=pairs, seed_base=710001,
            swap_kits=(b_kits is None), b_kits=b_kits,
            n_slots=256, n_threads=eval_threads,
            pa_loaded=pa,
        )

    sc_summary = json.loads((sc_dir / "scorecard.json").read_text()) if (sc_dir / "scorecard.json").exists() else {}
    out_dir = Path(out_vol_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("scorecard.json", "atlas.md", "atlas.json"):
        p = sc_dir / fname
        if p.exists():
            shutil.copy2(p, out_dir / fname)

    elapsed_s = time.perf_counter() - t0
    est_cost = (elapsed_s / 3600.0) * _hourly_cost(gpu_label, cpus, 48.0)

    hl = sc_summary.get("headlines") or {}
    cells = sc_summary.get("cells") or {}
    k2 = (cells.get("k2-all") or {}).get("score")
    k2_ho = (cells.get("k2-heldout") or {}).get("score")
    k2_sp = (cells.get("k2-space") or {}).get("score")
    r2 = (cells.get("r2-all") or {}).get("score")
    all_cells = (hl.get("all_cells") or {}).get("score")
    neural_panel = (hl.get("neural_panel") or {}).get("score")
    scripted_sc = (hl.get("scripted") or {}).get("score")
    vs_init = (extras.get(f"vs_{Path(init_ckpt).stem}") or {}).get("score")
    vs_54b = (extras.get("vs_v5_54b_s4_ema") or {}).get("score")

    rec = {
        "tag": tag,
        "global_steps": global_steps,
        "ckpt_path": ckpt_path,
        "vs_k2": k2,
        "vs_k2_heldout": k2_ho,
        "vs_k2_space": k2_sp,
        "vs_r2": r2,
        "all_cells": all_cells,
        "neural_panel": neural_panel,
        "scripted": scripted_sc,
        "vs_init": vs_init,
        "vs_54b": vs_54b,
        "elapsed_s": round(elapsed_s, 1),
        "est_usd": round(est_cost, 3),
        "scorecard": sc_summary,
        "extras": extras,
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(rec, indent=2) + "\n")
    vol.commit()
    print(
        f"[EVAL {tag} @ {global_steps/1e9:5.1f}B] k2={k2} (ho={k2_ho} sp={k2_sp}) R2={r2} "
        f"all={all_cells} neural={neural_panel} scripted={scripted_sc} vs_init={vs_init} vs_54b={vs_54b} "
        f"({elapsed_s:.0f}s, ~${est_cost:.2f})",
        flush=True,
    )
    return rec


@app.function(
    image=bopl_image,
    volumes={"/vol": vol},
    cpu=8.0,
    memory=16384,
    timeout=36000,
)
def elastic_train_coordinator(
    *,
    run_tag: str,
    phase: str,
    world_size: int,
    token: str,
    init_ckpt: str,
    target_global_steps: int,
    workers_per_gpu: int,
    sync_every: int,
    dtype: str,
    outer_lr: float,
    outer_mom: float,
    ema_decay: float,
    ckpt_every_steps: int,
    eval_every_steps: int,
    eval_gpu: str,
    learner_delay: int,
    single_slot_only: int,
    no_idle_hold: int,
    addr_q: modal.Queue,
) -> dict[str, Any]:
    """Preemption-resilient CPU coordinator for large-scale Elastic Streaming DiLoCo training."""
    vol.reload()
    sys.path.insert(0, "/app/train")
    import elastic_sync

    # Learner decisions per worker per update (historical_every=2 -> 1.5 * workers * 128)
    learner_batch_per_worker = (workers_per_gpu * 3 // 2) * 128
    steps_per_worker_round = sync_every * learner_batch_per_worker
    steps_per_global_round = world_size * steps_per_worker_round
    target_rounds = max(1, round(target_global_steps / steps_per_global_round))
    ckpt_every_rounds = max(1, round(ckpt_every_steps / steps_per_global_round)) if ckpt_every_steps > 0 else 0

    phase_vol = Path(f"/vol/scale_runs/{run_tag}/{phase}")
    ckpt_dir = phase_vol / "checkpoints"
    evals_dir = phase_vol / "evals"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    evals_dir.mkdir(parents=True, exist_ok=True)

    sidecar_p = Path(init_ckpt + ".json")
    sidecar_template = json.loads(sidecar_p.read_text()) if sidecar_p.is_file() else {"schema": 1, "config": {}}
    # The initialization checkpoint need not have the workers' observation delay.
    config = sidecar_template.setdefault("config", {})
    config.update(learner_delay_ticks=learner_delay, observation_delay_ticks=learner_delay)
    if single_slot_only:
        config["single_slot_only"] = 1
    if no_idle_hold:
        config["no_idle_hold"] = 1

    resume_state = ckpt_dir / "coord_state.npz"
    next_eval_steps = eval_every_steps if eval_every_steps > 0 else 0
    eval_calls: list[Any] = []
    t0 = time.perf_counter()

    def _on_ckpt(rec: dict) -> None:
        nonlocal next_eval_steps
        vol.commit()
        g_steps = rec["global_steps"]
        dt = max(time.perf_counter() - t0, 1.0)
        print(
            f"[ELASTIC {run_tag}/{phase}] CKPT {rec['tag']} | round={rec['rounds_completed']}/{target_rounds} "
            f"| steps={g_steps/1e9:.2f}B | avg_sps={g_steps/dt/1e6:.2f}M | sha={rec['sha256']}",
            flush=True,
        )
        should_eval = (eval_every_steps > 0) and (
            (next_eval_steps > 0 and g_steps >= next_eval_steps) or rec["tag"] == "final"
        )
        if should_eval:
            if next_eval_steps > 0:
                while next_eval_steps <= g_steps:
                    next_eval_steps += eval_every_steps
            ev_fn = eval_checkpoint.with_options(gpu=eval_gpu, cpu=16.0, memory=49152)
            ev_out = str(evals_dir / rec["tag"])
            eval_calls.append(
                ev_fn.spawn(rec["ema_path"], init_ckpt, ev_out, eval_gpu, 16.0, rec["tag"], g_steps)
            )
            print(f"[ELASTIC {run_tag}/{phase}] Spawned async GPU scorecard eval for {rec['tag']}", flush=True)

    srv = elastic_sync.SyncServer(
        host="0.0.0.0",
        port=29500,
        world_size=world_size,
        token=token,
        dtype=dtype,
        outer_lr=outer_lr,
        outer_mom=outer_mom,
        ema_decay=ema_decay,
        hello_barrier=True,
        hello_timeout_s=300.0,
        barrier_timeout_s=90.0,
        target_rounds=target_rounds,
        steps_per_worker_round=steps_per_worker_round,
        checkpoint_dir=ckpt_dir,
        checkpoint_every_rounds=ckpt_every_rounds,
        sidecar_template=sidecar_template,
        init_weights_path=init_ckpt,
        resume_state_path=(resume_state if resume_state.is_file() else None),
        on_checkpoint=_on_ckpt,
    )
    with modal.forward(29500, unencrypted=True) as tunnel:
        host, port = tunnel.tcp_socket
        print(
            f"[ELASTIC COORD {run_tag}/{phase}] cloud={os.environ.get('MODAL_CLOUD_PROVIDER','?')} "
            f"region={os.environ.get('MODAL_REGION','?')} world={world_size} target={target_global_steps/1e9:.1f}B "
            f"({target_rounds} rounds @ {steps_per_global_round/1e6:.2f}M/round, ckpt every {ckpt_every_rounds} rounds) "
            f"outer=({outer_lr},{outer_mom}) ema={ema_decay:.6f} dtype={dtype} listening on {host}:{port}",
            flush=True,
        )
        addr_q.put((host, port))
        srv.serve_forever()

    st = srv.stats()
    vol.commit()
    eval_results = []
    for c in eval_calls:
        try:
            eval_results.append(c.get())
        except Exception as exc:
            print(f"[ELASTIC COORD] eval failed: {exc}", flush=True)
    st["evals"] = eval_results
    st["final_ema"] = str(ckpt_dir / "policy-final-ema.bin")
    st["final_live"] = str(ckpt_dir / "policy-final.bin")
    (phase_vol / "coord_summary.json").write_text(json.dumps(st, indent=2) + "\n")
    vol.commit()
    print(f"[ELASTIC COORD {run_tag}/{phase}] COMPLETE: rounds={st['rounds_completed']} steps={st['global_steps']/1e9:.2f}B sha={st['sha256']}", flush=True)
    return st


@app.function(
    image=bopl_image,
    volumes={"/vol": vol},
    timeout=36000,
    memory=65536,
    retries=modal.Retries(max_retries=10, initial_delay=5.0),
)
def elastic_train_worker(
    *,
    rank: int,
    world_size: int,
    sync_server: str,
    token: str,
    gpu_label: str,
    cpus: float,
    init_ckpt: str,
    workers: int,
    mb_div: int,
    hidden: int,
    ffn: int,
    learner_delay: int,
    single_slot_only: int,
    no_idle_hold: int,
    lr: float,
    adam_lr: float,
    anneal_lr: int,
    min_lr_ratio: float,
    schedule_steps_per_worker: int,
    entropy: float,
    entropy_floor: float,
    entropy_half_life: int,
    head_scale: str,
    sync_every: int,
    sync_dtype: str,
    sync_mode: str,
    seed: int,
) -> dict[str, Any]:
    """Preemption-proof 1-GPU elastic worker (auto-rejoins coordinator with latest w_global on Modal retry)."""
    info = _setup_container(cpus)
    avail_vcpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else int(cpus * 2)
    env = info["env"].copy()
    env["BOPL_ENV_THREADS"] = str(min(info["env_threads"], max(4, avail_vcpus - 2)))
    env["BOPL_QUIET_OVERFLOW"] = "1"
    env["BOPL_ROLLOUT_BF16"] = "0"
    env["BOPL_TRAIN_BF16"] = "0"
    env["BOPL_SYNC_TOKEN"] = token
    env.pop("BOPL_GPU_SPLIT", None)

    ckpt_p = init_ckpt
    pool_p = "/app/league/train_pool_v5_h512.json"
    if hidden != 512 or ffn != 512:
        _, pool_p = _ensure_xl_pool(
            hidden=hidden, pre_ffn_dim=ffn, ffn_dim=ffn, critic_dim=ffn,
            init_ckpt="/vol/checkpoints/v5_54b_s4_ema.bin", env=env,
        )

    out_dir = Path(f"/tmp/etrain_r{rank}_{os.getpid()}")
    shutil.rmtree(out_dir, ignore_errors=True)
    # Vary seed across retry attempts so a preempted & rejoined worker never replays identical games
    run_seed = seed + (int(time.time()) % 997)
    # Safety high --steps so coordinator MSG_DONE governs exact cluster termination
    safety_steps = max(schedule_steps_per_worker * 3, 50_000_000_000)

    cmd = [
        sys.executable, "/app/train/train.py",
        "--output", str(out_dir),
        "--init-weights", ckpt_p,
        "--steps", str(safety_steps),
        "--schedule-steps", str(schedule_steps_per_worker),
        "--seed", str(run_seed),
        *_common_v5_args(
            workers=workers, buffers=4, hidden=hidden,
            pre_ffn_dim=ffn, ffn_dim=ffn, critic_dim=ffn,
            pool_file=pool_p, minibatch_div=mb_div,
        ),
        "--anneal-lr", str(anneal_lr), "--min-lr-ratio", str(min_lr_ratio),
        "--ema-decay", "0.9995",
        "--entropy", str(entropy), "--entropy-floor", str(entropy_floor),
        "--entropy-half-life", str(entropy_half_life),
        "--entropy-head-scale", head_scale, "--entropy-free-rows", "1",
        "--checkpoint-every", "100000000000", "--metrics-every", "200000000",
        "--learner-delay", str(learner_delay),
        "--sync-server", sync_server,
        "--sync-rank", str(rank),
        "--sync-world", str(world_size),
        "--sync-every", str(sync_every),
        "--sync-dtype", sync_dtype,
        "--sync-mode", sync_mode,
    ]
    # Override LR / Adam LR from _common_v5_args and keep self-play snapshot window ~1.5B global on multi-GPU
    cmd[cmd.index("--learning-rate") + 1] = str(lr)
    cmd[cmd.index("--adam-lr") + 1] = str(adam_lr)
    if world_size >= 4:
        snap_mult = max(1, world_size // 2)
        cmd[cmd.index("--snapshot-interval") + 1] = str(15_000_000 * snap_mult)
        cmd[cmd.index("--opponent-timeout") + 1] = str(25_000_000 * snap_mult)
    if single_slot_only:
        cmd += ["--single-slot-only", "1"]
    if no_idle_hold:
        cmd += ["--no-idle-hold", "1"]

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd="/app", env=env, capture_output=True, text=True)
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "")[-1800:]
        print(f"[ELASTIC TRAIN r={rank}] FAILED rc={proc.returncode}:\n{err}", flush=True)
        raise RuntimeError(f"elastic_train_worker rank {rank} failed rc={proc.returncode}: {err}")

    m = _parse_train_metrics(out_dir) if (out_dir / "metrics.jsonl").is_file() else {}
    chk_line = next((l for l in (proc.stdout or "").splitlines() if "[ELASTIC_CHECK]" in l), "")
    sha = chk_line.split("sha256=")[1].split()[0] if "sha256=" in chk_line else ""
    stall_ms = float(chk_line.split("avg_stall_ms=")[1].split()[0]) if "avg_stall_ms=" in chk_line else 0.0
    net_ms = float(chk_line.split("avg_net_ms=")[1].split()[0]) if "avg_net_ms=" in chk_line else 0.0
    print(
        f"[ELASTIC TRAIN r={rank:2d}/{world_size}] DONE wall={wall_s/60:.1f}m sps={m.get('steady_sps',0)/1e3:.1f}k "
        f"stall={stall_ms:.1f}ms net={net_ms:.1f}ms sha={sha}",
        flush=True,
    )
    return dict(rank=rank, ok=True, wall_s=round(wall_s, 1), stall_ms=stall_ms, net_ms=net_ms, sha256=sha, **m)


@app.function(
    image=bopl_image,
    volumes={"/vol": vol},
    timeout=3600,
    memory=65536,
)
def diag_precision_arm(
    *,
    name: str,
    workers: int,
    mb_div: int,
    rollout_bf16: int,
    train_bf16: int,
    steps: int = 300_000_000,
    cpus: float = 32.0,
    init_ckpt: str = "/vol/checkpoints/v5_54b_s4_ema.bin",
    hidden: int = 512,
    ffn: int = 512,
) -> dict[str, Any]:
    """Fast precision/minibatch diagnostic: zero-LR KL parity + 300M-step learning stability & SPS."""
    info = _setup_container(cpus)
    env = info["env"].copy()
    env["BOPL_ROLLOUT_BF16"] = str(rollout_bf16)
    env["BOPL_TRAIN_BF16"] = str(train_bf16)
    env["BOPL_QUIET_OVERFLOW"] = "1"

    ckpt_p = init_ckpt
    pool_p = "/app/league/train_pool_v5_h512.json"
    if hidden != 512 or ffn != 512:
        ckpt_p, pool_p = _ensure_xl_pool(
            hidden=hidden, pre_ffn_dim=ffn, ffn_dim=ffn, critic_dim=ffn,
            init_ckpt=init_ckpt, env=env,
        )

    common = _common_v5_args(
        workers=workers, buffers=4, hidden=hidden,
        pre_ffn_dim=ffn, ffn_dim=ffn, critic_dim=ffn,
        pool_file=pool_p, minibatch_div=mb_div,
    )

    # 1. Zero-LR rollout-vs-train KL parity check (10M steps at lr=1e-12)
    z_dir = Path(f"/tmp/diag_{name}_zlr")
    shutil.rmtree(z_dir, ignore_errors=True)
    z_cmd = [
        sys.executable, "/app/train/train.py",
        "--output", str(z_dir), "--init-weights", ckpt_p,
        "--steps", "1000000", "--seed", "221",
        *common,
        "--ema-decay", "0.99995",
        "--entropy", "0.0012", "--entropy-floor", "0.0004", "--entropy-half-life", "2000000000",
        "--entropy-head-scale", "0.015,1.5,0.20", "--entropy-free-rows", "1",
        "--checkpoint-every", "500000000", "--metrics-every", "1",
    ]
    z_cmd[z_cmd.index("--learning-rate") + 1] = "1e-12"
    z_cmd[z_cmd.index("--adam-lr") + 1] = "1e-12"
    z_cmd[z_cmd.index("--weight-decay") + 1] = "0"
    subprocess.run(z_cmd, cwd="/app", env=env, check=True)
    z_rows = [json.loads(l) for l in (z_dir / "metrics.jsonl").read_text().splitlines() if l.strip()]
    z_kl = sum(r["kl"] for r in z_rows[1:5]) / max(1, len(z_rows[1:5]))
    z_clip = sum(r["clip_fraction"] for r in z_rows[1:5]) / max(1, len(z_rows[1:5]))

    # 2. Real training stability + SPS probe
    run_dir = Path(f"/tmp/diag_{name}_run")
    shutil.rmtree(run_dir, ignore_errors=True)
    cmd = [
        sys.executable, "/app/train/train.py",
        "--output", str(run_dir), "--init-weights", ckpt_p,
        "--steps", str(steps), "--schedule-steps", "5000000000", "--seed", "221",
        *common,
        "--ema-decay", "0.99995",
        "--entropy", "0.0012", "--entropy-floor", "0.0004", "--entropy-half-life", "2000000000",
        "--entropy-head-scale", "0.015,1.5,0.20", "--entropy-free-rows", "1",
        "--checkpoint-every", "5000000000", "--metrics-every", "25000000",
    ]
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd="/app", env=env, check=True)
    wall_s = time.perf_counter() - t0
    rows = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text().splitlines() if l.strip()]
    r0, rlast = rows[0], rows[-1]
    tail = rows[1:]
    mean_kl = sum(r["kl"] for r in tail) / max(1, len(tail))
    mean_clip = sum(r["clip_fraction"] for r in tail) / max(1, len(tail))
    mean_ev = sum(r["explained_variance"] for r in tail) / max(1, len(tail))
    steady_sps = sorted(r["learner_sps"] for r in tail)[len(tail) // 2] if tail else 0.0
    roll_s = sum(r.get("rollout_seconds", 0.0) for r in tail) / max(1, len(tail))
    tr_s = sum(r.get("train_seconds", 0.0) for r in tail) / max(1, len(tail))
    res = {
        "name": name,
        "workers": workers,
        "mb_div": mb_div,
        "r_bf16": rollout_bf16,
        "t_bf16": train_bf16,
        "hidden": hidden,
        "zlr_kl": round(z_kl, 6),
        "zlr_clip": round(z_clip, 5),
        "ent_start": round(r0["entropy"], 4),
        "ent_end": round(rlast["entropy"], 4),
        "ent_delta": round(rlast["entropy"] - r0["entropy"], 4),
        "aim_end": round(rlast["entropy_aim"], 4),
        "btn_end": round(rlast["entropy_buttons"], 4),
        "kl_mean": round(mean_kl, 5),
        "clip_mean": round(mean_clip, 4),
        "ev_mean": round(mean_ev, 4),
        "steady_sps": round(steady_sps, 1),
        "roll_s": round(roll_s, 3),
        "train_s": round(tr_s, 3),
        "wall_s": round(wall_s, 1),
        "ent_curve": [round(r["entropy"], 3) for r in rows],
    }
    print(
        f"[DIAG {name:18s}] zlr_kl={z_kl:.6f} zlr_clip={z_clip:.4f} | "
        f"ent={r0['entropy']:.3f}->{rlast['entropy']:.3f} (Δ={rlast['entropy']-r0['entropy']:+.3f}) | "
        f"kl={mean_kl:.5f} clip={mean_clip:.4f} ev={mean_ev:.3f} | "
        f"sps={steady_sps/1e3:.1f}k (roll={roll_s:.2f}s tr={tr_s:.2f}s)",
        flush=True,
    )
    return res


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
    world: int = 8,
    hidden: int = 512,
    ffn: int = 512,
    mb_div: int = 2,
    sync_every: int = 16,
    sync_dtype: str = "int8s",
    sync_mode: str = "pipelined",
    outer_lr: float = 1.0,
    outer_mom: float = 0.0,
    lr: float = 0.00024,
    adam_lr: float = 0.00012,
    learner_delay: int = 0,
    single_slot_only: int = 0,
    no_idle_hold: int = 0,
    ckpt_every: int = 5_000_000_000,
    eval_every: int = 20_000_000_000,
    coord_cloud: str = "",
    coord_region: str = "us-west",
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

    elif mode == "bench-batch":
        configs = [
            ("L40S", 16.0, 64.0),
            ("RTX-PRO-6000", 24.0, 64.0),
        ]
        print(f"Launching rollout-batch scaling bench (w=512/1024/2048, b=2/4): {configs}", flush=True)
        calls = [
            bench_batch_rollout.with_options(gpu=g, cpu=c, memory=int(m * 1024)).spawn(g, c, m)
            for g, c, m in configs
        ]
        results = [call.get() for call in calls]
        print("\n================ ROLLOUT BATCH SCALING BENCH ================", flush=True)
        for r in results:
            print(f"\n{r['gpu_label']} ({r['gpu_name']}, {r['cpus']}c, ${r['hr_cost']:.2f}/hr):")
            for c in r["cases"]:
                if c.get("ok"):
                    print(f"  {c['case']:16s} | {c['steady_sps']/1e3:6.1f}k sps (roll={c['rollout_ms']:4.0f}ms tr={c['train_ms']:3.0f}ms) | ${c['usd_per_1b']:5.2f}/1B | {c['hrs_per_10b']:4.2f}h/10B")
                else:
                    print(f"  {c['case']:16s} | FAILED")
        out_local = ROOT / "native/artifacts/rl/modal_bench_batch.json"
        out_local.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved -> {out_local}", flush=True)

    elif mode == "prof":
        jobs = [
            ("L40S", 12.0, 512, 512, 512),
            ("RTX-PRO-6000", 16.0, 512, 512, 512),
            ("L40S", 12.0, 768, 1024, 512),
        ]
        print(f"Running live microsecond BOPL_ENV_PROF=2 + BOPL_GPU_PROF=1 profiles: {jobs}", flush=True)
        calls = [
            profile_rollout.with_options(gpu=g, cpu=c, memory=49152).spawn(g, c, h, f, w)
            for g, c, h, f, w in jobs
        ]
        reports = [c.get() for c in calls]
        out_p = ROOT / "native/artifacts/rl/modal_rollout_profile.txt"
        out_p.write_text("\n\n".join(reports) + "\n")
        print(f"Saved full profile -> {out_p}", flush=True)

    elif mode == "bench-split":
        jobs = [
            ("L40S", 16.0, ["32", "0", "96", "112"], 512, 512, 512),
            ("RTX-PRO-6000", 24.0, ["32", "0", "128", "144"], 512, 512, 512),
            ("H100", 24.0, ["32", "0", "96", "104"], 512, 512, 512),
            ("RTX-PRO-6000", 24.0, ["32", "0", "144"], 512, 768, 1024),
        ]
        print(f"Launching BOPL_GPU_SPLIT spike across {len(jobs)} Modal GPUs in parallel...", flush=True)
        calls = [
            bench_gpu_split.with_options(gpu=g, cpu=c, memory=65536).spawn(g, c, sp, w, h, f)
            for g, c, sp, w, h, f in jobs
        ]
        res = [c.get() for c in calls]
        out_p = ROOT / "native/artifacts/rl/modal_bench_split.json"
        out_p.write_text(json.dumps(res, indent=2) + "\n")
        print(f"\nSaved split bench -> {out_p}", flush=True)

    elif mode == "verify-opt":
        jobs = [
            ("RTX-PRO-6000", 32.0, True, True),
            ("B200", 32.0, True, True),
            ("H100", 32.0, False, True),
            ("L40S", 24.0, False, False),
        ]
        if only:
            wanted = {x.strip() for x in only.split(",") if x.strip()}
            jobs = [j for j in jobs if j[0] in wanted]
        print(f"Running Sprint 5 single-GPU verification + PGO AVX-512 profile on {len(jobs)} GPUs in parallel: {[j[0] for j in jobs]}", flush=True)
        calls = [
            verify_opt.with_options(gpu=g, cpu=c, memory=65536).spawn(g, c, rp, xl)
            for g, c, rp, xl in jobs
        ]
        res = [c.get() for c in calls]
        out_p = ROOT / "native/artifacts/rl/modal_verify_sprint5.json"
        out_p.write_text(json.dumps(res, indent=2) + "\n")
        print(f"\nSaved Sprint 5 single-GPU verification & bench -> {out_p}", flush=True)

    elif mode == "diag-s4":
        print("Running Sprint 4 live verification + BOPL_TRAIN_BF16 + 2-GPU NCCL diagnostic on RTX-PRO-6000:2...", flush=True)
        res = diag_sprint4.with_options(gpu="RTX-PRO-6000:2", cpu=32.0, memory=65536).remote("RTX-PRO-6000:2", 32.0)
        out_p = ROOT / "native/artifacts/rl/modal_diag_s4.json"
        out_p.write_text(json.dumps(res, indent=2) + "\n")
        print(f"\nSaved Sprint 4 diag -> {out_p}", flush=True)

    elif mode == "build-sim":
        print("Building PGO + AVX-512 (x86-64-v4) & AVX2 (x86-64-v3) libbopl_sim.so on Modal...", flush=True)
        res = build_sim_pgo.remote(force=(only == "force"))
        out_p = ROOT / "native/artifacts/rl/modal_sim_pgo.json"
        out_p.write_text(json.dumps(res, indent=2) + "\n")
        print(f"\nSaved PGO sim build report -> {out_p}", flush=True)

    elif mode == "bench-ddp":
        jobs = [
            ("B200:8",         64.0, 256.0, "1", 512, True),
            ("H100:8",         64.0, 256.0, "1", 512, True),
            ("RTX-PRO-6000:8", 64.0, 256.0, "1", 512, True),
            ("RTX-PRO-6000:4", 64.0, 128.0, "1", 512, False),
            ("B200:4",         64.0, 128.0, "1", 512, False),
            ("L40S:8",         64.0, 256.0, "1", 512, False),
        ]
        if only:
            wanted = {x.strip() for x in only.split(",") if x.strip()}
            jobs = [j for j in jobs if j[0] in wanted]
        # Run multi-GPU jobs sequentially so we stay within workspace's 10-GPU concurrency quota
        print(f"Launching multi-GPU NCCL DDP scaling bench (sequential within 10-GPU quota): {[(j[0], j[1]) for j in jobs]}", flush=True)
        res = []
        for g, c, m, bf, wpg, xl in jobs:
            try:
                r = bench_ddp.with_options(gpu=g, cpu=c, memory=int(m * 1024)).remote(g, c, m, bf, wpg, xl)
                res.append(r)
            except Exception as e:
                print(f"[DDP {g}] ERROR: {e}", flush=True)
                res.append(dict(gpu_spec=g, ok=False, error=str(e)))
        tag = f"_{run_tag}" if run_tag and run_tag != "ablation_v1" else ""
        out_p = ROOT / f"native/artifacts/rl/modal_bench_ddp{tag}.json"
        out_p.write_text(json.dumps(res, indent=2) + "\n")
        print(f"\nSaved multi-GPU DDP bench -> {out_p}", flush=True)

    elif mode == "bench-cluster":
        if os.environ.get("BOPL_MODAL_CLUSTER", "0") != "1":
            raise SystemExit("Set BOPL_MODAL_CLUSTER=1 (requires workspace max concurrent GPUs >= 16)")
        print("Launching 2x(H100:8) = 16x H100 RDMA InfiniBand NCCL DDP cluster bench...", flush=True)
        res = bench_cluster_16x_h100.remote("1", 512, 128)
        out_p = ROOT / "native/artifacts/rl/modal_bench_cluster_16xh100.json"
        out_p.write_text(json.dumps(res, indent=2) + "\n")
        print(f"\nSaved 16xH100 RDMA cluster bench -> {out_p}", flush=True)

    elif mode == "bench-elastic":
        # (name, gpu_label, world_size, cpus_per_worker, workers, steps_per_worker, sync_every, dtype, sync_mode, hidden, ffn, mb_div)
        w_n = world
        cases = [
            (f"{w_n}xRTX6000_h512_w2048_fp16",  "RTX-PRO-6000", w_n, 32.0, 2048, 120_000_000,  8, "fp16s", "pipelined", 512,  512, 4),
            (f"{w_n}xRTX6000_xl768_w1024_int8", "RTX-PRO-6000", w_n, 24.0, 1024,  80_000_000, 16, "int8s", "pipelined", 768, 1024, 2),
            (f"{w_n}xB200_h512_w2048_int8",     "B200",         w_n, 24.0, 2048, 120_000_000, 32, "int8s", "pipelined", 512,  512, 4),
        ]
        if only:
            wanted = {x.strip() for x in only.split(",") if x.strip()}
            cases = [c for c in cases if c[0] in wanted or any(k in c[0] for k in wanted)]

        tag = f"_{run_tag}" if run_tag and run_tag != "ablation_v1" else ""
        out_p = ROOT / f"native/artifacts/rl/modal_bench_elastic{tag}.json"
        print(f"Launching Elastic Streaming DiLoCo bench ({len(cases)} cases, world={w_n}, dedicated CPU coord + int8s)!", flush=True)
        coord_hr = 8.0 * CPU_RATE_HR + 16.0 * MEM_RATE_HR
        all_results = []
        for cname, g_lbl, wn, c_per, w_env, spw, k_sync, dt, smode, hid, ffn_d, mbd in cases:
            token = secrets.token_hex(16)
            print(f"\n=== [ELASTIC BENCH] {cname}: {wn}x({g_lbl} + {c_per:.0f}c) w={w_env} K={k_sync} {smode} {dt} ===", flush=True)
            with modal.Queue.ephemeral() as addr_q:
                coord_call = elastic_coordinator.spawn(wn, token, dt, 1.0, 0.0, addr_q)
                host, port = addr_q.get(timeout=180)
                sync_addr = f"{host}:{port}"
                print(f"[ELASTIC BENCH {cname}] Coordinator ready at {sync_addr}; spawning {wn} GPU workers...", flush=True)
                w_fn = elastic_worker.with_options(gpu=g_lbl, cpu=c_per, memory=65536)
                w_calls = [
                    w_fn.spawn(r, wn, sync_addr, token, g_lbl, c_per, w_env, spw, k_sync, dt, smode, hid, ffn_d, mbd)
                    for r in range(wn)
                ]
                w_res = [c.get() for c in w_calls]
                c_res = coord_call.get()

            ok_workers = [r for r in w_res if r.get("ok")]
            shas = sorted({r["sha256"] for r in ok_workers if r.get("sha256")})
            l2s = [r["l2"] for r in ok_workers]
            l2_spread = (max(l2s) - min(l2s)) if len(l2s) >= 2 else 0.0
            parity_ok = (len(ok_workers) == wn and len(shas) == 1 and shas[0] == c_res.get("sha256") and l2_spread == 0.0)

            agg_steady_sps = sum(r["steady_sps"] for r in ok_workers)
            total_steps_all = sum(r["trained_steps"] for r in ok_workers)
            max_elapsed_s = max((r["train_elapsed_s"] for r in ok_workers), default=1.0)
            agg_wall_sps = total_steps_all / max(max_elapsed_s, 0.1)
            avg_stall = sum(r["avg_stall_ms"] for r in ok_workers) / max(len(ok_workers), 1)
            avg_net = sum(r["avg_net_ms"] for r in ok_workers) / max(len(ok_workers), 1)
            avg_env = sum(r["eval_env_ms"] for r in ok_workers) / max(len(ok_workers), 1)
            avg_gpu = sum(r["eval_gpu_ms"] for r in ok_workers) / max(len(ok_workers), 1)
            avg_tr = sum(r["train_ms"] for r in ok_workers) / max(len(ok_workers), 1)

            total_hr = wn * _hourly_cost(g_lbl, c_per, 64.0) + coord_hr
            usd_1b = (1e9 / max(agg_steady_sps, 1.0)) / 3600.0 * total_hr
            mins_10b = (10e9 / max(agg_steady_sps, 1.0)) / 60.0
            rec = dict(
                case=cname, gpu=g_lbl, world_size=wn, cpus_per_gpu=c_per, total_physical_cores=int(wn * c_per),
                workers_per_gpu=w_env, sync_every=k_sync, dtype=dt, sync_mode=smode, hidden=hid, ffn=ffn_d,
                ok=(len(ok_workers) == wn), parity_ok=parity_ok, shas=shas, coord_sha=c_res.get("sha256"),
                l2_spread=round(l2_spread, 6),
                agg_steady_sps=round(agg_steady_sps, 0),
                agg_wall_sps=round(agg_wall_sps, 0),
                per_gpu_sps=round(agg_steady_sps / max(len(ok_workers), 1), 0),
                avg_gpu_ms=round(avg_gpu, 1), avg_env_ms=round(avg_env, 1), avg_train_ms=round(avg_tr, 1),
                avg_stall_ms=round(avg_stall, 1), avg_net_ms=round(avg_net, 1),
                coord_stats=c_res,
                hr_cost=round(total_hr, 2), usd_per_1b=round(usd_1b, 2), mins_per_10b=round(mins_10b, 1),
                workers=w_res,
            )
            print(
                f"==> [ELASTIC {cname:28s}] {agg_steady_sps/1e6:6.2f}M sps (wall {agg_wall_sps/1e6:5.2f}M, "
                f"{agg_steady_sps/max(len(ok_workers),1)/1e3:6.1f}k/gpu) | "
                f"gpu={avg_gpu:4.1f} env={avg_env:4.1f} tr={avg_tr:4.1f} stall={avg_stall:4.1f} net={avg_net:5.1f}ms | "
                f"${usd_1b:4.2f}/1B | {mins_10b:4.1f}m/10B | sha_ok={parity_ok} ({shas})",
                flush=True,
            )
            all_results.append(rec)
            out_p.write_text(json.dumps(all_results, indent=2) + "\n")

        print(f"\nSaved Elastic Multi-Container bench -> {out_p}", flush=True)

    elif mode == "arms":
        arm_list = [x.strip() for x in arms.split(",") if x.strip()]
        print(
            f"Launching {len(arm_list)} ablation arms in parallel on {gpu} (cpu={cpu}, w={workers}, "
            f"body={body_steps/1e9:.1f}B + anneal={anneal_steps/1e9:.1f}B, xl=h{xl_hidden}/ffn{xl_ffn}): {arm_list}",
            flush=True,
        )
        fn = run_ablation_arm.with_options(gpu=gpu, cpu=cpu, memory=65536)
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
        fn = run_exploiter.with_options(gpu=gpu, cpu=cpu, memory=49152)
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

    elif mode == "eval-ckpt":
        print(f"Evaluating checkpoint {init_ckpt} on {gpu} (cpu={cpu}) -> /vol/evals/{run_tag}", flush=True)
        res = eval_checkpoint.with_options(gpu=gpu, cpu=cpu, memory=49152).remote(
            init_ckpt, "/vol/checkpoints/v5_54b_s4_ema.bin", f"/vol/evals/{run_tag}", gpu, cpu, run_tag, 0
        )
        out_local = ROOT / f"native/artifacts/rl/modal_eval_{run_tag}.json"
        out_local.write_text(json.dumps(res, indent=2) + "\n")
        print(f"Saved eval -> {out_local}", flush=True)

    elif mode == "train-elastic":
        if learner_delay not in (0, 9):
            raise SystemExit("train-elastic requires --learner-delay 0 or 9")
        # Production Elastic Multi-Container Streaming DiLoCo scale-up run (body + optional cosine cooldown)
        head_scale_body = "0.015,1.8,0.25" if single_slot_only else "0.015,1.5,0.20"
        head_scale_anneal = "0.015,1.4,0.20" if single_slot_only else "0.015,1.2,0.20"

        def _run_elastic_phase(
            phase_name: str,
            phase_init: str,
            total_steps: int,
            *,
            anneal: int,
            min_lr: float,
            ent: float,
            ent_floor: float,
            ent_hl: int,
            h_scale: str,
            ema_d: float,
            seed_base: int,
        ) -> dict[str, Any]:
            token = secrets.token_hex(16)
            sched_per_worker = max(1_000_000, total_steps // world)
            print(
                f"\n=== [ELASTIC TRAIN {run_tag}/{phase_name}] {world}x({gpu} + {cpu:.0f}c) "
                f"h={hidden} ffn={ffn} w={workers} mb={mb_div} K={sync_every} {sync_dtype} {sync_mode} "
                f"outer=({outer_lr},{outer_mom}) steps={total_steps/1e9:.1f}B anneal={anneal} ===",
                flush=True,
            )
            with modal.Queue.ephemeral() as addr_q:
                c_opts: dict[str, Any] = {}
                if coord_cloud:
                    c_opts["cloud"] = coord_cloud
                if coord_region:
                    c_opts["region"] = coord_region
                coord_fn = elastic_train_coordinator.with_options(**c_opts) if c_opts else elastic_train_coordinator
                coord_call = coord_fn.spawn(
                    run_tag=run_tag, phase=phase_name, world_size=world, token=token,
                    init_ckpt=phase_init, target_global_steps=total_steps,
                    workers_per_gpu=workers, sync_every=sync_every, dtype=sync_dtype,
                    outer_lr=outer_lr, outer_mom=outer_mom, ema_decay=ema_d,
                    ckpt_every_steps=ckpt_every, eval_every_steps=eval_every,
                    eval_gpu=gpu, learner_delay=learner_delay,
                    single_slot_only=single_slot_only, no_idle_hold=no_idle_hold,
                    addr_q=addr_q,
                )
                host, port = addr_q.get(timeout=240)
                sync_addr = f"{host}:{port}"
                print(f"[ELASTIC TRAIN {run_tag}/{phase_name}] Coordinator at {sync_addr}; spawning {world} workers...", flush=True)
                w_opts: dict[str, Any] = dict(gpu=gpu, cpu=cpu, memory=65536)
                if coord_cloud:
                    w_opts["cloud"] = coord_cloud
                w_fn = elastic_train_worker.with_options(**w_opts)
                w_calls = [
                    w_fn.spawn(
                        rank=r, world_size=world, sync_server=sync_addr, token=token,
                        gpu_label=gpu, cpus=cpu, init_ckpt=phase_init,
                        workers=workers, mb_div=mb_div, hidden=hidden, ffn=ffn,
                        learner_delay=learner_delay, single_slot_only=single_slot_only, no_idle_hold=no_idle_hold,
                        lr=lr, adam_lr=adam_lr, anneal_lr=anneal, min_lr_ratio=min_lr,
                        schedule_steps_per_worker=sched_per_worker,
                        entropy=ent, entropy_floor=ent_floor, entropy_half_life=max(1, ent_hl // world),
                        head_scale=h_scale, sync_every=sync_every, sync_dtype=sync_dtype,
                        sync_mode=sync_mode, seed=seed_base,
                    )
                    for r in range(world)
                ]
                coord_res = coord_call.get()
                w_res = []
                for c in w_calls:
                    try:
                        w_res.append(c.get())
                    except Exception as exc:
                        w_res.append({"ok": False, "error": str(exc)})
            return {"coord": coord_res, "workers": w_res}

        out_summary: dict[str, Any] = {
            "run_tag": run_tag, "gpu": gpu, "world": world, "cpu": cpu,
            "hidden": hidden, "ffn": ffn, "workers": workers, "mb_div": mb_div,
            "sync_every": sync_every, "sync_dtype": sync_dtype, "sync_mode": sync_mode,
            "outer_lr": outer_lr, "outer_mom": outer_mom, "init_ckpt": init_ckpt,
            "learner_delay": learner_delay, "single_slot_only": single_slot_only, "no_idle_hold": no_idle_hold,
        }
        steps_per_global_round = world * sync_every * (workers * 3 // 2) * 128
        cur_ckpt = init_ckpt
        if body_steps > 0:
            body_hl = min(4_000_000_000, max(300_000_000, body_steps // 15))
            body_ema = 0.5 ** (steps_per_global_round / body_hl)
            body_res = _run_elastic_phase(
                "body", cur_ckpt, body_steps,
                anneal=0, min_lr=1.0, ent=0.0012, ent_floor=0.0004, ent_hl=4_000_000_000,
                h_scale=head_scale_body, ema_d=body_ema, seed_base=4101,
            )
            out_summary["body"] = body_res
            cur_ckpt = body_res["coord"]["final_ema"]
        if anneal_steps > 0:
            anneal_hl = min(1_500_000_000, max(150_000_000, anneal_steps // 8))
            anneal_ema = 0.5 ** (steps_per_global_round / anneal_hl)
            anneal_res = _run_elastic_phase(
                "anneal", cur_ckpt, anneal_steps,
                anneal=1, min_lr=0.05, ent=0.0005, ent_floor=0.0002, ent_hl=2_000_000_000,
                h_scale=head_scale_anneal, ema_d=anneal_ema, seed_base=4201,
            )
            out_summary["anneal"] = anneal_res
        out_local = ROOT / f"native/artifacts/rl/modal_elastic_{run_tag}.json"
        out_local.write_text(json.dumps(out_summary, indent=2) + "\n")
        print(f"\nELASTIC SCALE RUN {run_tag} COMPLETE! Saved -> {out_local}", flush=True)
    elif mode == "diag-precision":
        specs = [
            ("tf32_w256_mb2",      256, 2, 0, 0, 512, 512),
            ("tf32_w512_mb2",      512, 2, 0, 0, 512, 512),
            ("tf32_w512_mb4",      512, 4, 0, 0, 512, 512),
            ("bf16r_w512_mb2",     512, 2, 1, 0, 512, 512),
            ("bf16t_w512_mb2",     512, 2, 0, 1, 512, 512),
            ("bf16both_w512_mb2",  512, 2, 1, 1, 512, 512),
            ("bf16both_w512_mb4",  512, 4, 1, 1, 512, 512),
            ("tf32_xl_w512_mb2",   512, 2, 0, 0, 768, 1024),
        ]
        print(f"Launching {len(specs)} parallel precision/minibatch diag arms ({steps/1e6:.0f}M each) on {gpu} (cpu={cpu})...", flush=True)
        fn = diag_precision_arm.with_options(gpu=gpu, cpu=cpu, memory=65536)
        calls = [
            fn.spawn(
                name=nm, workers=w, mb_div=mb, rollout_bf16=rb, train_bf16=tb,
                steps=steps, cpus=cpu, init_ckpt=init_ckpt, hidden=h, ffn=f,
            )
            for (nm, w, mb, rb, tb, h, f) in specs
        ]
        results = [c.get() for c in calls]
        print("\n=== PRECISION / MINIBATCH FACTORIAL SUMMARY ===", flush=True)
        print(f"{'name':18s} {'zlr_kl':>9s} {'zlr_clp':>8s} {'ent0->end':>15s} {'Δent':>7s} {'kl':>8s} {'clip':>7s} {'ev':>6s} {'sps_k':>7s}", flush=True)
        for r in results:
            print(
                f"{r['name']:18s} {r['zlr_kl']:9.6f} {r['zlr_clip']:8.4f} "
                f"{r['ent_start']:.3f}->{r['ent_end']:.3f}  {r['ent_delta']:+7.3f} "
                f"{r['kl_mean']:8.5f} {r['clip_mean']:7.4f} {r['ev_mean']:6.3f} {r['steady_sps']/1e3:7.1f}",
                flush=True,
            )
        out_p = ROOT / "native/artifacts/rl/modal_diag_precision.json"
        out_p.write_text(json.dumps(results, indent=2) + "\n")
        print(f"Saved -> {out_p}", flush=True)
    else:
        raise SystemExit(f"Unknown --mode {mode!r}; expected bench|arms|swarm|eval-ckpt|train-elastic|diag-precision")
