"""Build Bopl's C environment with the pinned upstream PufferLib binding.

Run with the RL virtualenv Python. CUDA builds target RTX 5070 (sm_120).
"""
import argparse
from pathlib import Path
import os
import shutil
import subprocess
import sysconfig

import pybind11

HERE = Path(__file__).resolve().parent
# bopl_rl.c/.h are the C ABI both simulator backends sit behind; they live with
# the simulator, not with either consumer.
ABI = HERE.parent / "sim/abi"
REVISION = "42f70d6932c30ac977736f861006809c50168ba9"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
parser.add_argument("--binding-only", action="store_true", help="Reuse the existing CUDA object when only environment code changed")
parser.add_argument("--cuda-host-compiler", default=shutil.which("g++-15") or shutil.which("g++") or "g++")
parser.add_argument("--cuda-arch", default="native", help="nvcc -arch target (default: native; e.g. sm_120, sm_90, sm_89, sm_80)")
parser.add_argument("--cpu-arch", default="native", help="clang -march target for binding.c (default: native)")
parser.add_argument("--puffer", type=Path, default=HERE.parent / "native/artifacts/rl/dependencies" / f"PufferLib-{REVISION}")
args = parser.parse_args()
source = args.puffer.resolve()
out = HERE.parent / "native/artifacts/rl"
out.mkdir(parents=True, exist_ok=True)
# Keep the pinned dependency tree unchanged. Upstream dereferences a null
# graph array during teardown when cudagraphs=-1; apply the small fix only
# in this generated compilation directory.
overlay = out / "puffer-overlay"
shutil.copytree(source / "src", overlay, dirs_exist_ok=True)
subprocess.run(["patch", "-p1", "-i", str(HERE / "pufferlib-close.patch")], cwd=overlay, check=True)
# Bopl trainer semantics on top of the pinned trainer: episode-boundary
# resets of the MinGRU state (rollout and training scan), training
# sequences start from the real rollout-start state, learner-only replay
# sampling, no reward clamp, per-head entropy / gradient-norm / advantage
# statistics, the --ema-decay weight average (ema_weights, save_ema), the bopl branch of create_custom_encoder (BOPL_NATIVE_ENCODER
# = linear|set selects bopl_set_encoder.cu, found via the -I below), per-bank
# rollout graph branches with per-stream cuBLAS handles, and the rollout env
# pool in vecenv.h (persistent work-stealing workers and futex handshakes in
# place of the per-step OpenMP fork/join and the spinning stream sync;
# binding.c compiles vecenv.h, so it too builds against the overlay). See pufferlib-bopl.patch (generated with
# diff -ruN against the pristine overlay: cd artifacts/rl && diff -ruN
# pristine-src puffer-overlay).
subprocess.run(["patch", "-p1", "-i", str(HERE / "pufferlib-bopl.patch")], cwd=overlay, check=True)
# binding.c holds the observation writer (bopl_puffer.h). Clang with
# -march=znver4 runs it 11% faster than gcc -O3 under a busy env pool (the
# lite writer 22%); -ffp-contract=off keeps it exact (no FMA contraction;
# same env_bench hash). The trainer only runs on the PowerSpec's Zen 4. No
# -fopenmp: clang's OpenMP needs libomp, the extension links gcc's libgomp, and
# the one parallel loop left (the single-buffer cpu_step/gpu_step fallback,
# not the trainer's env pool) runs serially to the same result.
binding_cc = shutil.which("clang") or shutil.which("cc") or "cc"
subprocess.run([binding_cc, "-O3", f"-march={args.cpu_arch}", "-ffp-contract=off", "-fPIC", "-DPRECISION_FLOAT",
                "-I" + str(overlay), "-I" + str(ABI), "-c", str(HERE / "binding.c"), "-o", str(out / "bopl_binding.o")],
               check=True)
subprocess.run(["cc", "-O3", f"-march={args.cpu_arch}", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fPIC", "-c",
                str(ABI / "bopl_rl.c"), "-o", str(out / "bopl_rl.o")], check=True)
target = source / "pufferlib" / ("_C" + sysconfig.get_config_var("EXT_SUFFIX"))


def link(command, output):
    """Link to a temporary path, then rename over `output`: a running trainer or
    evaluator keeps the old inode mapped (GNU ld unlinks and recreates the output
    too, but that is the linker's habit, not a guarantee); an in-place
    truncation would crash it."""
    temporary = output.with_name(output.name + ".tmp")
    subprocess.run([*command, "-o", str(temporary)], check=True)
    os.replace(temporary, output)


if args.device == "cuda":
    import numpy
    purelib = Path(sysconfig.get_path("purelib"))
    nvidia = purelib / "nvidia"
    nvcc_candidates = [
        nvidia / "cu13/bin/nvcc",
        nvidia / "cu12/bin/nvcc",
        nvidia / "cuda_nvcc/bin/nvcc",
        Path("/usr/local/cuda/bin/nvcc"),
    ]
    if shutil.which("nvcc"):
        nvcc_candidates.append(Path(shutil.which("nvcc")))
    nvcc = next((p for p in nvcc_candidates if p.exists()), None)
    if nvcc is None:
        raise SystemExit("nvcc not found in venv nvidia/* or /usr/local/cuda")
    cuda = nvcc.parent.parent
    inc_candidates = [
        overlay, source / "src", HERE, Path(sysconfig.get_path("include")), Path(pybind11.get_include()),
        Path(numpy.get_include()), cuda / "include", Path("/usr/local/cuda/include"),
    ]
    if nvidia.exists():
        inc_candidates += sorted(nvidia.glob("*/include"))
    includes = list(dict.fromkeys(p for p in inc_candidates if p.exists()))
    if args.binding_only:
        # The CUDA object compiles bindings.cu -> pufferlib.cu -> bopl_aim.h, bopl_rollout.cu,
        # ocean.cu -> bopl_set_encoder.cu, plus the two overlay patches. Refuse to relink a
        # stale one rather than ship a binding whose kernels predate their sources.
        cuda_object = out / "puffer_cuda.o"
        cuda_sources = [HERE / name for name in ("bopl_shared_actor.cuh", "bopl_rollout.cu", "bopl_rollout_v4.cu", "bopl_set_encoder.cu", "bopl_v4.cu", "bopl_layout_v4.h", "bopl_aim.h",
                                                  "bopl_layout.h", "bopl_obs_pack.h", "bopl_rays_v4.h", "pufferlib-close.patch", "pufferlib-bopl.patch")]
        if not cuda_object.exists():
            raise SystemExit(f"--binding-only: {cuda_object} does not exist; run a full build")
        newer = [path.name for path in cuda_sources if path.stat().st_mtime > cuda_object.stat().st_mtime]
        if newer:
            raise SystemExit(f"--binding-only: {cuda_object} is older than {newer}; run a full build")
    else:
        subprocess.run([str(nvcc), "-O3", "-std=c++17", f"-arch={args.cuda_arch}", "-ccbin", args.cuda_host_compiler,
                        "-Xcompiler=-fPIC,-fopenmp", "-DPRECISION_FLOAT", "-DENV_NAME=bopl",
                        "-DOBS_TENSOR_T=FloatTensor", *["-I" + str(path) for path in includes],
                        "-c", str(overlay / "bindings.cu"), "-o", str(out / "puffer_cuda.o")], check=True)

    lib_candidates = [cuda / "lib", cuda / "lib64", Path("/usr/local/cuda/lib64"), Path("/usr/lib64-nvidia"), Path("/usr/lib/x86_64-linux-gnu")]
    if nvidia.exists():
        lib_candidates = [cuda / "lib", nvidia / "cudnn/lib", nvidia / "nccl/lib"] + sorted(nvidia.glob("*/lib")) + lib_candidates
    libraries = list(dict.fromkeys(p for p in lib_candidates if p.exists()))
    preferred = [
        ("libcudart.so.13", "libcudart.so.*"),
        ("libcublas.so.13", "libcublas.so.*"),
        ("libcublasLt.so.13", "libcublasLt.so.*"),
        ("libcusolver.so.12", "libcusolver.so.*"),
        ("libcurand.so.10", "libcurand.so.*"),
        ("libcudnn.so.9", "libcudnn.so.*"),
        ("libnccl.so.2", "libnccl.so.*"),
    ]
    links = []
    for exact, glob_pat in preferred:
        found = next((p / exact for p in libraries if (p / exact).exists()), None)
        if found is None:
            for p in libraries:
                matches = sorted(m for m in p.glob(glob_pat) if m.is_file() or m.is_symlink())
                if matches:
                    found = matches[0]
                    break
        if found is None:
            raise SystemExit(f"Could not locate {exact} (or {glob_pat}) in {libraries}")
        links.append(str(found))
    # The GPU writer of the v4 terrain and rays (bopl_rays_v4.cu): its own object
    # so -fmad=false (no FMA contraction, as in the CPU writer it matches bit
    # for bit) leaves the policy's kernels alone. Rebuilt every time (seconds).
    subprocess.run([str(nvcc), "-O3", "-std=c++17", f"-arch={args.cuda_arch}", "-fmad=false", "-ccbin", args.cuda_host_compiler,
                    "-Xcompiler=-fPIC", "-I" + str(HERE), "-I" + str(ABI), "-I" + str(cuda / "include"),
                    "-c", str(HERE / "bopl_rays_v4.cu"), "-o", str(out / "bopl_rays.o")], check=True)
    link(["c++", "-shared", "-fPIC", "-fopenmp", str(out / "puffer_cuda.o"), str(out / "bopl_rays.o"),
          str(out / "bopl_binding.o"), str(out / "bopl_rl.o"), *links,
          *["-L" + str(path) for path in libraries],
          *["-Wl,-rpath," + str(path) for path in libraries], "-l:libnvidia-ml.so.1",
          # Driver API: the trainer partitions the GPU between rollout and
          # training streams with green contexts (pufferlib.cu bopl_gpu_split_init).
          "-l:libcuda.so.1",
          "-lm", "-lpthread"], target)
else:
    # binding.c includes the shared vecenv implementation, whose GPU entrypoints
    # leave CUDA runtime references in the object even when the CPU backend never
    # calls them. Link the pinned runtime so the CPU extension can be imported.
    cuda_runtime = (Path(sysconfig.get_path("purelib")) / "nvidia/cu13/lib/libcudart.so.13").resolve()
    if not cuda_runtime.exists():
        raise SystemExit(f"CPU binding requires the pinned CUDA runtime at {cuda_runtime}")
    subprocess.run(["c++", "-O3", "-std=c++17", "-fPIC", "-fopenmp", "-DPRECISION_FLOAT", "-DENV_NAME=bopl",
                "-DOBS_TENSOR_T=FloatTensor", "-I" + str(overlay), "-I" + str(source / "src"),
                "-I" + sysconfig.get_path("include"), "-I" + pybind11.get_include(),
                    "-c", str(source / "src/bindings_cpu.cpp"), "-o", str(out / "puffer_cpu.o")], check=True)
    link(["c++", "-shared", "-fPIC", "-fopenmp", str(out / "puffer_cpu.o"),
          str(out / "bopl_binding.o"), str(out / "bopl_rl.o"), str(cuda_runtime),
          "-Wl,-rpath," + str(cuda_runtime.parent), "-lm", "-lpthread"], target)
# The research library carries the CPU policy evaluator for decision-time search
# (bopl_search.h), as the Makefile's research target builds it; without
# policy_eval.c every eval/environment.py load fails on bopl_policy_eval_close.
# Only the evaluator gets -ffast-math: the observation code must round as the trainer's does.
subprocess.run(["cc", "-O3", "-std=gnu11", f"-march={args.cpu_arch}", "-ffast-math", "-fPIC", "-c", "-I" + str(source / "src"),
                "-I" + str(HERE), str(HERE / "policy_eval.c"), "-o", str(out / "bopl_research_policy.o")], check=True)
link(["cc", "-O3", "-std=c11", f"-march={args.cpu_arch}", "-fPIC", "-shared", "-I" + str(ABI), str(HERE / "eval_binding.c"),
      str(ABI / "bopl_rl.c"), str(out / "bopl_research_policy.o"), "-lm", "-lpthread"], out / "libbopl_research.so")
(out / "bopl_research_policy.o").unlink()
# policy_eval.c is the CPU forward pass evaluate.py / the pool rater load through
# native_policy.py; it shares the head layout with the trainer, so rebuild it in
# lockstep (overnight-7 lost 4 trials to a stale copy missing _create_aim).
# -ffp-contract=off: no FMA, so the vectorised fast path rounds as the plain loops do.
link(["cc", "-O3", "-std=gnu11", f"-march={args.cpu_arch}", "-ffp-contract=off", "-fPIC", "-shared", "-I" + str(source / "src"),
      str(HERE / "policy_eval.c"), "-lm"], out / "libbopl_policy_eval.so")
shutil.copyfile(HERE / "bopl.ini", source / "config/bopl.ini")
print(target)
