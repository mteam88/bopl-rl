# Native Mac policy check · December 12, 2026

**The fresh, uninstalled arm64 shim reproduced all 18,368 Linux input packets on four synthetic D0 trajectories.** All 4,592 sampled `(aim, buttons, hold)` decisions and masks matched. This isolates checkpoint inference; it does **not** certify the installed Mac player or measure strength. [Report and hashes](report.json).

| Bot kit | Forced bot seat | Decisions | Active packets | Mac packet mismatches |
| --- | ---: | ---: | ---: | ---: |
| 2,4,14 | 1 | 433 | 1,732 | 0 |
| 2,4,14 | 2 | 532 | 2,128 | 0 |
| Roll / Beam / Platform | 1 | 1,787 | 7,148 | 0 |
| Roll / Beam / Platform | 2 | 1,840 | 7,360 | 0 |

## What was compared

- Rebuilt the normal Linux `agent` and macOS `agent-mac` targets from the same staged sources. Original archived `renew_ab/direct_12401/checkpoints/policy-032768000.bin` (~32.8M physical decisions) and sidecar, **not** the 142B bot. Both clock fields zero, repeat 4, 240 neutral warmup ticks, single-slot renewable actions, no search.
- Linux q32 regenerated the synthetic gamepad paths from [seat_runtime](../seat_runtime/README.md) on map 0, world seed 25117179, sampler seed 1234. Each closed-loop run reached a natural terminal on the expected tick and reproduced the corresponding historical Linux trace SHA-256. The trace hashes use the *expected* D0 encoder origin `floor(e/4)*4` plus measured decisions and packets; this does **not** independently instrument encoder age. Rust placeholder identity remains unverified.
- Fed each fixed, serialized pre-tick state plus the terminal state to `bopl_agent_tick_bytes` on both hosts. Each library sampled independently and retained its own recurrent and input history; no teacher forcing. Mac ran **no world**. Both returned terminal status with neutral output all four times. A one-byte-short initial record was rejected (`-2`); a separate handle assigned the wrong seat differed on the very first packet on all four legs. This latter control changes both perspective and sampler stream. A second Linux-only build and replay matched the fixture receipt, shim hash and all comparison fields.
- CPU float32, evaluator only `-O3 -ffast-math` with fast contraction. GCC 16.2 `-march=native` resolved to `znver4` (AVX2/AVX-512F/FMA); Apple clang 21 `-mcpu=native` resolved to `apple-m4` (NEON/FMA). These are compiler targets, not instruction counts. **Not bitwise parity:** 19/4,592 encoded observations differed (max absolute difference 5.96e−8); every decoder row (277 logits plus value) differed (max 3.82e−6). Other seeds, longer sequences or other weights can sample differently. The script's 1e−6 observation / 1e−4 decoder limits are post-pilot regression alarms, not guarantees of action equivalence.
- Mac decision calls, including Python ctypes boundary: median 218 µs, p99 241 µs, maximum 323 µs. This is a serial offline probe on AC power, not Unity frame, input-to-screen or deadline timing. No bridge, signing, shadow, live wire producer, physical device or human involved. See [remaining deployment gaps](../mac_runtime/README.md).

## Reproduce

Run from this Linux repo with the pilot, q32, research library, pinned PufferLib header and local venv available, no `BOPL_*` overrides. Both commands print JSON; the Mac run requires Matthew's SSH alias `mac`, on AC, with Apple developer tools and Python ≥3.10.

```bash
taskset -c 10 nice -n 15 bash train/research/mac_native/run.sh --local
taskset -c 10 nice -n 15 bash train/research/mac_native/run.sh --mac
```

`--mac` first runs the Linux checks, then streams one compressed archive of required C sources/headers, Makefile, verifier, pilot with sidecar, and synthetic wire/reference data to a private temporary directory. Scratch is removed on normal exit on both hosts. No installed files or Mac checkout required. Only aggregate receipts and timings should be retained; do not commit scratch files. Timings and compiled binary hashes may change with toolchain or environment. `fixture.legs[].sha256` covers the full reference file, including packets, masks, observation and decoder bytes, not just the game state.
