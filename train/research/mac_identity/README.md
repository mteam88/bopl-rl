# Shadow identity: fresh Linux differential · 2026-12-12

**Keep the gate closed.** The post-split label is reproducible and a freshly compiled q32 backend matches the freshly compiled headless C# simulator on these development games. Neither result authenticates a Mac build. No admission change, source override, archive edits, Unity launch, or Mac deployment.

## What passed

- [Provenance](provenance.json): recomputed both Git manifests from regular files under `Assets`, `Packages`, `ProjectSettings` using SHA-256 of compact sorted JSON of path → SHA-256. The old `d0562ac8…` had 5,199 files; the new `830b5767…` has 5,181. Every shared file matches. The 18 omitted entries (nine scripts with metadata) are all in `bridge/`, including `StockRespawn.cs`. Four scripts differ from the old **pin**; all 18 match the final unsplit **checkout**. All 131 reference exports also match the latter.
- [Differential](differential.json): 14/14 completed December 11 games matched in natural end tick and winner; **16,557/16,557** state pairs matched byte for byte (51,725,416 bytes per stream). This includes reset after 240 verified neutral inputs, every tick through terminal, all active player, entity, slime and telemetry rows, and 3,526 states with creator flags in rounds 1 and 2. The [previous mismatch](../clock_residual/README.md) on the September .NET binary does not reproduce. Flipping only the candidate's jump bit on the first step of a separate negative control caused an immediate mismatch (episode tick 1, byte 648). Both JSON reports reproduced identically on a second pass with the same binaries.
- The existing [default Linux gate probe](../mac_runtime/shadow_gate.json) exactly reproduced its decisions with **both** the earlier and fresh q32: refused 14/14 new setups, admitted 1/1 genuine September setup. This checks admission, not synchronization. The differential is a separate backend test. It requires checksum, file cohort, journal, resource and .NET source/catalog agreement. Rust reports its two expected placeholders and receives the same reset config and angle/button steps, not the human archive. No policy inference or clock manipulation. Both backends use pickups and training form export off, recording on, shadow episode limit 2,160,000.

## What remains unverified

1. **Label ≠ build.** `ReplaySession.SourceHash` reads a resource, not a digest of the compiled assembly. Relative to the final unsplit checkout, resolving the bridge at original paths yields 7 additions, 11 changed files, no removals; these include `Player`, `Updater`, `RlAgent` and `RlObservation`. The Unity observation writer differs from the headless one in per-world storage, match K/D rebasing and simulation time on hitstop. The fresh NativeAOT publish also emitted reflection/trimming warnings. This test compared headless worlds, not recorded live state bytes.
2. **Gate ≠ identity proof.** `train/bopl_shadow.c` reads the source field then skips the catalog; Rust's placeholder IDs do not distinguish q32 from f64 or identify its export. A source allowlist edit alone would not bind the backend to this test. [Prior Mac inventory](../mac_runtime/installed.json) found no installed q32, an old shim pin and a nonzero-delay sidecar. The journal lacks historical assembly hashes. This is a shadow/search issue, not a prerequisite for ordinary policy inference.
3. **Coverage ≠ strength.** One session, 12 maps, only 10 distinct initial ability IDs across players, one bot seat, no alternate stock settings. The 16,557 correlated states are not independent trials. No holdout or human-strength claim.

## Next falsifiable test before any release

Freeze a new development build, including the resolved game + bridge, signed installed assembly/shim, catalog, export/settings, q32 build mode and binary hashes. Check a disjoint, preregistered challenge corpus across maps, kits, long rounds, Drill, creator objects, hitstop and round resets. Compare every live wire state and end; retain all failures and first differences. For admission require a reviewed exact build tuple with negative tests for wrong label, catalog, backend, flags and corrupt setup. Only then test the signed Mac package on both forced seats and input devices with search off, repeat 4, 240 neutral ticks, **zero** learner and observation delay, no pickups, no form stamps. Require `shadow=ended`, `ticks+1` comparisons, no dropped inputs or unreported timeouts; separately log frame deadlines. Keep development tests out of the human benchmark.

## Reproduce on the local Linux research machine

Requires `game/`, the original sibling `../ExportedProject` Git history, cached .NET/Cargo packages, the local research libraries and the exact [Mac audit](../mac_runtime/README.md) artifacts. Inputs at superproject `6a3d69ffcab16ff5ae3c40c77e5e34b9079ed6c6`, game `4447af16fde2ec5ac83fd9add7e16f46f423a0ec`. Use an otherwise clean `BOPL_*` environment. Run in a subshell from repo root, adapting the CPU number to an available core:

```bash
(
set -euo pipefail
d=train/research/mac_identity
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
one() { nice -n15 taskset -c 8 "$@"; }
one bash "$d/build_ref.sh" "$tmp"
one bash "$d/build_q32.sh" "$tmp"
one python3 -B "$d/provenance.py" "$tmp" > "$tmp/provenance.json"
diff -u "$d/provenance.json" "$tmp/provenance.json"
one native/artifacts/rl/venv/bin/python -B "$d/differential.py" "$tmp" > "$tmp/differential.json"
diff -u "$d/differential.json" "$tmp/differential.json"
)
```

Fresh compiler output can differ across machines or paths. Investigate any hash change; byte comparison and the wire digests must be exact independently of the binary receipt. No executable, source snapshot, or replay is included here.
