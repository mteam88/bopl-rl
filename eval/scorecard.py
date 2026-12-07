"""Scientific 3-layer evaluation scorecard for native Bopl checkpoints (.bin).

Runs a fixed, strictly held-out multi-opponent panel using eval/gpu_eval.py
(kit-swapped + seat-swapped pairs, identical setups across candidates for CRN),
then automatically runs eval/failure_atlas.py to surface statistically confirmed
blind spots and prints a human-regime combat summary + comparison mode.

Usage:
    # Score one checkpoint (locks T=1.0 by default — no peeking!)
    native/artifacts/rl/venv/bin/python eval/scorecard.py run \
        --candidate native/artifacts/rl/benchmarks/k2-s912/policy-1333395456.bin \
        --out native/artifacts/rl/scorecards/k2-baseline

    # Paired CRN comparison of candidate B vs baseline A on identical setups
    native/artifacts/rl/venv/bin/python eval/scorecard.py compare \
        native/artifacts/rl/scorecards/k2-baseline \
        native/artifacts/rl/scorecards/cand-v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "league"), str(ROOT / "native/tools")]

import gpu_eval  # noqa: E402
import map_catalogue  # noqa: E402
import map_set  # noqa: E402

HUMAN_REF = {
    "median_s": 27.3,      # human-vs-human (HUMAN-GAP-2026-10.md)
    "sd_rate": 0.000,      # 0% of human-vs-human games reach SD
    "kh_pre": 1.13,        # credited kills / both-alive pre-SD min
    "mean_dist": 24.9,
}


def default_panel(include_search: bool = True, scale: float = 1.0) -> list[dict[str, Any]]:
    """Curated multi-style held-out yardstick panel using local native bots + C bots."""
    n = lambda pairs: max(50, int(round(pairs * scale)))
    panel = [
        dict(name="k2-all", spec="k2", maps="all-124", pairs=n(1000), seed_base=411001, swap_kits=True, b_kits=None, group="generalist", atlas=True),
        dict(name="k2-heldout", spec="k2", maps="heldout-13", pairs=n(500), seed_base=412001, swap_kits=True, b_kits=None, group="generalization", atlas=True),
        dict(name="k2-space", spec="k2", maps="space-22", pairs=n(500), seed_base=413001, swap_kits=True, b_kits=None, group="generalization", atlas=True),
        dict(name="r2-all", spec="r2", maps="all-124", pairs=n(1000), seed_base=414001, swap_kits=True, b_kits=None, group="generalist", atlas=True),
        dict(name="r2-drill-pin", spec="r2", maps="all-124", pairs=n(500), seed_base=415001, swap_kits=False, b_kits=[[26, 2, 2]], group="exploiter", atlas=False),
        dict(name="rusher-hard", spec="rusher-hard", maps="all-124", pairs=n(500), seed_base=416001, swap_kits=False, b_kits=None, group="scripted", atlas=False),
        dict(name="evasive-v2-hard", spec="evasive-v2-hard", maps="all-124", pairs=n(500), seed_base=417001, swap_kits=False, b_kits=None, group="scripted", atlas=False),
        dict(name="pursuer-v2-hard", spec="pursuer-v2-hard", maps="all-124", pairs=n(500), seed_base=418001, swap_kits=False, b_kits=None, group="scripted", atlas=False),
        dict(name="archer-v2-hard", spec="archer-v2-hard", maps="all-124", pairs=n(500), seed_base=419001, swap_kits=False, b_kits=None, group="scripted", atlas=False),
    ]
    if include_search:
        panel.append(
            dict(name="search-hard", spec="search-hard", maps="all-124", pairs=n(150), seed_base=420001, swap_kits=False, b_kits=None, group="search", atlas=False)
        )
    return panel


def parse_extra(items: list[str], scale: float) -> list[dict[str, Any]]:
    """Parse --extra name=spec[:kit1,kit2,kit3[:pairs]] entries."""
    out = []
    for idx, raw in enumerate(items):
        name, rest = raw.split("=", 1)
        parts = rest.split(":")
        spec = parts[0]
        b_kits = [[int(x) for x in parts[1].split(",")]] if len(parts) > 1 and parts[1] else None
        pairs = max(50, int(round((int(parts[2]) if len(parts) > 2 and parts[2] else 500) * scale)))
        out.append(
            dict(
                name=name,
                spec=spec,
                maps="all-124",
                pairs=pairs,
                seed_base=450001 + idx * 10000,
                swap_kits=(b_kits is None),
                b_kits=b_kits,
                group="exploiter" if b_kits else "generalist",
                atlas=(b_kits is None),
            )
        )
    return out


def cmd_run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).resolve()
    games_dir = out_dir / "games"
    games_dir.mkdir(parents=True, exist_ok=True)

    pa = gpu_eval.parse_participant(args.candidate, device=args.device, use_bf16=not args.fp32)
    cand_sha = hashlib.sha256(Path(pa["path"]).read_bytes()).hexdigest()[:16] if pa["kind"] == "model" else "bot"

    panel = default_panel(include_search=not args.no_search, scale=args.scale)
    if args.extra:
        panel.extend(parse_extra(args.extra, args.scale))

    # Cache loaded opponent actors across cells that reuse the same spec (e.g. k2-all / heldout / space)
    loaded: dict[str, dict[str, Any]] = {}
    cells: dict[str, dict[str, Any]] = {}
    atlas_files: list[Path] = []
    t_all = time.perf_counter()

    print(f"=== SCORECARD: {pa['name']} (sha={cand_sha}, ablate={pa['ablate']}, T={args.temp}) ===", flush=True)
    for item in panel:
        spec = item["spec"]
        if spec not in loaded:
            loaded[spec] = gpu_eval.parse_participant(spec, device=args.device, use_bf16=not args.fp32)
        pb = loaded[spec]
        maps = map_set.space_maps() if item["maps"] == "space-22" else map_catalogue.parse_map_ids(item["maps"])
        gpath = games_dir / f"cand-{item['name']}.games.jsonl"
        slots = min(args.slots, 64 if spec.startswith("search-") else args.slots)
        s = gpu_eval.evaluate_matchup(
            args.candidate,
            spec,
            pairs=item["pairs"],
            seed_base=item["seed_base"],
            maps=maps,
            swap_kits=item["swap_kits"],
            b_kits=item["b_kits"],
            n_slots=slots,
            n_threads=args.threads,
            device=args.device,
            use_bf16=not args.fp32,
            temp_a=gpu_eval._parse_temp(args.temp),
            pa_loaded=pa,
            pb_loaded=pb,
            games_out=gpath,
        )
        s["group"] = item["group"]
        s["maps"] = item["maps"]
        s["pinned_b"] = item["b_kits"]
        s["games_file"] = str(gpath)
        cells[item["name"]] = s
        if item["atlas"]:
            atlas_files.append(gpath)
        print(
            f"  {item['name']:16s} | {s['games']:4d}g ({s['games_per_min']:5.0f} g/m) | "
            f"sc={s['score']:.3f}±{s['se']:.3f} | preSD={s['score_sd_draw']:.3f} SD={s['sd_rate']*100:4.1f}% | "
            f"KH={s['kh_pre_cast']:.2f}/{s['kh_pre_b_cast']:.2f}/m med={s['median_s']:4.1f}s | "
            f"latch={s['latched_frac_a']*100:4.1f}% idle={s['idle_med_s_a']:4.1f}s envL={s['env_loss']*100:4.1f}%",
            flush=True,
        )

    # Aggregate group headlines (equal-weight mean over cells in each group)
    groups: dict[str, list[dict[str, Any]]] = {}
    for name, s in cells.items():
        groups.setdefault(s["group"], []).append(s)

    def agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        sc = float(np.mean([x["score"] for x in items]))
        se = math.sqrt(sum(x["se"] ** 2 for x in items)) / len(items)
        return dict(
            cells=len(items),
            games=sum(x["games"] for x in items),
            score=round(sc, 4),
            se=round(se, 4),
            ci=[round(sc - 1.96 * se, 4), round(sc + 1.96 * se, 4)],
            score_sd_draw=round(float(np.mean([x["score_sd_draw"] for x in items])), 4),
            sd_rate=round(float(np.mean([x["sd_rate"] for x in items])), 4),
            kh_pre_cast=round(float(np.mean([x["kh_pre_cast"] for x in items])), 3),
            kh_pre_b_cast=round(float(np.mean([x["kh_pre_b_cast"] for x in items])), 3),
            median_s=round(float(np.mean([x["median_s"] for x in items])), 1),
            env_loss=round(float(np.mean([x["env_loss"] for x in items])), 4),
            latched_frac=round(float(np.mean([x["latched_frac_a"] for x in items])), 4),
            idle_med_s=round(float(np.mean([x["idle_med_s_a"] for x in items])), 1),
        )

    headlines = {g: agg(v) for g, v in groups.items()}
    headlines["all_cells"] = agg(list(cells.values()))
    neural_cells = [s for s in cells.values() if s["group"] in ("generalist", "generalization", "exploiter")]
    if neural_cells:
        headlines["neural_panel"] = agg(neural_cells)

    # Layer 3: Automated Failure-Mode Atlas over generalist/generalization games
    atlas_summary = None
    if atlas_files:
        atlas_md = out_dir / "atlas.md"
        atlas_json = out_dir / "atlas.json"
        cmd = [
            sys.executable,
            str(HERE / "failure_atlas.py"),
            "report",
            *[str(p) for p in atlas_files],
            "--out",
            str(atlas_md),
            "--json",
            str(atlas_json),
        ]
        subprocess.run(cmd, check=True)
        adata = json.loads(atlas_json.read_text())
        sig_asym = [a for a in adata.get("asymmetry", []) if a.get("q", 1.0) < 0.15]
        worst_asym = adata.get("asymmetry", [])[:8]
        best_asym = adata.get("asymmetry", [])[-5:]
        atlas_summary = dict(
            md=str(atlas_md),
            json=str(atlas_json),
            significant_asymmetries=sig_asym,
            worst_asymmetries=worst_asym,
            best_asymmetries=best_asym,
        )

    total_s = time.perf_counter() - t_all
    total_g = sum(s["games"] for s in cells.values())
    report = dict(
        schema=1,
        candidate=pa.get("path", pa["name"]),
        name=pa["name"],
        sha256_prefix=cand_sha,
        ablate=pa["ablate"],
        temperature=args.temp,
        total_games=total_g,
        elapsed_s=round(total_s, 2),
        overall_games_per_min=round(total_g / max(total_s, 1e-6) * 60.0, 0),
        human_reference=HUMAN_REF,
        headlines=headlines,
        cells=cells,
        atlas=atlas_summary,
    )
    (out_dir / "scorecard.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== SUMMARY ({total_g} games in {total_s:.1f}s = {report['overall_games_per_min']:.0f} g/m) ===", flush=True)
    for gname, h in headlines.items():
        print(
            f"  [{gname:14s}] score={h['score']:.3f}±{h['se']:.3f} [{h['ci'][0]:.3f},{h['ci'][1]:.3f}] | "
            f"preSD={h['score_sd_draw']:.3f} SD={h['sd_rate']*100:.1f}% KH={h['kh_pre_cast']:.2f}/m "
            f"(human {HUMAN_REF['kh_pre']:.2f}/m) envL={h['env_loss']*100:.1f}% latch={h['latched_frac']*100:.1f}%",
            flush=True,
        )
    if atlas_summary:
        print(f"\nBlind-Spot Atlas written to {atlas_summary['md']}", flush=True)
        print("  Top negative ability asymmetries (own+opp residual; strips out raw OP-kit power):", flush=True)
        for a in atlas_summary["worst_asymmetries"][:6]:
            print(
                f"    {a['ability']:16s} asym={a['asym']:+.3f} [{a['ci'][0]:+.3f},{a['ci'][1]:+.3f}] "
                f"(own={a['own']:+.3f}, opp={a['opp']:+.3f}, q={a['q']:.3f})",
                flush=True,
            )
    return 0


def _paired_cell(path_a: Path, path_b: Path) -> dict[str, Any]:
    """Paired CRN contrast (B - A) clustered on seed pairs."""
    def load_map(p: Path) -> dict[tuple[int, int, int], dict[str, Any]]:
        out = {}
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            out[(r["map"], r["seed"], r["side"])] = r
        return out

    ra, rb = load_map(path_a), load_map(path_b)
    keys = sorted(ra.keys() & rb.keys())
    if not keys:
        return dict(games=0, diff=0.0, se=float("inf"))
    pts = lambda r: 1.0 if r["outcome"] == "a" else 0.5 if r["outcome"] == "draw" else 0.0
    pre_pts = lambda r: pts(r) if r["ticks"] < gpu_eval.SUDDEN_TICK else 0.5

    clusters: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for k in keys:
        clusters.setdefault(k[:2], []).append(k)
    mx = np.array([np.mean([pts(ra[k]) for k in ks]) for ks in clusters.values()])
    my = np.array([np.mean([pts(rb[k]) for k in ks]) for ks in clusters.values()])
    diffs = my - mx
    mean_d = float(diffs.mean())
    se_d = float(diffs.std(ddof=1) / math.sqrt(len(diffs))) if len(diffs) > 1 else float("inf")
    unpaired_var = float(mx.var(ddof=1) + my.var(ddof=1)) if len(diffs) > 1 else 0.0
    crn_ratio = float(diffs.var(ddof=1) / unpaired_var) if unpaired_var > 0 else 1.0

    px = np.array([np.mean([pre_pts(ra[k]) for k in ks]) for ks in clusters.values()])
    py = np.array([np.mean([pre_pts(rb[k]) for k in ks]) for ks in clusters.values()])
    pdiff = py - px
    pmean = float(pdiff.mean())
    pse = float(pdiff.std(ddof=1) / math.sqrt(len(pdiff))) if len(pdiff) > 1 else float("inf")

    z = mean_d / se_d if se_d > 0 and math.isfinite(se_d) else 0.0
    p_val = math.erfc(abs(z) / math.sqrt(2))
    return dict(
        games=len(keys),
        pairs=len(diffs),
        a=round(float(mx.mean()), 4),
        b=round(float(my.mean()), 4),
        diff=round(mean_d, 4),
        se=round(se_d, 4),
        ci=[round(mean_d - 1.96 * se_d, 4), round(mean_d + 1.96 * se_d, 4)],
        z=round(z, 2),
        p=round(p_val, 4),
        crn_ratio=round(crn_ratio, 3),
        pre_sd_diff=round(pmean, 4),
        pre_sd_se=round(pse, 4),
    )


def cmd_compare(args: argparse.Namespace) -> int:
    da, db = Path(args.baseline).resolve(), Path(args.candidate).resolve()
    sa = json.loads((da / "scorecard.json").read_text())
    sb = json.loads((db / "scorecard.json").read_text())
    common = [c for c in sa["cells"] if c in sb["cells"]]
    print(f"=== PAIRED COMPARISON: {sb['name']} minus {sa['name']} ===")
    out_cells = {}
    for c in common:
        fa, fb = Path(sa["cells"][c]["games_file"]), Path(sb["cells"][c]["games_file"])
        r = _paired_cell(fa, fb)
        out_cells[c] = r
        kh_a = sa["cells"][c]["kh_pre_cast"]
        kh_b = sb["cells"][c]["kh_pre_cast"]
        kh_r = kh_b / max(kh_a, 1e-6)
        sig = "*" if r["p"] < 0.05 else " "
        print(
            f" {sig}{c:16s} | {r['a']:.3f} -> {r['b']:.3f} | diff={r['diff']:+.3f}±{r['se']:.3f} "
            f"[{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] (p={r['p']:.3f}, crn={r['crn_ratio']:.2f}) | "
            f"preSD={r['pre_sd_diff']:+.3f} | KH={kh_a:.2f}->{kh_b:.2f} ({kh_r:.2f}x)"
        )
    # Equal-weight aggregate over common neural cells
    for label, pred in [
        ("neural_panel", lambda c: sa["cells"][c]["group"] in ("generalist", "generalization", "exploiter")),
        ("all_cells", lambda c: True),
    ]:
        sub = [out_cells[c] for c in common if pred(c) and out_cells[c]["games"] > 0]
        if not sub:
            continue
        md = float(np.mean([x["diff"] for x in sub]))
        se = math.sqrt(sum(x["se"] ** 2 for x in sub)) / len(sub)
        z = md / se if se > 0 else 0.0
        pv = math.erfc(abs(z) / math.sqrt(2))
        print(
            f"  [{label:14s}] diff={md:+.4f}±{se:.4f} [{md-1.96*se:+.4f},{md+1.96*se:+.4f}] (z={z:+.2f}, p={pv:.4f})"
        )
    if args.out:
        Path(args.out).write_text(json.dumps(dict(baseline=sa["name"], candidate=sb["name"], cells=out_cells), indent=2) + "\n")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run", help="Run full 3-layer scientific scorecard on a checkpoint")
    pr.add_argument("--candidate", required=True)
    pr.add_argument("--out", required=True)
    pr.add_argument("--scale", type=float, default=1.0, help="Scale game counts (default 1.0 = ~10k+ games)")
    pr.add_argument("--no-search", action="store_true", help="Skip search-hard (faster)")
    pr.add_argument("--extra", nargs="*", default=[], help="Extra opponents: name=spec[:k1,k2,k3[:pairs]]")
    pr.add_argument("--slots", type=int, default=512)
    pr.add_argument("--threads", type=int, default=12)
    pr.add_argument("--temp", default="1.0")
    pr.add_argument("--fp32", action="store_true")
    pr.add_argument("--device", default="cuda")
    pr.set_defaults(func=cmd_run)

    pc = sub.add_parser("compare", help="Paired CRN comparison of two completed scorecards")
    pc.add_argument("baseline")
    pc.add_argument("candidate")
    pc.add_argument("--out", default=None)
    pc.set_defaults(func=cmd_compare)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
