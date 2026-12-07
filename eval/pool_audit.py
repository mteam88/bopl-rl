"""Assemble the curated diverse opponent pool and audit a candidate's blind spots.

Uses eval/gpu_eval.py (fast continuous-slot GPU evaluator) across every distinct
archetype on disk (historical exploiters, 8 dedicated kit specialists, strong
generalist mains, fresh exploiters, and built-in C search/scripted bots), then:
  1. Ranks every opponent from hardest to easiest (with ±SE, SD%, kill rate,
     and death-cause breakdown).
  2. Automatically runs a mirror-kit follow-up on every own-kit opponent that
     scores >50% against the candidate, separating true tactical blind spots
     from raw kit strength.
  3. Runs eval/failure_atlas.py across all random-kit games AND across all
     exploiter games to expose statistically significant ability/map/death
     pockets.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "league"), str(ROOT / "native/tools")]

import gpu_eval  # noqa: E402
import map_catalogue  # noqa: E402
import registry  # noqa: E402


def _kits_from_league_member(m: dict[str, Any]) -> list[list[int]] | None:
    ld = m.get("loadouts")
    if not ld:
        return None
    if ld["mode"] == "fixed":
        return [list(ld["fixed"])]
    if ld["mode"] == "set":
        return [list(k) for k in ld["kits"]]
    return None


def build_curated_roster() -> list[dict[str, Any]]:
    """Build the curated diverse roster from league/league.json + research + fresh bots."""
    league = json.loads((ROOT / "league/league.json").read_text())
    by_name = {m["name"]: m for m in league["members"]}
    k2_shape = registry.policy_shape(ROOT / "native/artifacts/rl/benchmarks/k2-s912/policy-1333395456.bin")

    def add_league(
        name: str,
        category: str,
        style: str,
        use_own_kits: bool = True,
        pairs: int = 250,
        heldout: bool = False,
    ) -> dict[str, Any] | None:
        m = by_name.get(name)
        if not m or not m.get("path"):
            return None
        p = ROOT / m["path"]
        if not p.is_file():
            return None
        b_kits = _kits_from_league_member(m) if use_own_kits else None
        train_compat = not registry.shape_differs(registry.policy_shape(p), k2_shape)
        return dict(
            name=name,
            category=category,
            style=style,
            spec=str(p.relative_to(ROOT)),
            b_kits=b_kits,
            pairs=pairs,
            train_compat=train_compat,
            ablate=registry.writer_ablate(p),
            heldout=heldout,
        )

    def add_local(
        name: str,
        rel_path: str,
        category: str,
        style: str,
        b_kits: list[list[int]] | None = None,
        pairs: int = 250,
        heldout: bool = False,
    ) -> dict[str, Any] | None:
        p = ROOT / rel_path
        if not p.is_file():
            return None
        train_compat = not registry.shape_differs(registry.policy_shape(p), k2_shape)
        return dict(
            name=name,
            category=category,
            style=style,
            spec=rel_path,
            b_kits=b_kits,
            pairs=pairs,
            train_compat=train_compat,
            ablate=registry.writer_ablate(p),
            heldout=heldout,
        )

    def add_bot(name: str, style: str, pairs: int = 250) -> dict[str, Any]:
        return dict(
            name=name,
            category="scripted",
            style=style,
            spec=name,
            b_kits=None,
            pairs=pairs,
            train_compat=True,
            ablate=0,
            heldout=False,
        )

    candidates: list[dict[str, Any] | None] = [
        # --- 1. Exploiters (own declared kits) ---
        add_local(
            "eval-exp-beam",
            "native/artifacts/rl/eval_exp/beam-s8101/checkpoints/policy-1200029696.bin",
            "exploiter", "Beam+Dash+Plat (heldout)", [[28, 2, 14]], heldout=True,
        ),
        add_local(
            "train-exp-beam",
            "native/artifacts/rl/val_long/train-exp-beam/checkpoints/policy-800063488.bin",
            "exploiter", "Beam+Grenade+BH (fresh)", [[28, 3, 18], [3, 18, 28], [18, 28, 3]],
        ),
        add_league("l2-me29-punisher-2000m", "exploiter", "Beam/Punisher (l2 latest)"),
        add_league("anticamp-punisher-4000m", "exploiter", "Beam/Punisher (anticamp)"),
        add_league("x2-missile-1500m", "exploiter", "Missile+Spike/Dash+Plat (x2)"),
        add_league("l2-me30-missile-2000m", "exploiter", "Missile (l2 latest)"),
        add_league("R2-s7211", "exploiter", "Burrow Drill v4.3 (R2)"),
        add_league("R2-s7212", "exploiter", "Burrow Drill v4.3 (R2 s2)", heldout=True),
        add_league("R2x2", "exploiter", "Burrow Drill v4.3 (R2x2)"),
        add_local(
            "train-exp-drill",
            "native/artifacts/rl/val_long/train-exp-drill/checkpoints/policy-800063488.bin",
            "exploiter", "Drill+Dash+Spike (fresh)", [[26, 2, 7], [2, 7, 26], [7, 26, 2]],
        ),
        add_league("x2-drill-1500m", "exploiter", "Drill+Grenade+Dash (x2)"),
        add_league("l2-me31-drill-grenade-2000m", "exploiter", "Drill+Grenade (l2 latest)"),
        add_league("x2-trap-1500m", "exploiter", "Mine/Spike/Plat Traps (x2)"),
        add_league("l2-me32-trap-2000m", "exploiter", "Traps (l2 latest)"),
        add_league("x2-blink-3000m", "exploiter", "Blink+Grenade/Beam/BH (x2)"),
        add_league("l2-me27-blink-grenade-2000m", "exploiter", "Blink+Grenade (l2 latest)"),
        add_league("x2-blinkplat-1500m", "exploiter", "Blink+Plat+Dash (x2)"),
        add_league("l2-me26-blink-platform-2000m", "exploiter", "Blink+Plat (l2 latest)"),
        add_league("x2-gold-1500m", "exploiter", "Gold+Dash+Bow (x2)"),
        add_league("l2-me6-gold-dash-2000m", "exploiter", "Gold+Dash+Bow (l2)"),
        add_league("x2-vertical-1500m", "exploiter", "Growth+Grenade+Dash (x2)"),
        add_league("l2-me25-vertical-grenade-dash-2000m", "exploiter", "Vertical/Growth (l2 latest)"),
        add_league("anticamp-camper-1000m", "exploiter", "Platform Camper (anticamp)"),
        add_league("l2-me28-camper-2000m", "exploiter", "Camper (l2 latest)"),
        add_league("exploit-g111-1-9253m", "exploiter", "g111 Exploiter (9.2B)"),
        add_league("l1-me1-8000m", "exploiter", "l1 Main Exploiter (8B)"),
        add_league("l1-le1-8000m", "exploiter", "l1 League Exploiter (8B)"),

        # --- 2. 8 Dedicated 9.25B Kit Specialists (fixed own kit, ablate=10) ---
        add_league("dash-bow-platform", "specialist", "Dash+Bow+Plat [2,4,14]"),
        add_league("roll-grenade-smoke", "specialist", "Roll+Grenade+Smoke [16,3,13]"),
        add_league("teleport-mine-tesla", "specialist", "TP+Mine+Tesla [25,24,23]"),
        add_league("web-mjolnir-freeze", "specialist", "Web+Mjolnir+Freeze [32,37,36]"),
        add_league("dash-missile-platform", "specialist", "Dash+Missile+Plat [2,10,14]"),
        add_league("grapple-beam-rock", "specialist", "Grapple+Beam+Rock [27,28,9]"),
        add_league("duplicator-blink-blackhole", "specialist", "Dup+Blink+BH [29,6,18]"),
        add_league("drill-throw-magnet", "specialist", "Drill+Throw+Magnet [26,21,30]"),

        # --- 3. Strong Generalist Mains (random kit-swapped on all-124) ---
        add_local(
            "val-v42-diverse",
            "native/artifacts/rl/val_long/val-v42-diverse/anneal/checkpoints/policy-1333395456.bin",
            "main", "Recent 4B diverse native run", None,
        ),
        add_local(
            "e10-main-67b",
            "native/artifacts/rl/research/e10/main/anneal/checkpoints/policy-1333395456.bin",
            "main", "67B-step e10 main", None,
        ),
        add_local(
            "e8-w512-s801",
            "native/artifacts/rl/research/e8/w512-s801/anneal/checkpoints/policy-1333395456.bin",
            "main", "512-wide main (e8)", None,
        ),
        add_local(
            "dx-s621",
            "native/artifacts/rl/research/main-r2-confirm/dx-s621/anneal/checkpoints/policy-1333395456.bin",
            "main", "Drill-hardened main (dx)", None,
        ),
        add_league("l2-anneal-112002m-4b", "main", "112B l2 annealed main", use_own_kits=False),
        add_league("l2-main-136002m", "main", "136B latest l2 main", use_own_kits=False),
        add_league("final5-18666m", "main", "18.7B final5 main", use_own_kits=False),
        add_league("anneal20-26666m", "main", "26.7B anneal20 main", use_own_kits=False),
        add_league("team5b-6250m", "main", "6.2B team5b main", use_own_kits=False),

        # --- 4. Hardest Built-in C Scripted & Search Bots ---
        add_bot("search-hard", "Lookahead Search Bot", pairs=150),
        add_bot("rusher-hard", "Aggressive Melee Rusher"),
        add_bot("mixed-v2-hard", "Mixed Scripted v2"),
        add_bot("archer-v2-hard", "Archer Scripted v2"),
        add_bot("pursuer-v2-hard", "Pursuer Scripted v2"),
        add_bot("evasive-v2-hard", "Evasive Scripted v2"),
    ]
    return [c for c in candidates if c is not None]


def summarize_games_jsonl(path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    a_causes, b_causes = Counter(), Counter()
    code_map = {1: "squished", 3: "eaten", 4: "beamed"}

    def _cause(d: dict[str, Any]) -> str | None:
        if d.get("code") is None and not any(d.get(k) for k in ("environment", "opponent", "self", "other")):
            return None
        if d.get("code") in code_map:
            return code_map[d["code"]]
        if d.get("self"):
            return "self"
        if d.get("opponent"):
            return "opponent"
        if d.get("environment"):
            return "fall"
        return "uncredited"

    for r in rows:
        ac = _cause(r["deaths"][0])
        bc = _cause(r["deaths"][1])
        if ac:
            a_causes[ac] += 1
        if bc:
            b_causes[bc] += 1
    n = max(1, len(rows))
    return dict(
        a_death_causes={k: round(v / n, 4) for k, v in a_causes.most_common()},
        b_death_causes={k: round(v / n, 4) for k, v in b_causes.most_common()},
    )


def _maybe_load_cached(gpath: Path, expected_games: int, label: str) -> dict[str, Any] | None:
    if not gpath.is_file():
        return None
    lines = [l for l in gpath.read_text().splitlines() if l.strip()]
    if len(lines) != expected_games:
        return None
    rows = [json.loads(l) for l in lines]
    return gpu_eval.summarize_rows(rows, label=label, elapsed_s=0.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate", default="k2-s912", help="Checkpoint path or alias (default k2-s912)")
    ap.add_argument("--out", type=Path, required=True, help="Output directory")
    ap.add_argument("--pairs", type=int, default=250, help="Paired games per opponent (x2 games)")
    ap.add_argument("--mirror-threshold", type=float, default=0.52, help="Run mirror-kit follow-up when candidate score <= threshold")
    ap.add_argument("--slots", type=int, default=256)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--build-only", action="store_true", help="Only print and write the curated roster")
    args = ap.parse_args()

    roster = build_curated_roster()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "roster.json").write_text(json.dumps(roster, indent=2) + "\n")

    by_cat = Counter(r["category"] for r in roster)
    n_train = sum(1 for r in roster if r["train_compat"] and r["category"] != "scripted")
    print(f"Assembled curated pool: {len(roster)} opponents ({dict(by_cat)}), {n_train} neural train-compatible", flush=True)
    if args.build_only:
        for r in roster:
            tag = "TRAIN" if r["train_compat"] else "EVAL "
            ho = " [HELDOUT]" if r["heldout"] else ""
            print(f"  [{tag}] [{r['category']:10s}] {r['name']:36s} ablate={str(r['ablate']):4s} {r['style']}{ho}")
        return 0

    games_dir = out_dir / "games"
    games_dir.mkdir(parents=True, exist_ok=True)
    pa = gpu_eval.parse_participant(args.candidate, device="cuda", use_bf16=True)
    maps_all = map_catalogue.parse_map_ids("all-124")

    results: list[dict[str, Any]] = []
    t_all = time.perf_counter()
    print(f"\n=== POOL BLIND-SPOT AUDIT: {args.candidate} vs {len(roster)} opponents ===", flush=True)
    for idx, item in enumerate(roster):
        pairs = min(item["pairs"], args.pairs) if item["name"] == "search-hard" else args.pairs
        if item["name"] == "search-hard" and args.pairs > 150:
            pairs = 150
        gpath = games_dir / f"cand-{item['name']}.games.jsonl"
        res = _maybe_load_cached(gpath, 2 * pairs, f"{args.candidate} vs {item['name']}")
        if res is None:
            pb = gpu_eval.parse_participant(item["spec"], device="cuda", use_bf16=True)
            res = gpu_eval.evaluate_matchup(
                args.candidate,
                item["spec"],
                pairs=pairs,
                seed_base=510001 + idx * 10000,
                maps=maps_all,
                swap_kits=(item["b_kits"] is None),
                a_kits=None,
                b_kits=item["b_kits"],
                n_slots=args.slots,
                n_threads=args.threads,
                pa_loaded=pa,
                pb_loaded=pb,
                games_out=gpath,
            )
        causes = summarize_games_jsonl(gpath)
        rec = dict(
            **item,
            games=res["games"],
            score=round(res["score"], 4),
            se=round(res["se"], 4),
            wins=res["wins"],
            losses=res["losses"],
            draws=res["draws"],
            sd_rate=round(res["sd_rate"], 4),
            median_s=round(res["median_s"], 1),
            kh_pre_a=round(res["kh_pre_cast"], 3),
            kh_pre_b=round(res["kh_pre_b_cast"], 3),
            mean_dist=round(res["mean_dist"], 1),
            elapsed_s=round(res["elapsed_s"], 1),
            games_per_min=round(res["games_per_min"], 0),
            **causes,
        )
        results.append(rec)
        flag = "  <-- BLIND SPOT" if rec["score"] < 0.45 else ("  <-- THREAT" if rec["score"] < 0.52 else "")
        top_a_death = next(iter(rec["a_death_causes"].items()), ("none", 0.0))
        print(
            f"  [{idx+1:2d}/{len(roster)}] {item['name']:34s} ({item['category']:10s}) "
            f"score={rec['score']:.3f}±{rec['se']:.3f} ({rec['wins']:3d}W-{rec['losses']:3d}L-{rec['draws']:2d}D) "
            f"SD={rec['sd_rate']*100:4.1f}% med={rec['median_s']:4.1f}s a_die={top_a_death[0]}:{top_a_death[1]*100:.0f}% "
            f"[{rec['elapsed_s']:.1f}s]{flag}",
            flush=True,
        )

    # Mirror-kit follow-up on own-kit opponents that beat or tie the candidate
    mirror_results: dict[str, dict[str, Any]] = {}
    mirror_targets = [r for r in results if r["b_kits"] is not None and r["score"] <= args.mirror_threshold]
    if mirror_targets:
        print(f"\n=== MIRROR-KIT FOLLOW-UP ({len(mirror_targets)} own-kit threats with score <= {args.mirror_threshold:.2f}) ===", flush=True)
        for idx, item in enumerate(mirror_targets):
            gpath = games_dir / f"mirror-{item['name']}.games.jsonl"
            mpairs = min(200, args.pairs)
            res = _maybe_load_cached(gpath, 2 * mpairs, f"{args.candidate} mirror {item['name']}")
            if res is None:
                pb = gpu_eval.parse_participant(item["spec"], device="cuda", use_bf16=True)
                res = gpu_eval.evaluate_matchup(
                    args.candidate,
                    item["spec"],
                    pairs=mpairs,
                    seed_base=710001 + idx * 10000,
                    maps=maps_all,
                    swap_kits=False,
                    a_kits=item["b_kits"],
                    b_kits=item["b_kits"],
                    n_slots=args.slots,
                    n_threads=args.threads,
                    pa_loaded=pa,
                    pb_loaded=pb,
                    games_out=gpath,
                )
            mrec = dict(
                games=res["games"],
                mirror_score=round(res["score"], 4),
                mirror_se=round(res["se"], 4),
                wins=res["wins"],
                losses=res["losses"],
                draws=res["draws"],
                sd_rate=round(res["sd_rate"], 4),
                median_s=round(res["median_s"], 1),
            )
            mirror_results[item["name"]] = mrec
            item["mirror"] = mrec
            gap = mrec["mirror_score"] - item["score"]
            verdict = "TACTICAL BLIND SPOT" if mrec["mirror_score"] < 0.45 else ("KIT+TACTIC" if mrec["mirror_score"] < 0.55 else "MOSTLY KIT POWER")
            print(
                f"  mirror {item['name']:34s} own_kit={item['score']:.3f} -> mirror={mrec['mirror_score']:.3f}±{mrec['mirror_se']:.3f} "
                f"(delta={gap:+.3f}) => {verdict}",
                flush=True,
            )

    # Failure atlas across all random-kit main games + all exploiter games
    main_files = [str(games_dir / f"cand-{r['name']}.games.jsonl") for r in results if r["category"] == "main"]
    exp_files = [str(games_dir / f"cand-{r['name']}.games.jsonl") for r in results if r["category"] in ("exploiter", "specialist")]
    for tag, files in [("mains", main_files), ("exploiters", exp_files)]:
        if files:
            cmd = [
                sys.executable,
                str(HERE / "failure_atlas.py"),
                "report",
                *files,
                "--out",
                str(out_dir / f"atlas_{tag}.md"),
                "--json",
                str(out_dir / f"atlas_{tag}.json"),
            ]
            subprocess.run(cmd, check=False)

    results_sorted = sorted(results, key=lambda r: r["score"])
    payload = dict(
        candidate=args.candidate,
        total_games=sum(r["games"] for r in results) + sum(m["games"] for m in mirror_results.values()),
        elapsed_s=round(time.perf_counter() - t_all, 1),
        by_category={
            cat: dict(
                count=len([r for r in results if r["category"] == cat]),
                mean_score=round(float(np.mean([r["score"] for r in results if r["category"] == cat])), 4),
                min_score=round(min(r["score"] for r in results if r["category"] == cat), 4),
            )
            for cat in ("exploiter", "specialist", "main", "scripted")
            if any(r["category"] == cat for r in results)
        },
        results=results_sorted,
        mirror_results=mirror_results,
    )
    (out_dir / "audit.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n=== DONE in {payload['elapsed_s']:.1f}s ({payload['total_games']:,} games) -> {out_dir / 'audit.json'} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
