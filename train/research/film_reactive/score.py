"""Check complete paired panels and write order-independent evidence to stdout."""

import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

from plan import STAGES, panel

HERE = Path(__file__).resolve().parent
POINTS = {"win": 1, "loss": 0, "draw": 0.5, "timeout": 0.5}


def digest(data):
    return sha256(data).hexdigest()


def load(folder, stage, hashes, prefixes):
    path = folder / f"{stage}.out"
    *rows, trailer = map(json.loads, path.read_text().splitlines())
    groups = panel(stage)
    assert trailer["complete"] and trailer["plan_sha"] == digest((json.dumps(groups) + "\n").encode())
    assert trailer["code_sha"] == digest((HERE / "react.py").read_bytes())
    for key in ("hashes", "code_sha"):
        assert hashes.setdefault(key, trailer[key]) == trailer[key]
    packets = {}
    ordered = []
    for group in groups:
        roles = group["roles"]
        for case in group["cases"]:
            t = case["start"]
            header = rows.pop(0)
            assert header["roles"] == roles and header["prefix"] == t
            assert prefixes.setdefault(t, header["wire_sha"]) == header["wire_sha"]
            ordered.append(header)
            seeds = range(*case["seeds"])
            tests = case["sequences"]
            size = len(seeds) * len(tests)
            pairs = {}
            for x in rows[:size]:
                key = (x["seed"], tests.index(x["seq"]))
                assert key not in pairs and x["start"] == t and x["seed"] in seeds
                assert x["outcome"] in (*POINTS, "cut")
                if x["outcome"] == "cut":
                    assert x["end"] == t + case["horizon"] < 10800
                assert all(b[1] == p for b, p in zip(x["opening"], x["seq"]))
                pairs[key] = x
            assert len(pairs) == size
            del rows[:size]
            for seed in seeds:
                arms = [pairs[seed, index] for index in range(len(tests))]
                assert len({tuple(x["opening"][0][0]) for x in arms}) == 1
                packets[tuple(roles), t, seed] = arms
                ordered.extend(arms)
    assert not rows
    canonical = json.dumps(ordered, sort_keys=True, separators=(",", ":")).encode()
    return packets, {
        "sha256": digest(canonical),
        "outcomes": Counter(x["outcome"] for arms in packets.values() for x in arms),
    }


def comparison(baseline, alternative):
    d = [POINTS[y["outcome"]] - POINTS[x["outcome"]] for x, y in zip(baseline, alternative, strict=True)]
    return {
        "n": len(d),
        "improved": sum(a > 0 for a in d),
        "worse": sum(a < 0 for a in d),
        "delta_points": sum(d),
    }


def summarize(rows):
    return {
        "n": len(rows),
        "results": Counter(x["outcome"] for x in rows),
        "points": sum(POINTS[x["outcome"]] for x in rows),
        "seed_order": "".join(x["outcome"][0].upper() for x in rows),
        "past_180": sum(x["end"] > x["start"] + 180 for x in rows),
        "activation_first20": Counter(
            str([a for a in x["activation"] if a[0] < x["start"] + 20]) for x in rows
        ),
    }


def main(folder):
    hashes, prefixes, results, panels = {}, {}, {}, {}
    for stage in STAGES:
        panels[stage], results[stage] = load(folder, stage, hashes, prefixes)
    for name, expected in hashes["hashes"].items():
        assert digest((HERE.parents[2] / name).read_bytes()) == expected
    for k, arms in panels["bit"].items():
        (extra,) = panels["release"][k]
        assert extra["opening"][0][0] == arms[0]["opening"][0][0]
        arms.append(extra)
    tables = {}
    for stage, names, comparisons in (
        ("base", ["natural", "beam", "platform"], [(1, 2)]),
        (
            "full",
            ["natural", "beam", "early", "release_left", "left4", "late"],
            [(0, 3), (2, 5), (4, 5), (3, 5)],
        ),
        ("bit", ["natural", "beam", "minus_beam", "release"], [(0, 2), (0, 3), (2, 3)]),
    ):
        pairs = panels[stage]
        by_role = {}
        for (roles, t, seed), rows in sorted(pairs.items()):
            by_role.setdefault("/".join(roles), []).append(rows)
            by_role.setdefault("pooled", []).append(rows)
        for name, lines in by_role.items():
            arms = list(zip(*lines, strict=True))
            tables[stage + "/" + name] = {
                "arms": {label: summarize(q) for label, q in zip(names, arms, strict=True)},
                "differences": {
                    names[j] + " minus " + names[i]: comparison(arms[i], arms[j]) for i, j in comparisons
                },
            }
    checks = {}
    for stage, indices in [("rob", [0, 1, 5, 6]), ("action", None), ("timing", None)]:
        for (roles, t, seed), arms in panels[stage].items():
            for i in indices or range(len(arms)):
                x = arms[i]
                label = f"{stage} {'/'.join(roles)} {t} {x['seq']}"
                checks.setdefault(label, Counter())[x["outcome"]] += 1
    for (roles, t, seed), arms in panels["full"].items():
        for i in range(3):
            assert arms[i]["deaths"][0][1:4] == [2, 0, 10] and arms[i]["outcome"] == "loss"
        assert arms[2]["activation"][0] == [2228, 14] and arms[5]["activation"][0] == [2232, 14]
    for (roles, t, seed), arms in panels["bit"].items():
        assert all(x["deaths"][0][:4] == [2230, 2, 0, 10] for x in arms[:2])
        assert arms[3]["end"] > t + 180
        assert not any(at < t + 20 for at, _ in arms[3]["activation"])
        if roles[1] == "d9":
            assert arms[2]["activation"][0] == [2228, 14] and arms[2]["deaths"][0][:4] == [2229, 2, 0, 10]
    traces = list(map(json.loads, (folder / "diagnose.out").read_text().splitlines()))
    assert len(traces) == 9 and all(x["beam_bit"] > 0.99999 for x in traces if x["start"] == 2220)
    return {
        "inputs": hashes,
        "scripts": {f: digest((HERE / f).read_bytes()) for f in ["plan.py", "diagnose.py", "score.py"]},
        "prefixes": prefixes,
        "opponent_packet_differences_natural_vs_release": [
            sum(a[0]["opening"][j][0] != a[3]["opening"][j][0] for a in panels["bit"].values())
            for j in range(3)
        ],
        "panels": results,
        "full": tables,
        "short": checks,
        "traces_sha": digest((folder / "diagnose.out").read_bytes()),
    }


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=2, sort_keys=True))
