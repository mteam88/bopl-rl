"""Independent, read-only BR01 training closure oracle. No trainer/panel imports."""

import os, sys, argparse, hashlib, json, math, random, re
from pathlib import Path

if (
    not __debug__
    or not sys.dont_write_bytecode
    or os.sched_getaffinity(0) != {7}
    or os.getpriority(os.PRIO_PROCESS, 0) != 19
    or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
    or any(
        os.getenv(v) != "1"
        for v in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "RAYON_NUM_THREADS",
        )
    )
):
    sys.exit("requires CPU7 nice19 CUDA hidden single-thread python -B without -O")
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
A = ROOT / "native/artifacts/rl"
PIN = "4aaac81fea8735c45cddc4225aa5a4e1f1f00272a10dddb3d0bcba6218fc5bee"
CAN = "a188947a404c1c819f52621b37093494c425a69b17e4aa769864632342f5ee3a"
BASE = "b6b0a6a1cec4583362f06882bb050e659df44fb906c8c564279be111e09c2e1e"
UP = dict(
    receipt="bd17d2402bafab92e614087db38ff71941a0da67d4163042284a95aac7f994cb",
    screen="0fbc59b733772092a05581f0e4cdd20dec7a5ae501ca1c5eb758ecb85b5e5f7c",
    summary="2353b26b6856e052fc69ceca2687e7738827ba932faa1ac6f286f47b08c4b0f1",
)
B = 192 * 128
FILES = "train.log counts.jsonl deals.bin witness.json lineups.txt train/status.json train/result.json train/config.json train/metrics.jsonl train/pool.jsonl train/pool/state.json train/style.bin".split()
WATCH = [
    ROOT,
    ROOT / "train",
    ROOT / "train/research",
    ROOT / "train/research/br_run",
    A,
    A / "br01-canary",
    A / "dc01",
    A / "dc01/panel",
]


def guard():
    for p in WATCH:
        if os.path.lexists(p / "PAUSE"):
            sys.exit("PAUSE: " + str(p))


def ck(cond, why):
    if not cond:
        raise ValueError(why)


def enc(x):
    return (json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(f):
    h = hashlib.sha256()
    with f.open("rb") as src:
        while block := src.read(4 << 20):
            h.update(block)
    return h.hexdigest()


def parse(b):
    def obj(pairs):
        d = dict(pairs)
        ck(len(d) == len(pairs), "duplicate key")
        return d

    x = json.loads(b, object_pairs_hook=obj)
    enc(x)
    return x


def read(f, expected=None, canon=False):
    b = f.read_bytes()
    if expected:
        ck(sha(b) == expected, "digest: " + str(f))
    x = parse(b)
    if canon:
        ck(enc(x) == b, "not canonical: " + str(f))
    return x


def match(x, **pairs):
    for k, v in pairs.items():
        ck(k in x and enc(x[k]) == enc(v), "mismatch: " + k)


def seeds():
    keep = {}
    for s in random.Random("BR01:replication:unit:1").sample(range(18000, 40000), 12):
        keep.setdefault(s >> 8, s)
    return list(keep.values())[:7]


def table(s):
    ids = [i for i in range(2, 39) if i not in (12, 15)]
    rnd = random.Random("response01-" + str(s))
    u = {}
    while len(u) < 256:
        k = rnd.choices(ids, k=3)
        u.setdefault(tuple(sorted(k)), k)
    d = list(u.values())
    rnd.shuffle(d)
    rnd = random.Random("DC01:" + str(s))
    return [rnd.choices(ids, k=3) + row for row in d]


def csv(rows):
    return "".join(",".join(map(str, row)) + "\n" for row in rows).encode()


def rng(x):
    x ^= x << 13
    x ^= x >> 17
    x ^= x << 5


def stream(s, maps, maxord):
    w = np.arange(192, dtype=np.uint32)
    x = (w ^ np.uint32(s)) * np.uint32(747796405) + np.uint32(2891336453)
    y = (w * np.uint32(2654435761)) ^ np.uint32(s ^ 0x9E3779B9)
    y[y == 0] = 1
    arenas, rows, seats = np.empty((3, maxord + 1, 192), dtype=np.int32)
    for i in range(1, maxord + 1):
        rng(x)
        rng(x)
        arenas[i] = maps[x % 111]
        rng(x)
        rows[i] = x % 256
        rng(y)
        seats[i] = y & 1
    return arenas, rows, seats


def trace(p, s, n, table, maps, start):
    f = p / "deals.bin"
    ck(f.stat().st_size == (n + 1) * 192 * 32 * 4, "trace size")
    raw = np.memmap(f, dtype="<i4", mode="r", shape=(n + 1, 192, 32))
    o = raw[:, :, 6].astype("int64")
    diff = np.diff(o, axis=0)
    ck((o[0] == 2).all() and diff.min() >= 0 and diff.max() <= 128 and o.max() < 50000, "ordinals")
    arena, row, seat = stream(s, np.array(maps), int(o.max()))
    w = np.arange(192)
    b = w % 2
    base = w // 48 * 144
    q = w % 48
    live = base + 48 + 24 * b + q // 2
    idle = base + 96 + q
    routing = np.column_stack(
        (
            3 + 0 * w,
            2 + 0 * w,
            2 + 0 * w,
            b + 1,
            b,
            base + q,
            np.where(b, idle, live),
            np.where(b, live, idle),
        )
    )
    kits = np.stack([table, np.roll(table, 3, axis=1)])
    for i in range(0, n + 1, 512):
        guard()
        sl = slice(i, i + 512)
        z = raw[sl]
        idx = o[sl], w
        at = seat[idx]
        ck(
            (z[:, :, [0, 1, 2, 3, 5, 8, 9, 10]] == routing).all()
            and (z[:, :, 11:22] == -1).all()
            and (z[:, :, 29:] == 0).all(),
            "route, slots or pins",
        )
        ck(
            (z[:, :, 4] == at).all() and (z[:, :, 7] == 128 * np.arange(i, i + len(z))[:, None]).all(),
            "seat or clock",
        )
        ck(
            (z[:, :, 22:28] == kits[at, row[idx]]).all() and (z[:, :, 28] == arena[idx]).all(),
            "kit order or map",
        )
    banks = (o.reshape(n + 1, 96, 2) - 2).sum(axis=1)
    totals = banks.sum(axis=1)
    # Completed draws are the half-open interval [old ordinal, new ordinal).
    # Split into chunks to cap scratch memory independently of trace duration.
    exp = np.zeros((2, 512), dtype=np.int64)
    hist = np.zeros((n + 1, 124), dtype=np.int64)
    for i in range(0, n, 256):
        guard()
        t, v = np.nonzero(diff[i : i + 256])
        t += i
        count = diff[t, v]
        delta = np.arange(count.sum()) - np.repeat(count.cumsum() - count, count)
        seq = np.repeat(o[t, v], count) + delta
        who = np.repeat(v, count)
        loc = (seq, who)
        exp += np.bincount((delta > 0) * 512 + row[loc] * 2 + seat[loc], minlength=1024).reshape(2, 512)
        np.add.at(hist, (np.repeat(t + 1, count), arena[loc]), 1)
    hist = hist.cumsum(axis=0)
    ck(
        exp.sum() == totals[-1] and (n == 100 or (exp[0].min() > 0 and (hist[-1] > 0).sum() == 111)),
        "coverage",
    )
    witness = dict(
        loads=[str(start)] * 2,
        updates=n,
        exposure=dict(zip(("boundary_witnessed", "reconstruction_only"), exp.reshape(2, 256, 2).tolist())),
    )
    ck((p / "witness.json").read_bytes() == enc(witness), "exposure reconciliation")
    snapshots = {}
    with (p / "counts.jsonl").open("rb") as lines:
        for t in range(n + 1):
            if t % 512 == 0:
                guard()
            counts = {str(k): int(hist[t, k]) for k in maps if hist[t, k]}
            expected = dict(
                delays=[1, 1],
                flags=[1, 1],
                writers=[0, 0],
                game_steps=2 * t * B,
                learner_steps=t * B,
                opponent_game_decisions=t * B,
                matches=int(totals[t]),
                map_matches=counts,
            )
            ck(lines.readline() == enc(expected), "counters at " + str(t))
            if t == 1 or t % 100 == 0:
                snapshots[t] = counts
        ck(not lines.read(1), "extra counters")
    info = dict(
        witnessed=int(exp[0].sum()),
        inferred=int(exp[1].sum()),
        witnessed_both=int((exp[0].reshape(-1, 2) > 0).all(axis=1).sum()),
        min_cell=int(exp[0].min()),
        maps=len(snapshots[n]),
    )
    return banks, totals, snapshots, info


def metrics(root, n, banks, totals, snapshots, start, final):
    lines = (root / "metrics.jsonl").read_bytes().splitlines()
    ts = [1, *range(100, n + 1, 100)]
    ck(len(lines) == len(ts), "metrics length")
    prev = np.zeros((2, 3), dtype="int64")
    over = [0] * 4
    ou = 0
    for t, line in zip(ts, lines):
        x = parse(line)
        credit = min(t + 1, n)
        match(
            x,
            update=t,
            step=2 * t * B,
            native_agent_steps=3 * t * B,
            learner_steps=t * B,
            opponent_game_decisions=t * B,
            matches=int(totals[t]),
            map_matches=snapshots[t],
            script_assignments={},
            overlap=True,
            pool_opponents=["self@0"] * 2,
        )
        ck(
            x["behavior"]["totals"]["episodes"] == totals[t] - totals[t - 1] and "bank_kits" not in x,
            "episode delta or mode",
        )
        for k, v in dict(
            style_scale=1,
            learning_rate=2e-5,
            prio_beta=0.2 + 0.8 * (t - 1) / 10000,
            entropy_coefficient=max(0.0002, 0.0005 * 2 ** (-((t - 1) * B) / 30000000)),
        ).items():
            ck(math.isclose(x[k], v, rel_tol=1e-6), f"schedule {k} at {t}")
        new = x["set_overflow_total"]
        nu = x["set_overflow_updates"]
        ck(
            len(new) == 4 and all(type(a) == int and a >= b for a, b in zip(new, over)) and ou <= nu <= t,
            "overflow accounting",
        )
        over, ou = new, nu
        pool = x["pool"]
        match(pool, size=1)
        match(pool["pfsp"], games=int(totals[credit]), draws=0)
        ck(len(pool["banks"]) == 2 and len(pool["entries"]) == 1, "pool sizes")
        for b, obj in enumerate(pool["banks"]):
            g = int(banks[credit, b])
            match(obj, games=g, opponent="self@0", pending=None, group="all", epochs_to_align=0)
            w = round(obj["winrate"] * g)
            d = obj["draws"]
            ck(
                type(d) == int
                and w >= 0
                and d >= 0
                and w + d <= g
                and math.isclose(obj["winrate"] * g, w, abs_tol=1e-8)
                and math.isclose(obj["score"] * g, w + d / 2, abs_tol=1e-8),
                "bank arithmetic",
            )
            v = [w, d, g - w - d]
            ck((prev[b] <= v).all(), "bank count regression")
            prev[b] = v
        entry = pool["entries"][0]
        match(entry, games=int(totals[credit]), name="self@0", step=0)
        ck(
            math.isclose(
                entry["score"] * totals[credit], prev[:, 0].sum() + prev[:, 1].sum() / 2, abs_tol=1e-8
            ),
            "overall bank score",
        )
    state = read(root / "pool/state.json")
    g = int(totals[n])
    w, d = map(int, prev.sum(axis=0)[:2])
    m = root / "pool" / f"momentum-{2 * B * n:09d}.bin"
    match(state, global_step=3 * n * B, update_index=n, checkpoint=str(final), momentum=str(m))
    match(
        state["counts"],
        game_steps=2 * n * B,
        learner_steps=n * B,
        opponent_game_decisions=n * B,
        matches=g,
        map_matches=snapshots[n],
    )
    ck(state["counts"]["telemetry"][12] == g, "telemetry episodes")
    match(state["pool"], pool=[dict(path=str(start), name="self@0", permanent=False)], num_banks=2, picks=[])
    ck(len(state["pool"]["banks"]) == 2 and not (root / "pool.jsonl").read_bytes(), "pool swaps")
    for i, bank in enumerate(state["pool"]["banks"]):
        match(
            bank,
            hist_n=int(banks[n, i]),
            hist_wins=int(prev[i, 0]),
            hist_draws=int(prev[i, 1]),
            cur_opp_path=str(start),
            pending_opp_path=None,
            opp_started_step=0,
            num_hist_envs=96,
            group="all",
        )
    match(state, ledger={str(start): dict(step=0, learner_steps=0, name="self@0", wins=w, draws=d, games=g)})
    ck(m.stat().st_size == (3775744 * 3 + 1) * 4, "momentum size")
    mom = np.memmap(m, mode="r", dtype="<f4")
    ck(np.isfinite(mom).all() and mom[-1] == 2 * n, "optimizer clock")
    return over, ou


def identity(path, shape, steps):
    side = Path(str(path) + ".json")
    data = read(side)
    h = digest(path)
    match(
        data,
        **shape,
        schema=1,
        backend="pufferlib-native",
        precision="float32",
        step_unit="physical_player_decisions",
        step=2 * steps,
        learner_steps=steps,
        action_sizes=[256, 16, 5],
        weights_sha256=h,
    )
    ck(path.stat().st_size == 3775744 * 4, "weight size")
    arr = np.fromfile(path, dtype="<f4")
    ck(np.isfinite(arr).all(), "nonfinite weights")
    return dict(sha256=h, metadata_sha256=digest(side)), data["config"], arr


def motion(a, b):
    result = {}
    for name, lo, rows in [
        ("aim", 2011392, 144),
        ("buttons", 2085120, 16),
        ("hold", 2093312, 5),
        ("mingru", 2989312, 1536),
    ]:
        sl = slice(lo, lo + rows * 512)
        delta = (a[sl].astype(np.float64) - b[sl]).reshape(rows, 512)
        touched = np.flatnonzero((delta != 0).any(axis=1)).tolist()
        ck(touched, "no movement: " + name)
        if name == "hold":
            result["changed_hold_indices"] = touched
        result[name] = dict(
            changed=int(np.count_nonzero(delta)),
            total=rows * 512,
            rows_changed=len(touched),
            rms=float(np.mean(delta**2) ** 0.5),
        )
    return result


def audit(p, s, n, spec, h, maps):
    guard()
    r = read(p / "receipt.json", h, True)
    outputs = {k: digest(p / k) for k in FILES}
    match(r, outputs=outputs)
    root = p / "train"
    step = n * B
    start = root / "checkpoints/policy-000000000.bin"
    final = start.with_name(f"policy-{2 * step:09d}.bin")
    ck(
        set(start.parent.iterdir()) == {f for f0 in (start, final) for f in (f0, Path(str(f0) + ".json"))},
        "checkpoint inventory",
    )
    shape = spec["proposal"]["trials"][str(s)]["shape"]
    initial, cfg, a = identity(start, shape, 0)
    end, actual, b = identity(final, shape, step)
    ck(
        initial["sha256"] == BASE != end["sha256"] and sha(enc(cfg)) == spec["configs"][p.name],
        "parent or pinned config",
    )
    rows = table(s)
    ck(csv(rows) == (p / "lineups.txt").read_bytes(), "lineups")
    match(
        cfg,
        evaluation_baseline=None,
        evaluation_baseline_identity=None,
        training_maps=maps,
        steps=2 * step,
        learner_steps=step,
    )
    match(cfg["loadouts"], mode="set", lineups=rows, set_file=str(p / "lineups.txt"), learner_first=True)
    env = cfg["native"]["env"]
    match(
        env,
        players=2,
        action_repeat=4,
        learner_delay=0,
        observation_delay=9,
        stocks=0,
        banks=2,
        historical_every=1,
        scripted_kinds=0,
        warmup_ticks=240,
        max_episode_ticks=10800,
        loadout_learner_first=1,
        mirror_share_ppm=0,
    )
    masks = [env["training_map_mask" + i] for i in ("", "_hi", "_2", "_3")]
    ck([i for i in range(124) if masks[i // 31] & (1 << (i % 31))] == maps, "map masks")
    for branch in (cfg, cfg["selfplay"], cfg["native"], env, cfg["native"]["train"]):
        match(branch, seed=s)
    cfg.update(evaluation_baseline=str(start), evaluation_baseline_identity=initial)
    ck(
        enc(cfg) == enc(actual) == enc(read(root / "config.json"))
        and outputs["train/style.bin"] == cfg["style"]["sha256"],
        "final config or style",
    )
    text = (p / "train.log").read_text()
    ck(
        all(
            x in text
            for x in (
                "policy v4/v5 chain",
                "packed observation rows",
                "3 groups, 96 of 144 rows per buffer, H=512, layers=1, zero_copy=0 (actions 0), tf32=0, bf16=0, sparse_obs=1",
                "memcpys captured in the graph",
                "v4 train graph: slot 0",
                "v4 train graph: slot 1",
            )
        )
        and not re.search(
            "fallback|error|failure|illegal|split|segfault|traceback|out of memory", text, re.I
        ),
        "native log",
    )
    ck(
        enc(parse(text.splitlines()[0].removeprefix("Effective loadouts: "))) == enc(cfg["loadouts"]),
        "loadout log",
    )
    banks, totals, snap, info = trace(p, s, n, rows, maps, start)
    over, ou = metrics(root, n, banks, totals, snap, start, final)
    games = int(totals[-1])
    ck(outputs["train/status.json"] == outputs["train/result.json"] and games > 0, "status/result")
    match(
        read(root / "result.json"),
        status="complete",
        step=2 * step,
        learner_steps=step,
        target_steps=2 * step,
        target_learner_steps=step,
        checkpoint=str(final),
        matches=games,
    )
    expected = dict(
        pin=PIN,
        seed=s,
        updates=n,
        initial=initial,
        endpoint=end,
        path=str(final),
        outputs=outputs,
        learner_steps=step,
        physical_steps=2 * step,
        padded_steps=3 * step,
        matches=games,
        bank_games=banks[-1].tolist(),
        motion=motion(a, b),
        overflow=over,
    )
    ck(sha(enc(expected)) == h == digest(p / "receipt.json"), "reconstructed receipt")
    return dict(
        seed=s,
        updates=n,
        endpoint=end["sha256"],
        matches=games,
        banks=banks[-1].tolist(),
        overflow=over,
        overflow_updates=ou,
        **info,
    )


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("canary")
    modes.add_parser("full").add_argument("--closure-sha256", required=True)
    args = parser.parse_args()
    full = args.mode == "full"
    p = A / ("br01" if full else "br01-canary")
    h = args.closure_sha256 if full else CAN
    ck(re.fullmatch("[0-9a-f]{64}", h) and (not full or h != CAN), "invalid external closure SHA")
    if full:
        WATCH.extend(
            [p, p / "panel"]
            + [
                A / k
                for k in "response01 horizon01 teacher_screen01 defense01 mirror01 mirror01-canary bank-route-01 single01 dc01-canary defense01/gate horizon01/panel br01-screen bridge01 bridge02 mirror01/panel".split()
            ]
        )
    guard()
    close = read(p / "complete.json", h, True)
    ck(set(close) == {"allocation", "records"}, "closure schema")
    plan = read(p / "plan.json", close["allocation"], True)
    spec = plan["spec"]
    ck(sha(enc(spec)) == PIN and set(plan) == {"pin", "upstream", "spec"}, "allocation pin or schema")
    if full:
        ck(digest(A / "br01-canary/complete.json") == CAN, "canary digest")
    match(plan, pin=PIN, upstream=dict(UP, canary=CAN) if full else UP)
    match(spec, screen=UP["screen"], summary=UP["summary"])
    match(spec["proposal"]["parent"], sha256=BASE)
    checked = 0
    for f, expected in spec["sources"].items():
        if f.startswith("native/artifacts/rl/br01-screen/"):
            continue
        ck(digest(ROOT / f) == expected, "source drift: " + f)
        checked += 1
    ck(checked == 20, "source count")
    maps = sorted(read(ROOT / "native/data/map-sets.json")["training-111"])
    ck(len(set(maps)) == len(maps) == 111, "map set")
    order = seeds()
    ck(order == [27579, 30518, 38969, 30381, 38067, 38683, 38315], "seed draw")
    draws = read(ROOT / "train/research/br_design/draws.json")["tables"]
    for s in order:
        ck(sha(csv(table(s))) == draws[str(s)]["sha256"], "draw pin " + str(s))
    units = order[:-1] if full else order[-1:]
    n = 10000 if full else 100
    trials = spec["trials" if full else "canary"]
    ck(
        [j["seed"] for j in trials] == units and set(close["records"]) == {"broad_" + str(s) for s in units},
        "job set or order",
    )
    report = []
    for s, j in zip(units, trials):
        name = "broad_" + str(s)
        job = p / name
        match(j, table_seed=s, name=name, updates=n)
        argv = j["argv"]
        for flag, v in {
            "--seed": s,
            "--steps": n * B,
            "--output": job / "train",
            "--loadout-set": job / "lineups.txt",
            "--learner-delay": 0,
            "--workers": 192,
            "--banks": 2,
            "--horizon": 128,
            "--schedule-steps": 10000 * B,
        }.items():
            ck(argv.count(flag) == 1 and argv[argv.index(flag) + 1] == str(v), "argv " + flag)
        try:
            report.append(audit(job, s, n, spec, close["records"][name], maps))
        except Exception as e:
            raise RuntimeError(f"unit {s}: {e}") from e
    ck(len({r["endpoint"] for r in report}) == len(units), "duplicate endpoints")
    guard()
    ck(digest(p / "plan.json") == close["allocation"] and digest(p / "complete.json") == h, "closure drift")
    print(
        enc(
            dict(
                mode=args.mode,
                closure=h,
                pin=PIN,
                checked_sources=checked,
                skipped_sources=["Step 0 plan and summary (pins only)"],
                table_pins=len(order),
                boundaries=(n + 1) * 192 * len(units),
                learner_decisions=n * B * len(units),
                units=report,
            )
        ).decode(),
        end="",
    )


if __name__ == "__main__":
    main()
