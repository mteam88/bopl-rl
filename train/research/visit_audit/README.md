# Development-visit manifest and reconciliation · 2026-12-12

**One command replaces hand-matching a balanced pair of physical development legs against the journal, launch manifests, player logs and frame streams. It checks that records agree with a frozen plan. It does not admit games, score strength or confirm anything, and it has only ever read synthetic data.**

`reconcile.py` reads a plan you freeze before play, the directories that `Tools/play_vs_agent_results.py --out` wrote, and optionally an operator's notes. It prints one JSON report on stdout and writes nothing. Standard library only; no game, GPU, network or artifacts.

```sh
# repo root
python3 -B train/research/visit_audit/reconcile.py PLAN.json ARCHIVE_DIR [ARCHIVE_DIR ...] \
    [--notes NOTES.json] [--plan-sha256 HEX]
```

Exit 0: every planned leg machine-consistent, every pair balanced, every attempt accounted for. Exit 1: anything else (the report says what). Exit 2: unusable plan, notes or directory; nothing is printed on stdout.

No existing tool did this. `human_audit/audit.py` re-simulates replays from fixed artifact paths, `frame_ledger` and `mac_native` check cadence and inference, `horizon/reconcile.py` is about training rows. The [human audit](../human_audit/README.md) asks for exactly this step: "reconcile aborts against a separate trial manifest".

## The plan (freeze it, then pin its hash elsewhere)

```json
{
  "schema": "visit_audit/1",
  "purpose": "development",
  "visit": "dev-01",
  "stocks": 0,
  "files": {"model": "<sha256>", "sidecar": "<sha256>", "game": "<sha256>",
            "assembly": "<sha256>", "library": "<sha256>", "shadow_library": "<sha256>"},
  "legs": [
    {"leg": "A1", "pair": "A", "bot_seat": 1, "seed": 1001, "map": 0, "bot_kit": "16,28,14",
     "human_kit": "16,28,14", "human_keyboard": true, "rounds": 1},
    {"leg": "A2", "pair": "A", "bot_seat": 2, "seed": 2002, "map": 0, "bot_kit": "16,28,14",
     "human_kit": "16,28,14", "human_keyboard": true, "rounds": 1}
  ]
}
```

- `files` uses the key names of `SESSION-launch.json`: the installed player, its `Assembly-CSharp.dll`, the agent shim, the q32 shadow library, the `.bin` and its `.bin.json`. Hash the installed copies before the visit.
- `seed` is `BOPL_AGENT_SEED` (`--seed`). **It is the only machine join key**, so every leg needs its own; restarts of a leg reuse it. `map` is the Unity level (the journal's `map`), `rounds` the frozen number of rounds in that leg's one session.
- `human_kit` is three IDs or `"free"`. Free means the human chose: the tool then requires one identical kit across every round of both legs. `human_keyboard` is the journal's device flag for the human.
- Refused outright: any `purpose` but `development`, unknown or missing keys, a pair without exactly one leg per bot seat, or pair legs that differ in anything except seat and seed (map, both kits, device, rounds). `random` kits, a picker catalog and rosters cannot be planned.

Notes are optional: `{"visit": "dev-01", "entries": [{"session": "...", "leg": "A1" | null, "note": "..."}]}`. `null` declares an unplanned extra.

## What a leg must show

A leg is `machine_consistent` only if exactly one session carrying its seed has terminal rows, and for that session:

| Area | Required |
|---|---|
| Launch | `SESSION-launch.json` exists; its six file hashes equal the plan's (so no catalog or roster); seat and kit as planned; frames requested; each row's `launch_manifest_sha256` matches the file |
| Identity | Row hashes for policy, sidecar, player, assembly, shim and shadow equal the plan; `b` is `policy:<model hash>`; `fixed_policy_verified` true **and** recomputed with the production function |
| Seat, kit | Stored `seat_verified` / `kit_verified` true and recomputed from the row with the production functions; `duel_seat`, human side, bot kit, human kit and device as planned |
| Assignment | `map`, `base_seed`, round seed = base + round, exactly `rounds` rows in one `duel_match` |
| Clock | One bot with `policy_clock` exactly `{observation_delay_ticks: 0, repeat: 4}` (a boolean or missing clock fails); 240 warmup ticks |
| Search | `search` column present and null, and no `BOPL_AGENT_SEARCH` line in the archived Player.log |
| Bridge | `game_ended` true (a shim terminal alone is insufficient), `failed` false, one bot, not allied, two players; pickups off, hitstop clock frozen, planned stocks |
| Shadow | `shadow` = `ended` with `ticks + 1` comparisons |
| Frames | Stored `active_frames.verified` true, its SHA equals the archived stream, and `verify_trace` recomputed on that stream returns the stored ledger; rounds monotone without overlapping frame intervals; raw stream identical if present |
| Starts | Archived Player.log present; exactly one start, first and terminal marker per contiguous round from zero, matching levels and seeds; no seat-not-applied, bad-kit or frames-disabled line; no raw results left unmerged |
| Replay | Exactly one archived `.rep` for that session and round, matching journal basename and SHA |

Anything missing, malformed or of the wrong type fails that check. A pair is `balanced` when both legs pass and the human kit is identical across them.

## Attempts

Every session found, and every round any source mentions (journal row, Player.log start, frame-stream `start` / `abort`), becomes one entry in `attempts` with its evidence flags. A launch with no round is kept as `no_round_started`; a round without a terminal row as `no_terminal_row`; a session whose launch inputs drifted keeps `raw_results_unmerged`. Evidence for the same session/round is grouped. Duplicated log markers, unmerged results, conflicting frame archives, and terminal evidence (log, frames or replay) without a journal row block reconciliation even outside the selected sessions.

- `attribution: "machine"` — the session's rows, log and frame stream agree on one planned seed.
- `attribution: "manual"` — only a note places it (no seed, or a declared extra). A note can account for an attempt; it can never make a leg consistent, and a note that contradicts a machine seed is a problem.
- `attribution: null` — unaccounted. Any such attempt (including an unplanned seed not manually declared as an extra), mixed seeds in one session, one session spread over several archives or an unreadable journal row keeps `reconciled` false.

Restarts before the finished session are listed and counted per leg, not judged: decide yourself whether a round that reached a first row exposed the player to the assignment.

## What it cannot tell you

The report repeats this list under `not_checked`. Who played, with which hand or device, and whether they consented. Physical spawn side and control binding. Whether the hashed files were the ones loaded, and whether the journal, manifests or plan were edited by someone with write access (there are no signatures). Whether the plan predates play: pin `plan_sha256` where this tool cannot write. `BOPL_LEVEL_SET` and `BOPL_AGENT_SEARCH` are not in the launch manifest, so map and search-off rest on the row and the log. Display and input latency. Replay contents and world RNG. Order and timing of legs. Outcomes are never read, and two synthetic visits differing only in who won produce identical reports.

`Tools/play-vs-agent.sh` on Linux has no freeze/verify step, so its sessions have no launch manifest and fail here by design. A pilot needs a manifest-producing launcher and an instrumented build.

## Verification

```sh
taskset -c 5 nice -n 19 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s train/research/visit_audit -v
```

15 tests. Each one runs the **production archiver** (`--freeze-launch`, then `--verify-launch --frames`) on made-up bridge records in a temporary directory, so the journal, launch manifest, Player.log copy and frame archive have the real schema. Covered:

- A clean two-leg pair reconciles in process and through the command line; a wrong `--plan-sha256` exits 2.
- Single faults on the second leg (map, either kit, device, delay 9, repeat 2, boolean or missing clock, warmup, search in row or log, shadow, bridge failure, rules, team rank, seat, frames, extra or unfinished rounds, other weights / sidecar / assembly / shim, edited or removed manifest, replay, frame archive and Player.log, forged stored flags, a dropped column, a second finished session, launch drift). Each fails that leg for the named reason only, leaves the first leg consistent and keeps the attempt.
- Failed starts, an abort before the first row, a manifest-only launch, an unplanned-seed game and a paper-only note are all retained; notes account for them as manual and conflicting notes are reported.
- A note cannot supply a finished leg; a free human kit must match across legs; two archive directories work; a damaged journal line and a session split over archives are reported; 25 malformed or non-development plans are refused.
- Two pairs including three-round legs, mixed matches, global stream corruption with locally valid traces, hidden terminal evidence, malformed round fields, altered roster details and missing or duplicated log markers.

**Not tested:** any real session, Mac or Linux launcher output, or a real Player.log (the regexes follow `bridge/RlAgent.cs` log strings, not captured logs).
