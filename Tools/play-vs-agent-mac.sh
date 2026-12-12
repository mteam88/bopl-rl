#!/bin/bash
# Play against a trained policy or a scripted bot in the native macOS build.
#
#   Tools/play-vs-agent-mac.sh            # pick the opponent in the game
#   Tools/play-vs-agent-mac.sh <policy-*.bin | mixed-v2-hard | ... | <name>.roster> [--kit a,b,c|random]
#                              [--seed N] [--seat 1|2|random] [--maps training|held-out|0,1,2] [--no-picker] [--frames]
#
# The opponents and their kits are chosen in the game (RlAgentPicker.cs: L3 adds,
# hold L3 removes, right stick picks, R3 edits; Ins / Del / Tab or a click on the
# keyboard) from native/artifacts/rl/human/bot-catalog.json,
# as on Linux. Tools/bot_catalog.py refreshes it when it can; without the
# league package's numpy here the catalog has no ratings, so an existing file
# (rsynced from the PowerSpec, with ratings) is kept instead. Bots whose
# checkpoint is not on this Mac are hidden. A spec (and --kit) preselects;
# --no-picker is the old fixed-agent mode (the spec, else default-agent, else
# mixed-v2-hard). --kit then fixes the order, or draws from the pool for random.
#
# A .roster (Tools/rating_roster.py) draws a different member per round; the
# shim logs the draws and play_vs_agent_results.py attributes each round.
#
# The macOS counterpart of play-vs-agent.sh: same BOPL_AGENT / BOPL_AGENT_SEED /
# BOPL_AGENT_RESULTS contract with RlAgent.cs, same result archive
# (Tools/play_vs_agent_results.py -> native/artifacts/rl/human). Differences:
# the game is Builds/macOS/BoplBattle.app (just sync-mac + just build-mac on
# the PowerSpec), the shim is libbopl_agent.dylib (`make agent-mac`,
# built here with clang) placed in the bundle's Contents/Plugins, and the
# game is launched with `open -n --env` so it runs in the GUI session (controller
# input) with the environment intact.
# BOPL_AGENT_SHADOW=1 / BOPL_AGENT_SEARCH=k,n,depth (docs/INGAME_SEARCH.md) also
# need the q32 shadow sim, libbopl_sim_q32.dylib, beside the shim: built here
# by `make agent-shadow-lib-mac` (cargo build --release --features q32) when
# native/Cargo.toml is present, else taken from native/artifacts/rl.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
APP=${BOPL_APP:-$ROOT/Builds/macOS/BoplBattle.app}
GAME=$APP/Contents/MacOS/BoplBattle
LIB=$ROOT/native/artifacts/rl/libbopl_agent.dylib
HUMAN=$ROOT/native/artifacts/rl/human
PYTHON=${PYTHON:-python3}
PLAYER_LOG="$HOME/Library/Logs/Johan Gronvall/BoplBattle/Player.log"

AGENT="" KIT="" SEED="" MAPS=${BOPL_LEVEL_SET:-} PICKER=1
SEAT=${BOPL_AGENT_SEAT:-}
FRAMES=${BOPL_AGENT_FRAMES:-0}
while [ $# -gt 0 ]; do
  case "$1" in
    --frames) FRAMES=1; shift ;;
    --seat) SEAT=${2:?--seat requires 1, 2 or random}; shift 2 ;;
    --seed) SEED=$2; shift 2 ;;
    --maps) MAPS=$2; shift 2 ;;
    --kit) KIT=${2:?--kit requires a,b,c or random}; shift 2 ;;
    --no-picker) PICKER=0; shift ;;
    -h|--help) sed -n 2,27p "$0"; exit 0 ;;
    *) AGENT=$1; shift ;;
  esac
done
case "$SEAT" in
  '') ;;
  1|2|random) export BOPL_AGENT_SEAT=$SEAT ;;
  *) echo "--seat must be 1, 2 or random (opposed local 1v1 only)" >&2; exit 2 ;;
esac
if [ -z "$AGENT" ] && [ $PICKER = 0 ]; then
  AGENT=${BOPL_AGENT_DEFAULT:-}
  [ -z "$AGENT" ] && [ -f "$HUMAN/default-agent" ] && AGENT=$(head -1 "$HUMAN/default-agent")
  [ -z "$AGENT" ] && AGENT=mixed-v2-hard
fi
case "$AGENT" in
  *.bin) AGENT=$(cd "$(dirname "$AGENT")" && pwd)/$(basename "$AGENT")
         [ -f "$AGENT" ] && [ -f "$AGENT.json" ] || { echo "checkpoint or its .json sidecar missing: $AGENT" >&2; exit 2; } ;;
  *.roster) AGENT=$(cd "$(dirname "$AGENT")" && pwd)/$(basename "$AGENT")
         [ -f "$AGENT" ] || { echo "roster missing: $AGENT" >&2; exit 2; } ;;
esac
[ -x "$GAME" ] || { echo "no build at $GAME (just sync-mac && just build-mac on the PowerSpec)" >&2; exit 2; }
# `open` would only focus a running copy; a second exec'd instance would fight over the save dir.
if pgrep -x BoplBattle >/dev/null; then
  echo "BoplBattle is already running; quit it first" >&2; exit 3
else
  [ "$?" = 1 ] || { echo "could not check for a running game" >&2; exit 3; }
fi

# Never substitute an old shim for a failed build. Prepare and verify all
# signatures before replacing either installed file (atomic per plugin).
PLUGINS=$APP/Contents/Plugins
SIM=""
make -B -C "$ROOT" agent-mac >/dev/null
if [ "${BOPL_AGENT_SHADOW:-}" = 1 ] || [ -n "${BOPL_AGENT_SEARCH:-}" ]; then
  SIM=$ROOT/native/artifacts/rl/libbopl_sim_q32.dylib
  if [ -f "$ROOT/native/Cargo.toml" ]; then
    make -C "$ROOT" agent-shadow-lib-mac >/dev/null
  fi
fi
mkdir -p "$PLUGINS"
STAGE=$(mktemp -d "$PLUGINS/.install.XXXXXXXX")
trap 'rm -rf "$STAGE"' EXIT
stage_plugin() {
  local dest="$STAGE/${1##*/}"
  [ -s "$1" ] || { echo "missing or empty plugin: $1" >&2; exit 2; }
  [ ! -d "$PLUGINS/${1##*/}" ] || { echo "invalid plugin destination" >&2; exit 2; }
  cp "$1" "$dest"
  codesign -s - -f "$dest"
  codesign --verify "$dest"
}
stage_plugin "$LIB"
if [ -n "$SIM" ]; then stage_plugin "$SIM"; fi
mv -f "$STAGE"/*.dylib "$PLUGINS/"
rmdir "$STAGE"
trap - EXIT
export DYLD_LIBRARY_PATH="$PLUGINS${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"

mkdir -p "$HUMAN"
SESSION=$(date +%Y%m%d-%H%M%S)
RESULTS=$HUMAN/.session-$SESSION.jsonl
[ -n "$SEED" ] || SEED=$(( $(date +%s) % 1000000000 ))
ROSTER_LOG=$HUMAN/.session-$SESSION.roster.jsonl
export BOPL_AGENT_SEED=$SEED BOPL_AGENT_RESULTS=$RESULTS BOPL_AGENT_ROSTER_LOG=$ROSTER_LOG
CATALOG=""
if [ $PICKER = 1 ]; then
  CATALOG=$HUMAN/bot-catalog.json
  # Keep a rated catalog over a fresh unrated one (no numpy/scipy here).
  if "$PYTHON" "$ROOT/Tools/bot_catalog.py" --out "$CATALOG.new" 2>/dev/null \
     && { [ ! -f "$CATALOG" ] || "$PYTHON" -c 'import json,sys; sys.exit(0 if any(b["rating"] is not None for b in json.load(open(sys.argv[1]))["bots"]) else 1)' "$CATALOG.new"; }; then
    # Bots added to the catalog by hand (not league members, e.g. allkit-1-14667m)
    # stay in front, and stay the default if they were.
    [ -f "$CATALOG" ] && "$PYTHON" - "$CATALOG" "$CATALOG.new" <<'EOF'
import json, sys
old, new = (json.load(open(p)) for p in sys.argv[1:3])
ids = {b['id'] for b in new['bots']}
kept = [b for b in old['bots'] if b['id'] not in ids]
if kept:
    new['bots'] = kept + new['bots']
    if old.get('default', {}).get('bot') in {b['id'] for b in kept}:
        new['default'] = old['default']
    json.dump(new, open(sys.argv[2], 'w'), indent=1)
EOF
    mv -f "$CATALOG.new" "$CATALOG"
  else
    rm -f "$CATALOG.new"
  fi
  [ -f "$CATALOG" ] || { echo "no bot catalog ($CATALOG)" >&2; exit 2; }
fi
# The game's BOPL_LEVEL_SET takes Unity levels; --maps takes canonical RL map
# ids, a named map set, or a campaign role. map_set.py validates/translates the
# selection; the identity-124 catalogue maps every RL id 0-123 to the same level.
if [ -n "$MAPS" ]; then
  LEVELS=$("$PYTHON" "$ROOT/eval/map_set.py" levels "$MAPS") || { echo "bad --maps $MAPS" >&2; exit 2; }
  export BOPL_LEVEL_SET=$LEVELS
fi
echo "agent ${AGENT:-chosen in the game}${KIT:+ kit $KIT}  seed $SEED${SEAT:+ bot seat $SEAT}  maps ${MAPS:-all}${LEVELS:+ (levels $LEVELS)}  results $RESULTS"
[ -n "$AGENT" ] && echo "$AGENT" > "$HUMAN/last-agent"

# Launch through `open` so the process joins the user's GUI session: a game
# exec'd from an ssh shell lives in the ssh audit session, where the Input
# System sees no HID controllers. `open --env` (macOS 14+) carries the
# variables; Mono finds the shim in Contents/Plugins without DYLD_LIBRARY_PATH.
ENVARGS=(--env "BOPL_AGENT_SEED=$BOPL_AGENT_SEED"
         --env "BOPL_AGENT_RESULTS=$BOPL_AGENT_RESULTS" --env "BOPL_AGENT_ROSTER_LOG=$BOPL_AGENT_ROSTER_LOG")
[ -n "${BOPL_DEMOLOG:-}" ] && ENVARGS+=(--env "BOPL_DEMOLOG=$BOPL_DEMOLOG")
[ -n "$SEAT" ] && ENVARGS+=(--env "BOPL_AGENT_SEAT=$SEAT")
[ -n "${BOPL_LEVEL_SET:-}" ] && ENVARGS+=(--env "BOPL_LEVEL_SET=$BOPL_LEVEL_SET")
[ -n "$AGENT" ] && ENVARGS+=(--env "BOPL_AGENT=$AGENT")
[ -n "$KIT" ] && ENVARGS+=(--env "BOPL_AGENT_KIT=$KIT")
[ -n "$CATALOG" ] && ENVARGS+=(--env "BOPL_AGENT_CATALOG=$CATALOG" --env "BOPL_AGENT_ROOT=$ROOT")
[ -n "${BOPL_AGENT_SHADOW:-}" ] && ENVARGS+=(--env "BOPL_AGENT_SHADOW=$BOPL_AGENT_SHADOW")
[ -n "${BOPL_AGENT_SEARCH:-}" ] && ENVARGS+=(--env "BOPL_AGENT_SEARCH=$BOPL_AGENT_SEARCH")
# Hash the signed copies, not the compiler output. A failed launch must
# not archive a previous run's Player.log or consume a stale results file.
ARCHIVE=("$PYTHON" "$ROOT/Tools/play_vs_agent_results.py" "$RESULTS" --game "$GAME"
         --library "$PLUGINS/${LIB##*/}" --out "$HUMAN" --player-log "$PLAYER_LOG" --roster-log "$ROSTER_LOG")
if [ "$FRAMES" = 1 ]; then
  ENVARGS+=(--env BOPL_AGENT_FRAMES=1)
  ARCHIVE+=(--frames)
fi
[ -n "$SIM" ] && ARCHIVE+=(--shadow-library "$PLUGINS/${SIM##*/}")
[ -n "$AGENT" ] && ARCHIVE+=(--agent "$AGENT")
[ -n "$SEAT" ] && ARCHIVE+=(--seat "$SEAT")
[ -n "$CATALOG" ] && ARCHIVE+=(--catalog "$CATALOG")
[ -n "$KIT" ] && [ "$PICKER" = 0 ] && ARCHIVE+=(--kit "$KIT")
"${ARCHIVE[@]}" --freeze-launch
open -W -n -a "$APP" "${ENVARGS[@]}"
"${ARCHIVE[@]}" --verify-launch
