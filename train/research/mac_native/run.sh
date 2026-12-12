#!/bin/bash
# From repo root, Linux. Never deploy. No Unity, HID or GUI on either host.
set -euo pipefail
umask 077
[[ $# = 1 && ( $1 = --mac || $1 = --local ) ]] || { echo 'Specify --local or --mac' >&2; exit 2; }
unset CC CFLAGS AGENT_EVAL_FAST AGENT_EVAL_CPU MAKEFLAGS MAKEFILES GNUMAKEFLAGS PYTHONOPTIMIZE
[[ $(ps -o ni= -p $$) -ge 15 && $(nproc) = 1 && $(taskset -cp $$) == *': 10' ]]
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
cd "$(dirname "$0")/../../.."
d=train/research/mac_native
work=$(mktemp -d "$PWD/$d/.probe-XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
printf '*\n' > "$work/.gitignore"
export TMPDIR=$work
stage=$work/send
puff=native/artifacts/rl/dependencies/PufferLib-42f70d6932c30ac977736f861006809c50168ba9/src
mkdir -p "$stage"/{train,sim/abi,puff}
cp Makefile "$stage/"
for c in train/{bopl_agent,bopl_shadow,policy_eval}.c sim/abi/bopl_rl.c; do
    deps=$(cc -std=gnu11 -Itrain -Isim/abi -I"$puff" -MM "$c")
    for dep in $deps; do
        case "$dep" in
          train/*.[ch]|sim/abi/*.[ch]) cp "$dep" "$stage/$dep" ;;
          "$puff"/puffernet.h) cp "$dep" "$stage/puff/" ;;
          *.o:|'\') ;;
          *) echo "Unknown dependency: $dep" >&2; exit 1 ;;
        esac
    done
done
cp "$d/check.py" "$stage/"
make -C "$stage" -j1 OUT=../linux PUFFERLIB=puff agent >&2
native/artifacts/rl/venv/bin/python -B "$d/fixture.py" "$stage"
(
    cd "$stage"
    python3 -I -B check.py ../linux/libbopl_agent.so > ../local.json
    du -sh . >&2
)
[[ $1 != --local ]] || { cat "$work/local.json"; exit 0; }
# One compressed upload; remote preflight and unpacking happen under a private /tmp directory.
# Set HOME/TMPDIR and compiler caches to scratch before invoking the build toolchain.
remote='set -eu
umask 077
pmset -g batt | grep -q "AC Power" || exit 78
[ "$(uname -m)" = arm64 ]
t=$(mktemp -d /tmp/bopl-d0-XXXXXXXX)
trap '\''rm -rf -- "$t"'\'' EXIT
cd "$t"
export HOME="$t" TMPDIR="$t" CFFIXED_USER_HOME="$t" XDG_CACHE_HOME="$t/cache" CLANG_MODULE_CACHE_PATH="$t/modules"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export COPYFILE_DISABLE=1
ulimit -c 0
tar -xzf -
pmset -g batt | grep -q "AC Power" || exit 78
make -j1 OUT=out PUFFERLIB=puff agent-mac >&2
file out/libbopl_agent.dylib >&2
pmset -g batt | grep -q "AC Power" || exit 78
python3 -I -B check.py out/libbopl_agent.dylib'
printf -v remote_q '%q' "$remote"
tar -C "$stage" -czf - . | ssh -T -oBatchMode=yes -oConnectTimeout=8 -oUpdateHostKeys=no mac \
    "nice -n 15 /usr/bin/env -i PATH=/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin /bin/bash -c $remote_q" > "$work/mac.json"
python3 -B - "$work" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
linux, mac, fixture = [json.loads((p / f).read_bytes()) for f in ['local.json', 'mac.json', 'send/receipt.json']]
assert linux['receipt_sha256'] == mac['receipt_sha256'] and linux['shim_sha256'] == fixture['linux_shim_sha256']
print(json.dumps(dict(fixture=fixture, linux=linux, mac=mac), indent=2, sort_keys=True))
if any(any(r['mismatches'][k] for k in ['packets', 'decisions', 'masks']) for r in mac['legs']):
    raise SystemExit('Mac decisions/packets or masks do not match, inspect report')
# Post-pilot regression thresholds, not claims that errors below these cannot change decisions.
if any(r['max_abs']['observation_rows'] > 1e-6 or r['max_abs']['decoder_rows'] > 1e-4 for r in mac['legs']):
    raise SystemExit('Mac floating-point drift exceeded regression limits, inspect report')
PY
