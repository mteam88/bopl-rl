#!/bin/bash
# Usage: nice -n15 taskset -c <one CPU> bash build_ref.sh <empty temp dir>
set -euo pipefail
cd "$(dirname "$0")/../../.."
[[ $(ps -o ni= -p $$) -ge 15 && $(nproc) = 1 ]]
tmp=$(realpath "$1")
[[ -d "$tmp" && -z $(ls -A "$tmp") ]]
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export DOTNET_PROCESSOR_COUNT=1 DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 DOTNET_EnableDiagnostics=0
export DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE=1 DOTNET_CLI_DO_NOT_USE_MSBUILD_SERVER=1
# Follow the checked-out Gameplay and bridge symlinks, exclude stale generated files.
cp Makefile "$tmp/"
mkdir "$tmp/sim" "$tmp/offline"
rsync -aL --exclude=bin --exclude=obj sim/{Gameplay,UnityShim,Export,Native,Host} "$tmp/sim/"
cd "$tmp"
dotnet publish sim/Native/Native.csproj -c Release -r linux-x64 -m:1 --disable-build-servers \
    --source "$tmp/offline" -p:NuGetAudit=false -p:UseSharedCompilation=false -p:IlcSingleThreaded=true \
    --output "$tmp/oracle" -v:q
sha256sum oracle/BoplSimNative.so
