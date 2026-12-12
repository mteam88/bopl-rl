#!/usr/bin/env bash
# No game, package dependencies, network restore, repo build outputs or GPU.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export DOTNET_CLI_HOME="$work" DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE=1 CUDA_VISIBLE_DEVICES=''
cd "$work"
cp "$here"/../../../bridge/RlFrameLedger.cs "$here"/LedgerTests.cs .
cat > Ledger.csproj <<'XML'
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType><TargetFramework>net8.0</TargetFramework>
    <LangVersion>9.0</LangVersion><TreatWarningsAsErrors>true</TreatWarningsAsErrors>
    <UseSharedCompilation>false</UseSharedCompilation><NuGetAudit>false</NuGetAudit>
  </PropertyGroup>
</Project>
XML
echo '<configuration><packageSources><clear /></packageSources></configuration>' > NuGet.Config
timeout 60 dotnet build --disable-build-servers --nologo -v:q
timeout 10 dotnet bin/Debug/net8.0/Ledger.dll
managed="$here/../../../game/Builds/Linux/BoplBattle_Data/Managed"
if [[ -f "$managed/mscorlib.dll" && -f "$managed/System.dll" ]]; then
    read -r version path < <(dotnet --list-sdks | tail -1)
    sdk="${path:1:${#path}-2}/$version"
    timeout 20 dotnet "$sdk/Roslyn/bincore/csc.dll" -nologo -noconfig -nostdlib+ -target:library -langversion:9.0 -warnaserror+ \
        -r:"$managed/mscorlib.dll" -r:"$managed/System.dll" -out:UnityLedger.dll RlFrameLedger.cs
    echo 'Unity Linux managed-reference compile passed'
else
    echo 'Unity managed-reference compile skipped (missing local DLLs)'
fi
