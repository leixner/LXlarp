# CI's build and tests (.github/workflows/ci.yml); runs the same on a developer's machine:
#   .github/ci/build-and-test.ps1 -Bin <build folder> [-BuildOnly | -Unit | -Refdiff] [-UseSccache]
# With no switch it does all three. The build runs inside vcvars64 with the newest Windows SDK added
# (as build.ps1 does). Defaults to Debug without Rust. Use separate build directories per configuration.
#
# larp_unit is run directly, not through ctest: a test that already fails on main is listed in
# known-failures.txt and does not fail the job; any other failure does, and so does a run that ends
# without its summary line (a crash). A listed test that passes is reported, so the list stays honest.
param([Parameter(Mandatory)][string]$Bin, [switch]$BuildOnly, [switch]$Unit, [switch]$Refdiff, [switch]$UseSccache,
      [ValidateSet('Debug','RelWithDebInfo')][string]$Configuration = 'Debug',
      [switch]$RustGpu, [switch]$ForkRelease, [switch]$FetchRust, [switch]$ConfigureOnly)
$ErrorActionPreference = 'Stop'
$all = -not ($BuildOnly -or $Unit -or $Refdiff)
$src = (Resolve-Path "$PSScriptRoot\..\..").Path

function Invoke-InVs([string]$command) {
  $installer = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer"
  $env:PATH = "$installer;$env:PATH"  # vcvars64.bat looks for vswhere.exe on the PATH
  $vs = & "$installer\vswhere.exe" -latest -products * -property installationPath
  $vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
  $kits = "${env:ProgramFiles(x86)}\Windows Kits\10"
  $sdk = (Get-ChildItem "$kits\Include" -Directory | Where-Object { Test-Path "$($_.FullName)\ucrt" } |
          Sort-Object { [version]$_.Name } | Select-Object -Last 1).Name
  $inc = 'ucrt', 'um', 'shared', 'winrt', 'cppwinrt' | ForEach-Object { "$kits\Include\$sdk\$_" }
  $lib = 'ucrt', 'um' | ForEach-Object { "$kits\Lib\$sdk\$_\x64" }
  $cmd = "`"$vcvars`" >nul && set `"INCLUDE=!INCLUDE!;$($inc -join ';')`" && set `"LIB=!LIB!;$($lib -join ';')`" && " +
         "set `"PATH=$kits\bin\$sdk\x64;!PATH!`" && $command"
  cmd /v:on /c $cmd
  if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $command" }
}

if ($FetchRust -and !$RustGpu) { throw 'FetchRust requires RustGpu' }
if ($all -or $BuildOnly -or $ConfigureOnly) {
  $cacheArgs = ''
  if ($UseSccache) {
    # sccache cannot cache MSVC /Zi (shared PDB via mspdbsrv) and misparses /d1trimfile: as a second input file;
    # embed debug info (/Z7) per object and disable /d1trimfile in cached CI Debug test builds.
    $cacheArgs = ('-DCMAKE_POLICY_DEFAULT_CMP0141=NEW -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded ' +
                  '-DLARP_TRIM_FILE=OFF ' +
                  '-DCMAKE_C_COMPILER_LAUNCHER=sccache -DCMAKE_CXX_COMPILER_LAUNCHER=sccache ')
  }
  if ($ForkRelease -and !$RustGpu) {
    # The standalone Windows package has no machine-wide Visual C++ runtime prerequisite.
    $cacheArgs += '-DCMAKE_MSVC_RUNTIME_LIBRARY:STRING=MultiThreaded -DLXLARP_GPU_LTCG=ON -DLXLARP_AVX2=ON -DLXLARP_CPP_MIMALLOC=ON '
  }
  $rust = if ($RustGpu) { 'ON' } else { 'OFF' }
  $release = if ($ForkRelease) { 'ON' } else { 'OFF' }
  $toolchain = '1.98.1-x86_64-pc-windows-msvc'
  Invoke-InVs ("cmake -S `"$src`" -B `"$Bin`" -G Ninja -DCMAKE_BUILD_TYPE=$Configuration -DCMAKE_CXX_COMPILER=cl " +
               "$cacheArgs-DLARP_RUST_GPU=$rust -DLXLARP_RELEASE=$release -DLARP_RUST_TOOLCHAIN=$toolchain")
  if ($RustGpu) {
    $manifest = Join-Path (Split-Path (Resolve-Path $Bin).Path) 'ffi-manifest-rel\Cargo.toml'
    if (!(Test-Path $manifest) -or !(Select-String -Quiet -SimpleMatch 'larp_gpu_ffi_build' "$Bin\build.ninja")) {
      throw 'Expected the release Rust bridge. Check Cargo and the third_party/larp submodule.'
    }
    if ($FetchRust) {
      cargo "+$toolchain" fetch --manifest-path $manifest --target x86_64-pc-windows-msvc
      if ($LASTEXITCODE) { throw 'Cargo fetch failed' }
    }
  }
  if ($ConfigureOnly) { return }
  Invoke-InVs "cmake --build `"$Bin`" -- -k 0"
}

if ($all -or $Unit) {
  $known = Get-Content "$PSScriptRoot\known-failures.txt" | ForEach-Object { ($_ -replace '#.*$', '').Trim() } |
           Where-Object { $_ }
  # Run in the build folder, named as .\ (cmd may not search the current folder), with its stderr merged by cmd
  # so Windows PowerShell 5.1 does not turn it into errors.
  Push-Location $Bin
  try { $lines = @(cmd /c '.\larp_unit.exe 2>&1') } finally { Pop-Location }
  $lines | Write-Output
  $summary = $lines | Where-Object { $_ -match '^\d+ tests, \d+ failed$' } | Select-Object -Last 1
  if (-not $summary) { throw 'larp_unit ended without its summary line (a crash?)' }
  $failed = @($lines | ForEach-Object { if ($_ -match '^FAIL (\S+)\s*$') { $Matches[1] } })
  $new = @($failed | Where-Object { $known -notcontains $_ })
  $passing = @($known | Where-Object { $failed -notcontains $_ })
  foreach ($t in $passing) { Write-Output "::notice::$t passes now: take it out of .github/ci/known-failures.txt" }
  foreach ($t in $new) { Write-Output "::error::$t failed" }
  Write-Output "larp_unit: $summary; known failures: $($failed.Count - $new.Count); new failures: $($new.Count)"
  if ($new.Count -gt 0) { exit 1 }
  $global:LASTEXITCODE = 0  # larp_unit's own code counts the known failures; GitHub's pwsh step exits with it
}

if ($all -or $Refdiff) {
  Invoke-InVs "ctest --test-dir `"$Bin`" --output-on-failure -E `"^larp_unit$`""
}

exit 0
