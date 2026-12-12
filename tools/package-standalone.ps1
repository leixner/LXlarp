# PowerShell 7. Build an independent, allowlisted NVIDIA ZIP from a native build.
param([Parameter(Mandatory)][string]$Bin, [Parameter(Mandatory)][string]$Output,
      [string]$Source = "$PSScriptRoot\..\third_party\larp", [string]$Cache)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$Bin = (Resolve-Path -LiteralPath $Bin).Path
$version = (Get-Content -Raw -LiteralPath "$root\VERSION").Trim()
if ($version -cnotmatch '^(0|[1-9][0-9]{0,5})(\.(0|[1-9][0-9]{0,5})){2}$') { throw 'Invalid VERSION' }
$tag = "lxlarp-$version"
$config = Get-Content -LiteralPath "$Bin\CMakeCache.txt"
foreach ($entry in @('CMAKE_BUILD_TYPE:STRING=RelWithDebInfo','LXLARP_RELEASE:BOOL=ON','LARP_CPP_GPU:BOOL=ON','LARP_RUST_GPU:BOOL=OFF')) {
  if ($config -cnotcontains $entry) { throw "Expected $entry in CMakeCache.txt" }
}
if (!($config -cmatch '^CMAKE_MSVC_RUNTIME_LIBRARY:[^=]+=MultiThreaded$')) { throw 'Build with the static CRT' }
$commit = git -C $root rev-parse --short HEAD
if ($LASTEXITCODE) { throw 'Cannot identify checkout' }
$build = & "$Bin\larp.exe" --version
if ($LASTEXITCODE -ne 0 -or !($build -cmatch ("^" + [regex]::Escape("LXlarp++ $tag ($commit) ")))) {
  throw "Expected LXlarp++ $tag ($commit). Reconfigure and rebuild."
}
$dir = [IO.Directory]::CreateDirectory($Output).FullName
$name = "$tag-windows-nvidia.zip"
$zip = Join-Path $dir $name
if ((Test-Path -LiteralPath $zip) -or (Test-Path -LiteralPath "$zip.sha256")) { throw "Output already exists for $tag" }
$work = Join-Path $dir "stage-$([guid]::NewGuid())"
$pkg = "$work\archive\LXlarp"
[void][IO.Directory]::CreateDirectory("$pkg\bin")
& "$PSScriptRoot\build-shaders.ps1" -Work "$work\driver" -Source $Source
Move-Item -LiteralPath "$work\driver\src\target\shader-replace" -Destination "$pkg\bin"
Copy-Item -LiteralPath "$Bin\LXlarp.exe","$root\LICENSE","$root\THIRD-PARTY-NOTICES.md" -Destination $pkg
Copy-Item -LiteralPath "$Bin\larp.exe" -Destination "$pkg\bin"
# Ship the driving profile without the diagnostic timers.
Get-Content -LiteralPath "$root\tools\perf-homie\optimized.txt" |
  Where-Object { $_ -cmatch '^LARP_[A-Z0-9_]+=1$' -and $_ -cne 'LARP_SUBMIT_TIMES=1' } |
  Set-Content -LiteralPath "$pkg\bin\neo-switches.txt" -Encoding ascii
foreach ($file in 'README.txt','runtime.json','setup-runtime.ps1','options.ini','configure.cmd') {
  Copy-Item -LiteralPath "$root\packaging\$file" -Destination $pkg
}
foreach ($mode in 'series-x','series-s') {
  @('@echo off', ('"%~dp0LXlarp.exe" --play --' + $mode), 'exit /b %errorlevel%') |
    Set-Content -LiteralPath "$pkg\$mode.cmd" -Encoding ascii
}
& "$pkg\setup-runtime.ps1" -Group base -Cache $Cache
$tag | Set-Content -LiteralPath "$pkg\bin\package.txt" -Encoding ascii
'1' | Set-Content -LiteralPath "$pkg\bin\standalone.txt" -Encoding ascii
@"
LXlarp++ $version (Windows NVIDIA) - experimental standalone
Build: $tag ($commit)
Source: https://github.com/leixner/LXlarp/commit/$commit
"@ | Set-Content -LiteralPath "$pkg\BUILD.txt" -Encoding ascii
[IO.Compression.ZipFile]::CreateFromDirectory("$work\archive", "$work\package.zip")
[IO.File]::Move("$work\package.zip",$zip)
$hash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
"$hash  $name" | Set-Content -LiteralPath "$zip.sha256" -Encoding ascii
Write-Output "$hash  $zip"
