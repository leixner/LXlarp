# Smoke-test the extracted ZIP, never a developer's existing installation.
param([Parameter(Mandatory)][string]$Zip, [switch]$Graphics, [string]$Cache)
$ErrorActionPreference = 'Stop'
$file = Get-Item -LiteralPath $Zip
if ((Get-Content -Raw -LiteralPath "$Zip.sha256").Trim() -cne "$((Get-FileHash -LiteralPath $Zip).Hash)  $($file.Name)") {
  throw 'Package checksum mismatch'
}
$tag = 'lxlarp-' + (Get-Content "$PSScriptRoot\..\VERSION" -Raw).Trim()
$stage = Join-Path $file.DirectoryName "test-$([guid]::NewGuid())"
[IO.Compression.ZipFile]::ExtractToDirectory($file.FullName,$stage)
$pkg = "$stage\LXlarp"
if ((Get-Content "$pkg\bin\package.txt") -cne $tag -or
    !(Select-String -Quiet -SimpleMatch "Build: $tag (" "$pkg\BUILD.txt")) {
  throw 'Package identity mismatch'
}
foreach ($item in 'LXlarp.exe','bin/larp.exe','bin/standalone.txt','options.ini','configure.cmd','series-s.cmd','series-x.cmd') {
  if (!(Test-Path -LiteralPath "$pkg\$item" -PathType Leaf)) { throw "Missing $item" }
}
foreach ($item in 'LarpNeo.exe','bin/launch.ps1','game-dir.txt','cache','data','logs','bin/dlss','bin/D3D12') {
  if (Test-Path -LiteralPath "$pkg\$item") { throw "Unexpected ZIP entry $item" }
}
$profile = Get-Content -LiteralPath "$pkg\bin\neo-switches.txt"
foreach ($flag in 'LARP_SUBMIT_AHEAD=1','LARP_ASYNC_SIGNAL=1','LARP_OPT_FENCE_WAIT=1','LARP_FED_DIRECT=1') {
  if ($profile -cnotcontains $flag) { throw "Missing $flag" }
}
if ($profile -match '^LARP_.*TIMES=') { throw 'Unexpected profiling switch' }
if (@(Get-ChildItem "$pkg\bin\shader-replace" -Recurse -File).Count -ne 243) { throw 'Incomplete shader pack' }
& "$pkg\setup-runtime.ps1" -Group base -VerifyOnly
if ($Graphics) {
  & "$pkg\setup-runtime.ps1" -Group graphics -Cache $Cache
  & "$pkg\setup-runtime.ps1" -Group graphics -VerifyOnly
}
$version = & "$pkg\bin\larp.exe" --version
if ($LASTEXITCODE -or !($version -cmatch [regex]::Escape("LXlarp++ $tag "))) { throw 'Version failed' }
$help = & "$pkg\bin\larp.exe" --help
if ($LASTEXITCODE -or !($help -match 'translate')) { throw 'Help failed' }
$render = Start-Process -FilePath "$pkg\LXlarp.exe" -ArgumentList "--render-test `"$stage\render`"" -WindowStyle Hidden -Wait -PassThru
if ($render.ExitCode -or !(Get-ChildItem "$stage\render" -Filter '*.png')) { throw 'Launcher render failed' }
Write-Output "Verified $tag at $pkg"
