# Write one complete experimental switch file to a new path, leaving live settings alone.
param(
  [Parameter(Mandatory)][ValidateSet('base','driving','compute','combined','waves','scatter','bcpack')]
  [string]$Profile,
  [Parameter(Mandatory)][string]$Output
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Output) { throw "Choose a new output file. $Output already exists." }
$lines = @(Get-Content -LiteralPath "$PSScriptRoot\optimized.txt")
if ($Profile -ne 'base') {
  $lines += @(
    '# Neo Test 9. Keep shader translation unchanged for the first warm driving comparison.'
    'LARP_SHARE_LIVE_PSO=1'
    'LARP_TEXTURE_PACK=1'
    'LARP_COMPUTE_LANE=1'
  )
}
switch ($Profile) {
  'compute' {
    # Restore the original five recording threads, which permits title-side async compute.
    $lines += 'LARP_SUBRENDER_WORKERS=5'
  }
  'scatter' { $lines += 'LARP_HEAP_SCATTER=1' }
  'bcpack' { $lines += 'LARP_BCPACK_PACKED=1' }
  { $_ -in 'combined','waves' } {
    $lines += @(
      '# Changing translation settings can cause a long pipeline rebuild.'
      'LARP_DXIL_LAYOUT=sdk'
      ('LARP_SHADER_OPT=' + $Profile.ToLowerInvariant())
      'LARP_NATIVE_F16=convert'
      'LARP_FAST_MINMAX=1'
      'LARP_TABLE_BOUNDS=1'
      'LARP_WIDE_SMEM=1'
    )
  }
}
$lines | Set-Content -LiteralPath $Output -Encoding ascii
