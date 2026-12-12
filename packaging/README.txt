LXlarp++ | Experimental Windows x64 NVIDIA build

Extract the entire ZIP into a fresh writable folder. Keep older installations
and saves separate. No Neo installation or game files are included or needed
for setup. Playing requires your own compatible game files.

1. For the recommended graphics setup, run configure.cmd. Choose Y to fetch
   Microsoft Direct3D Agility and NVIDIA DLSS from the vendors. Review their
   terms below first. Only the files listed in runtime.json are installed.
   The downloads are SHA-256 checked. No administrator access is required.
2. You can also open LXlarp.exe directly. This uses Windows' built-in Direct3D
   if Agility is absent. Some features can be unavailable. DLSS requires its
   separate download. SDL3, FidelityFX and the replacement shaders are included.
3. In LXlarp.exe choose Game folder, select the folder containing
   game_scarlett_master.exe, then choose Play. Allow time for a cold shader
   cache. Series S uses less GPU memory. Back up data before changing versions.

This beta enables an experimental performance profile in bin\neo-switches.txt.
If you see new rendering problems or hangs, close the game, rename that file
to neo-switches.disabled and relaunch. Restore the original name to re-enable it.

The launcher keeps game-dir.txt, options.ini, data, cache and logs in this
folder. After choosing a game folder you can also use series-x.cmd or series-s.cmd.

Optional graphics setup in PowerShell, from this folder:
  .\setup-runtime.ps1 -Group agility
  .\setup-runtime.ps1 -Group dlss
  .\setup-runtime.ps1 -Group base -VerifyOnly
If a file differs, setup stops. Use a clean extraction. If Windows blocks
scripts, you can still launch LXlarp.exe or install the vendor files manually
using the paths and hashes in runtime.json.

Microsoft Agility: https://www.nuget.org/packages/Microsoft.Direct3D.D3D12/1.620.2
NVIDIA DLSS: https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt
See LICENSE, THIRD-PARTY-NOTICES.md and licenses/ for included components.
Report issues at https://github.com/leixner/LXlarp/issues
