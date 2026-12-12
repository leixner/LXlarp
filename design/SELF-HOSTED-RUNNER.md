# A self-hosted runner for LXlarp

LXlarp's CI can run trusted jobs on the maintainer's own Windows PC instead of GitHub's `windows-2025` machines.
The PC keeps warm caches (sccache, Rust crates), so builds are faster, and it has a real GPU.

## What runs where

| Event | Workflow | Runner |
|---|---|---|
| Pull request (any author, any branch) | Build and test | always GitHub-hosted `windows-2025` |
| Push to `main` | Build and test, Release checks | self-hosted when `LXLARP_SELF_HOSTED` is `true`, else `windows-2025` |
| Manual run (Actions → Run workflow) | Build and test, Release checks | the same as a push |

Only maintainers can push to `main` or start a manual run, so only code that is already merged or written by a
maintainer reaches the PC. **A pull request's code never runs on the self-hosted runner.** LXlarp is a public
repository, and GitHub advises against self-hosted runners for public repositories because a pull request can
change the workflow and build scripts it runs.

The switch is the repository variable `LXLARP_SELF_HOSTED` (Settings → Secrets and variables → Actions →
Variables). Without it, or with any value but `true`, every job stays on GitHub's machines. Set it only once a
runner is online: a job for a self-hosted label waits until such a runner picks it up.

## Setting up the PC

Runners belong to one repository on a personal account, so the theatreplatform runners cannot take LXlarp's jobs.
Install separate runner instances for LXlarp; they live in their own folders, run as their own services, and
coexist with the others.

### 1. Tools the build needs (once, machine-wide)

- Visual Studio 2022 Build Tools with **Desktop development with C++**: MSVC v143, a Windows 11 SDK (which also
  brings DXC), and **C++ CMake tools for Windows** (CMake and Ninja).
- PowerShell 7 (`pwsh`) and Git for Windows, both on the machine-wide PATH.

### 2. A separate Windows user for the runner

Run the runner as a standard user of its own, not as your account. It then cannot read your documents, game
files, saves or browser data. In an administrator PowerShell:

```powershell
$password = Read-Host -AsSecureString "Password for lxlarp-runner"
New-LocalUser -Name "lxlarp-runner" -Password $password -PasswordNeverExpires -Description "GitHub Actions runner for LXlarp"
New-Item -ItemType Directory -Force C:\actions-runners\lxlarp-1
icacls C:\actions-runners\lxlarp-1 /grant "lxlarp-runner:(OI)(CI)M"
```

Then install the pinned Rust toolchain for that user (the release check builds the shaders and the Rust-linked
variant with it):

```powershell
runas /user:lxlarp-runner pwsh
```

In the window that opens, install rustup from rustup.rs, then:

```powershell
rustup toolchain install 1.98.1-x86_64-pc-windows-msvc --profile minimal
```

### 3. Register the runner

1. On GitHub: **leixner/LXlarp → Settings → Actions → Runners → New self-hosted runner → Windows, x64**. The page
   shows the download and a `config.cmd` line with a one-time registration token. Never paste that token anywhere
   else; it expires after an hour.
2. In an administrator PowerShell in `C:\actions-runners\lxlarp-1`, run the page's download steps, then
   `config.cmd` with the page's URL and token plus these options:

   ```powershell
   .\config.cmd --url https://github.com/leixner/LXlarp --token <token from the page> --name "$env:COMPUTERNAME-lxlarp-1" --labels lxlarp --work _work --runasservice --windowslogonaccount ".\lxlarp-runner" --windowslogonpassword "<that user's password>"
   ```

   The runner gets the labels `self-hosted`, `Windows`, `X64` and `lxlarp`; the workflows ask for exactly these.
3. For a second runner, repeat in `C:\actions-runners\lxlarp-2` with `--name "$env:COMPUTERNAME-lxlarp-2"`. Two
   runners let a push's Build and test and both Release check jobs run partly in parallel; they also compete with
   the theatreplatform runners and the game for CPU.

### 4. Repository settings

- **Settings → Actions → General → Approval for running fork pull request workflows from contributors:**
  "Require approval for all outside collaborators". Pull requests run on GitHub's machines regardless; this keeps
  a maintainer's eye on every outside run.
- **Settings → Secrets and variables → Actions → Variables:** add `LXLARP_SELF_HOSTED` = `true`.

### 5. Check it

Actions → Build and test → Run workflow on `main`. The job's "Set up job" step names the runner; it should be
`<PC>-lxlarp-1`. Then Actions → Release checks → Run workflow.

## Running it

- **To stop using the PC:** set `LXLARP_SELF_HOSTED` to `false` (or delete it). Jobs go back to GitHub's machines at
  once. Stop the service with `Stop-Service "actions.runner.leixner-LXlarp.*"` if the PC is busy, for example while
  playing.
- **Caches:** sccache keeps its cache in the runner user's `%LOCALAPPDATA%\Mozilla\sccache` (up to 10 GB by
  default); Rust's crates in its `%USERPROFILE%\.cargo`. The build folders under `_work\_temp` are emptied after
  each job.
- **GPU tests:** a runner installed as a service runs in session 0. Creating a D3D12 device there works on recent
  NVIDIA drivers, but nothing shows on screen. Any test that needs a desktop would need the runner started
  interactively (`run.cmd`) instead.
- **Removing it:** `.\config.cmd remove --token <removal token from the Runners page>` in its folder, then delete
  the folder and, when no runner is left, the `lxlarp-runner` user.
