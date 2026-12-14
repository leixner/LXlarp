# LXlarp++ (Archived)

> [!IMPORTANT]
> **LXlarp++ has been decommissioned and archived.**
>
> Upstream [LarpCity Neo](https://github.com/larpcity/larpcity-neo) is now actively reviewing and merging community pull requests. Rather than maintaining a separate fork, all proven optimizations from LXlarp++ have been contributed directly upstream to **`larpcity/larpcity-neo`**:
>
> - **Merged upstream:** [#384](https://github.com/larpcity/larpcity-neo/pull/384) (async compute lane eligibility), [#386](https://github.com/larpcity/larpcity-neo/pull/386) (64 KiB upload bump arena), [#387](https://github.com/larpcity/larpcity-neo/pull/387) (opt-in `LARP_GPU_LTCG` & `LARP_AVX2`), [#389](https://github.com/larpcity/larpcity-neo/pull/389)
> - **Open upstream:** [#380](https://github.com/larpcity/larpcity-neo/pull/380) (opt-in `LARP_SUBMIT_AHEAD` async submission/present), [#385](https://github.com/larpcity/larpcity-neo/pull/385) (owner-thread `OwnerMutex` list recording), [#394](https://github.com/larpcity/larpcity-neo/pull/394) (`HostList`/`Deferred` `FlatMap`), [#395](https://github.com/larpcity/larpcity-neo/pull/395) (`draw::State` `FlatMap`), [#396](https://github.com/larpcity/larpcity-neo/pull/396) (`used_pipeline` O(1) cache), [#397](https://github.com/larpcity/larpcity-neo/pull/397) (`direct_host_list` fast path), [#398](https://github.com/larpcity/larpcity-neo/pull/398) (`Shadow`/`Batch`/submit/vertex-scan CPU opts), [#399](https://github.com/larpcity/larpcity-neo/pull/399) (descriptor staging concurrency & watch opts), [#400](https://github.com/larpcity/larpcity-neo/pull/400) (`upload_view_gpu` & direct `DrawHooks` fast paths)
>
> Please use **[larpcity/larpcity-neo](https://github.com/larpcity/larpcity-neo)** going forward. Existing LXlarp++ releases (`0.1.0`–`0.4.1`) remain available here for historical reference only.

**LXlarp++ was an unofficial community fork of [LarpCity Neo](https://github.com/larpcity/larpcity-neo), the C++ edition of LarpCity. It is not made, endorsed or supported by the LarpCity project.**

> - **Looking for LarpCity?** The regular builds, docs and support are at [larpcity/larp](https://github.com/larpcity/larp). The official C++ edition is [larpcity/larpcity-neo](https://github.com/larpcity/larpcity-neo).
> - **Please don't report LXlarp++ problems to LarpCity.** Report them [here](https://github.com/leixner/LXlarp/issues).
> - **The name:** GitHub repository names can't contain `+`, so the repository is `LXlarp`.

LarpCity is a GPL compatibility layer that runs an Xbox Series title natively on Windows from files the user supplies. **This repository and its releases contain no game files, code or assets.** You need your own copy of the game. LXlarp++ is not affiliated with or endorsed by the game's developer or publisher.

## Status

| Release | What it is | Needs |
|---|---|---|
| [0.4.1](https://github.com/leixner/LXlarp/releases/tag/lxlarp-0.4.1) (pre-release) | Standalone Windows x64 NVIDIA build with Wave 5–6 texture streaming & CPU optimizations, guarded 2800 MiB/16 MiB streaming pool, and Wave 10 async `Present` & `ValueWait` submission | Your own game files. Optional Agility and DLSS via `configure.cmd` |
| [0.4.0](https://github.com/leixner/LXlarp/releases/tag/lxlarp-0.4.0) (pre-release) | Standalone Windows x64 NVIDIA build with Neo Test 9 integration, lockless command-list recording, parallel texture mirroring, full `larp_gpu` LTCG/AVX2, and native mimalloc | Your own game files. Optional Agility and DLSS via `configure.cmd` |
| [0.3.0 Beta 1](https://github.com/leixner/LXlarp/releases/tag/lxlarp-0.3.0) | Standalone Windows x64 NVIDIA build with asynchronous graphics submission and faster texture and buffer handling | Your own game files. Optional Agility and DLSS via `configure.cmd` |
| [0.2.0](https://github.com/leixner/LXlarp/releases/tag/lxlarp-0.2.0) (pre-release) | Standalone package for Windows x64 with an NVIDIA GPU: its own launcher, renderer, shaders and runtime libraries | Your game files. Optionally, Direct3D Agility and DLSS (downloaded by `configure.cmd`) |
| [0.1.0](https://github.com/leixner/LXlarp/releases/tag/lxlarp-0.1.0) (pre-release) | `larp.exe` overlay for an existing LarpCity Neo install | A clean [Neo Test 8 FULL](https://github.com/larpcity/larpcity-neo/releases/tag/neo-t8) Windows NVIDIA runtime |

All builds are **experimental**. Back up your saves before trying a new version, and keep each version in its own folder. AMD GPUs and Linux are not packaged; the AMD build can be built from source (see [Building](#building)).

## Getting started (0.4.1)

1. Download the `lxlarp-<version>-windows-nvidia.zip` of a release from [Releases](https://github.com/leixner/LXlarp/releases), and check it against the `.sha256` file beside it.
2. Extract the whole ZIP into a new, writable folder (not inside an older LarpCity or LXlarp++ install).
3. Optional but recommended: run `configure.cmd` and answer `Y` to download Microsoft Direct3D Agility and NVIDIA DLSS directly from their vendors. Every file is checked against the SHA-256 in `runtime.json`; no administrator rights are needed. Without Agility, Windows' own Direct3D 12 is used and some features may be unavailable.
4. Open `LXlarp\LXlarp.exe`, choose **Game folder** (the folder with `game_scarlett_master.exe`), then **Play**. The first start builds the shader cache and takes longer.

After choosing the game folder you can also start with `series-x.cmd` or `series-s.cmd`. The package's `README.txt` covers the details, and [design/RELEASE.md](design/RELEASE.md) lists every bundled and downloaded component with its source.

The launcher follows the Windows display language for Simplified Chinese and uses English otherwise. To override it, start `LXlarp.exe` with `--launcher-language zh-CN`, `--launcher-language en` or `--launcher-language auto`. This controls only the launcher window. The runtime still uses its own language settings, and release notes and diagnostic output stay in their original language.

Everything LXlarp++ writes stays in its own folder: `game-dir.txt`, `options.ini`, `data` (saves), `cache` and `logs`.

## How LXlarp++ differs from LarpCity Neo

LXlarp++ starts from LarpCity Neo Test 6 (`neo-t6`, commit `40744ef`) with its full history. Each later Neo snapshot (Test 7, Test 8 and Test 9 so far) is merged in from upstream. On top of that it carries community pull requests, each reviewed and built by CI before it is merged. LarpCity Neo publishes snapshots but has not merged a community pull request; this fork exists to do that in the open. See [CONTRIBUTING.md](CONTRIBUTING.md).

| | LXlarp++ | LarpCity Neo |
|---|---|---|
| Releases | Standalone packages since `lxlarp-0.2.0` | Test snapshots (`neo-t<N>`) |
| Community pull requests | Reviewed and merged here | Not merged |
| GPUs packaged | Windows NVIDIA | Windows NVIDIA and AMD |
| Launcher | `LXlarp\LXlarp.exe` | `LarpNeo\LarpNeo.exe` |
| Window title | `LXlarp++ · v0.4.1` | starts with `LarpCity Neo` |
| Build name in `play.log` and `--version` | `lxlarp-<version> (<commit>)` | `neo-t<N> (<commit>)` |
| Renderer in the package | the C++ renderer, no Rust linked | per build; Rust on AMD |
| Opus audio | native libopus in every build | Rust `opus-pure` in the Rust-linked build |
| Runtime languages | 11 bundled catalogues (`--lang`, `LARP_LANGUAGE`, or the system's), English fallback | English |
| Launcher languages | English and Simplified Chinese | English |
| Tool commands | `census`, `lib-exports`, `shader-info` and `translate` in C++ | not ported to C++ yet |

The program always calls itself `LXlarp++` (window title, `--version`, the first lines of `play.log`, the launcher), so a log shows which one ran.

## What's in the tree

LarpCity is a Rust program; Neo, and so LXlarp++, is its rewrite in C++23. Parts move from Rust to C++ one at a time, and the standalone packages use the C++ runtime.

| Part | Language | Where |
|---|---|---|
| Command line, configuration, log, languages | C++ | `apps/larp`, `src/core` |
| Launcher | C++ | `apps/launcher` |
| Loader: the title's image, imports, relocations, hooks, crash handler | C++ | `src/loader`, `src/pe` |
| The console's system services: kernel, files, memory, input, audio, storage, saves, networking stubs | C++ | `src/hle` |
| File formats: textures, audio (including Opus through libopus), compressed data | C++ | `src/formats` |
| The hooks into the title and its per-build tables | C++ | `apps/larp`, `src/game` |
| GPU, shader translation and caches | C++ by default on NVIDIA; Rust on AMD | `src/gpu`, `src/shader`, `src/pipeline`, or the Rust bridge |

The Rust code is the regular LarpCity's source at commit [`06c7b857`](https://github.com/larpcity/larp/commit/06c7b8573e2062678a3f8ee3e463ee9abffc2d48) (`v1.2.6-rc.2`), the submodule `third_party/larp`. The Rust-linked build compiles it through the bridge crate `ffi/larp-gpu-ffi`. The standalone package uses it only to build the replacement shaders. [design/HYBRID.md](design/HYBRID.md) describes the build configurations and the bridge.

## Building

Requirements: Windows 10/11 x64; Visual Studio 2022 Build Tools (MSVC 14.44 or newer, C++23) with a Windows 10/11 SDK; CMake 3.28+; Ninja; Git; [rustup](https://rustup.rs) with toolchain `1.98.1`. Packaging also needs PowerShell 7 and the SDK's DXC.

### The standalone package

From a clean checkout (see [design/RELEASE.md](design/RELEASE.md) for the release checklist):

```powershell
git submodule update --init third_party/larp
rustup toolchain install 1.98.1-x86_64-pc-windows-msvc --profile minimal
.github/ci/build-and-test.ps1 -Bin "$PWD\build\standalone" -Configuration RelWithDebInfo -ForkRelease
tools/package-standalone.ps1 -Bin "$PWD\build\standalone" -Output "$PWD\build\dist" -Cache "$PWD\build\downloads"
tools/test-standalone.ps1 -Zip (Get-Item build/dist/*.zip).FullName
```

`-ForkRelease` configures with `-DLXLARP_RELEASE=ON`, which names the build from [VERSION](VERSION).

### Development builds

```bat
git clone --recurse-submodules https://github.com/leixner/LXlarp
cd LXlarp

rem From a "x64 Native Tools Command Prompt for VS 2022":
cmake --preset msvc-release

rem Once, online: the Rust crates the bridge needs. The build itself runs cargo with --offline.
cargo +1.98.1 fetch --manifest-path ..\larpcity-neo-build\ffi-manifest-rel\Cargo.toml

cmake --build --preset msvc-release
ctest --test-dir ..\larpcity-neo-build\msvc-release --output-on-failure
```

- The build tree is `..\larpcity-neo-build\<preset>`, beside the checkout (`CMakePresets.json`). Paths with spaces work.
- `-DLARP_RUST_GPU=OFF` builds a pure C++ `larp.exe` with no Rust at all, as the package does (keep `LARP_CPP_GPU=ON`). With `LARP_CPP_GPU=ON` the C++ renderer is used even when Rust is linked.
- `third_party/larp` must be the submodule's checkout (`git submodule update --init` if you cloned without `--recurse-submodules`). Another checkout of larp at `06c7b857` can be named with `-DLARP_RUST_RELEASE_DIR=<path>`.
- `patches/rust` holds changes to the Rust source as a patch series, applied to a copy in the build folder (`ffi-src-release`), never to `third_party/larp`; it needs `git` on the PATH. `-DLARP_RUST_PATCHES=OFF` builds the source as released. Patches marked `Cache: FULL` change the shader cache key. See `patches/rust/README.md`.
- Visual Studio 18 (MSVC 19.50 and newer) miscompiles `src/formats/deflate.cpp` at `/O2` (issue #28): that one file is built without the SSA optimizer, and `larp run` checks the decoder at its start.
- `build.ps1` configures, builds and runs the unit tests on a machine whose `vcvars64.bat` does not find the Windows SDK.
- Build names: `-DLXLARP_RELEASE=ON` for a fork release; `-DNEO_RELEASE=ON` (with `-DNEO_TEST=<N>`) for Neo's `neo-t<N>` naming; `-DLARP_BUILD=<name>` and `"-DLARP_BUILD_TITLE=<text>"` by hand. Otherwise a build calls itself `cpp-<commit>`.
- The AMD build: `-DLARP_RUST_SRC=amd` with a checkout of larp at `v1.2.4-amd` (15c6efcd), at `..\larpcity-neo-build\amd-src` or named with `-DLARP_RUST_AMD_DIR=<path>`:

  ```bat
  git clone --depth 1 --branch v1.2.4-amd https://github.com/larpcity/larp ..\larpcity-neo-build\amd-src
  cmake --preset msvc-release -B ..\larpcity-neo-build\msvc-release-amd -DLARP_RUST_SRC=amd
  cargo +1.98.1 fetch --manifest-path ..\larpcity-neo-build\ffi-manifest-amd\Cargo.toml
  cmake --build ..\larpcity-neo-build\msvc-release-amd
  ctest --test-dir ..\larpcity-neo-build\msvc-release-amd --output-on-failure
  ```

- `-DLARP_RUST_SRC=pinned` is for the development tree only: it needs the reference snapshot `ref/src`, which is not in this repository.

`larp_unit` (the unit tests) and the `refdiff_*` tests compare the C++ ports with outputs recorded from the Rust code. They need no game files and no GPU, except the few that create a D3D12 device.

## Reporting a problem

Open an issue in this repository: [leixner/LXlarp/issues](https://github.com/leixner/LXlarp/issues). Please don't report LXlarp++ problems to LarpCity Neo or larp; their maintainers can't tell what this fork changed.

Name the version (the first line of `LXlarp\logs\play.log`), your graphics card, driver and CPU, and attach `play.log` zipped. Never post or run download links or commands from strangers in issues. Such comments are removed automatically.

## Licence and credits

LXlarp++ is licensed under **GPL-3.0-or-later** ([LICENSE](LICENSE)), as LarpCity and LarpCity Neo are. Notices for the third-party code in this tree and in the package are in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

LXlarp++ is LarpCity Neo's code plus community changes, and owes everything to the LarpCity Neo and LarpCity authors. LarpCity Neo is a port of LarpCity, which owes everything to its own foundations: CNF's original `larp`, [VIctory](https://github.com/Marvisak/VIctory) by Marvisak and contributors, [Darner](https://github.com/tyr0nsur/Darner) and contributors, and every contributor listed in the [LarpCity credits](https://github.com/larpcity/larp#credits-contributors--license). The git history keeps every author's commits.
