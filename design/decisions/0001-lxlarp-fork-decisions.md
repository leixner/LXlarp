# ADR 0001: LXlarp++ fork baseline, branding, and merge policy

Date: 2026-12-11
Status: Accepted

## Context

LXlarp++ (`leixner/LXlarp`) is an unofficial community fork of LarpCity Neo (`larpcity/larpcity-neo`) started from Test 6 (`neo-t6`, `40744ef`). The fork exists to review, test, and merge community pull requests while continuing to follow upstream LarpCity Neo snapshots.

## Decisions

1. **Hybrid architecture is the active baseline.**
   `design/ARCHITECTURE.md` remains the long-term target architecture for the pure C++ rewrite, while `design/HYBRID.md` is the authoritative description of the current codebase (C++ `larp.exe` hosting the Rust GPU/shader static library via `ffi/larp-gpu-ffi`, built with MSVC + Ninja and vendored `third_party/`).

2. **Distinct user-facing identity.**
   All user-visible branding (window title, `--version`, `play.log` header, launcher UI/manifest/user agent, settings menu notes, issue and release URLs) identifies the build as `LXlarp++` so logs and bug reports are never confused with official LarpCity or LarpCity Neo builds.

3. **Release tag naming (before first fork release).**
   Upstream uses `neo-t<N>` tags and `CMakeLists.txt` currently defaults `NEO_TEST` to `"2"` with `apps/launcher/release.cpp` (`test_number_of`) parsing only `neo-t<N>`. Before cutting the first LXlarp++ release, the fork should define a non-colliding tag scheme (e.g. `lxlarp-<N>` or `neo-t<N>-lx<M>`) and update `CMakeLists.txt` and `apps/launcher/release.cpp` together so launcher update checks work without colliding with upstream `neo-t<N>` tags.

4. **CI gates and known failures.**
   Every PR must pass `.github/workflows/ci.yml` (`-DLARP_RUST_GPU=OFF`, Debug, `larp_unit` + `refdiff`). Pre-existing upstream failures are tracked in `.github/ci/known-failures.txt` and must be fixed rather than expanded. Compiler caching (`sccache` with MSVC `/Z7`) is preferred in CI to keep PR turnaround fast across large PR waves.

5. **Review and upstream port policy.**
   All PRs follow `CONTRIBUTING.md`: green CI, another maintainer's or outside review (for ported upstream PRs, an existing upstream review with nits addressed and linked in the PR description satisfies this while there is a single maintainer), and upstream snapshot merges come in as dedicated PRs.
