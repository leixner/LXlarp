# Contributing to LXlarp++

LXlarp++ exists to review and merge community work. If you have a pull request open at LarpCity Neo, you're welcome to open it here too, as is or rebased onto this `main`. Say in the description where it came from.

## What we merge

- **Ports of LarpCity (Rust) changes to C++.** Name the upstream larp PR or commit, and port its tests along with the code.
- **Fixes and tests** for the C++ tree.
- **Changes to LarpCity Neo's own behaviour** are welcome, but describe what changes for a player and how you checked it.

We don't merge:

- anything that contains or links to game files, keys or other copyrighted material
- code you can't license under GPL-3.0-or-later
- changes that make LXlarp++ present itself as LarpCity or LarpCity Neo

## How a pull request gets in

1. **CI must be green.** It builds the C++ tree on Windows (MSVC, Debug, without the Rust GPU layer) and runs `larp_unit` and the `refdiff` tests. `.github/ci/known-failures.txt` lists the tests that already fail on `main`. Any other failure blocks the merge.
2. **Review by a maintainer other than the author.** A maintainer's own PR also needs another maintainer's approval. While there is only one maintainer, outside reviews count (including an existing review on the upstream LarpCity Neo PR when porting it here, provided review comments are addressed and the upstream PR is linked). Review comments are answered with a fix (a new commit, not a force-push, so the review is easy to follow) or a reason.
3. **Merge.** Squash or merge commit, the reviewer's choice. The author keeps authorship either way.

Nits don't block a merge if the reviewer marks them as nits. They can go in a follow-up.

## Writing the change

- Follow the code around you: C++23, `.clang-format`, comments that say why.
- Tests go in `tests/unit/...`, registered in `CMakeLists.txt`. A port brings the upstream test cases with it. Golden files (`tests/unit/*_golden.txt`) are recorded from the Rust harness. If you regenerate one from the C++ side, say so in the PR.
- Build and test locally the way CI does:

  ```powershell
  .github/ci/build-and-test.ps1 -Bin ..\lxlarp-build\ci
  ```

- One topic per pull request. Stacked PRs are fine: say which one goes first.

## Following LarpCity Neo

`main` follows LarpCity Neo's snapshots. A maintainer merges each new upstream snapshot (the `upstream` remote, `https://github.com/larpcity/larpcity-neo`) into `main` in its own PR, so CI checks it like any other change. When a snapshot already contains the same fix as an open PR here, that PR is closed with a note pointing to the snapshot.

## Conduct and safety

Be kind and specific in reviews. Never post download links to builds or commands for others to run in issues or comments. The moderation workflow removes them (`.github/moderation/scan.py`). Attach logs through GitHub's own upload.

## Licence

By contributing you agree that your contribution is licensed under GPL-3.0-or-later, the licence of this repository.
