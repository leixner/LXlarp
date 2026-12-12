// LarpCity Neo's performance switches (design/PERF-ROADMAP.md, design/HYBRID.md "Neo's changes on top of
// the released Rust"), the part of them the C++ start owns:
//
// 1. `neo-switches.txt` beside larp.exe: `NAME=value` lines, `#` starts a comment. Each LARP_ variable the
//    environment does not set is set from it, first thing in `main`, before the log's level is read. The
//    package's launcher and the bench scripts start the program with only their own LARP_ variables, so
//    this file is how a measurement run gets a switch (LARP_CARD_TIMES=1, LARP_LOG=info,larp_gpu::host=debug,
//    LARP_NEO_PIPELINES_AHEAD=1, ...) without editing a launcher. LXlarp++ standalone packages include a performance profile here.
// 2. The table of the Neo switches, said in the log at the start with each one's value and where it came
//    from, whether the C++ start or a patch of the Rust layer (patches/rust) reads it.
// 3. The switches the start turns into the released layer's own variables, before the layer reads them:
//      LARP_NEO_KEEP_WORLD_LOAD=1   sets LARP_KEEP_WORLD_LOAD=1 (the layer keeps up to 256 graphics
//                                   pipelines the title creates while its world loads; its own commit
//                                   guard holds). Off by default until the in-game gate has measured it.
//      LARP_NEO_KEEP_ALL_RAM_GB=N   on a PC with N GB of memory or more (64 for `1`) and 64 GiB of Windows
//                                   commit headroom, sets LARP_KEEP_GRAPHICS_PIPELINES=1: every graphics
//                                   pipeline stays resident, no first-use creation at all. Off by default.
//    A variable the environment (or the file) already sets is left as it is, as with every option.
// 4. LARP_NEO_CARD_BUDGET_MB=N: the budget of `--card-budget`, when neither the command line nor the
//    settings name one (`card_budget_switch`). For the measurement of the memory hypothesis (a leg run
//    500 MB under the system's figure): the layer keeps less on the card, so it is a test, not a default.
//
// The reading and the decisions are plain functions over texts and numbers; the unit tests link them.
#pragma once

#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"

namespace larp::app::neo {

// One Neo switch: its variable, its value when unset, who reads it and what it does.
struct Switch {
  std::string_view var;
  std::string_view unset;
  std::string_view reader;  // "start" (this file) or the patch of patches/rust
  std::string_view what;
};
[[nodiscard]] std::span<const Switch> switches() noexcept;

// The file's name, beside larp.exe.
inline constexpr std::wstring_view kSwitchFile = L"neo-switches.txt";

// The (name, value) pairs a switch file's text holds, in its order: `NAME=value`, both trimmed, `#` starts
// a comment, a UTF-8 mark at the start is passed over. Only names that begin with LARP_ and are letters,
// digits and underscores are taken; every other line with text goes to `bad`.
[[nodiscard]] std::vector<std::pair<std::string, std::string>> switch_lines(std::string_view text,
                                                                            std::vector<std::string>* bad = nullptr);

// Reads the switch file beside the program and sets each variable the environment does not set. Call
// first in `main`. What it did is said by `start_switches`, once the log is set up.
void read_switch_file();

// What the start knows of the PC: installed memory and the Windows commit headroom, both in GiB (rounded
// down; a PC sold with 64 reports 63).
struct Machine {
  u64 ram_gib = 0;
  u64 commit_headroom_gib = 0;
};

// The released layer's variables the Neo switches set, as (variable, value), and a note for each decision
// (also for one not taken). `env` gives a variable's value, none if unset.
using Env = std::function<std::optional<std::string>(std::string_view)>;
[[nodiscard]] std::vector<std::pair<std::string_view, std::string_view>> derived(const Env& env, const Machine& pc,
                                                                                 std::vector<std::string>* notes = nullptr);

// LARP_NEO_CARD_BUDGET_MB's value in MB: a number from 1 to `most`; none when unset or anything else.
[[nodiscard]] std::optional<u64> card_budget_of(std::optional<std::string_view> value, u64 most) noexcept;
// The same of this process's environment.
[[nodiscard]] std::optional<u64> card_budget_switch(u64 most);

// Says the switch file's lines and every Neo switch in the log, and sets the derived variables. Call
// before the GPU layer is installed (it reads its variables at first use).
void start_switches();

}  // namespace larp::app::neo
