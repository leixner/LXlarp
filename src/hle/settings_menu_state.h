// The settings menu's state, a member of the settings' state
// (settings_win.cpp): larp-hle settings/menu.rs `Menu` at 06c7b857, without
// what this build's menu does not have (the key rebinding of its Controls
// tab, the menu's own file and the new look's place).
#pragma once

#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "larp/hle/settings_menu.h"

namespace larp::hle::settings::menu {

inline constexpr usize PAGE_COUNT = 3;
inline constexpr usize TAB_PICTURE = 0;
inline constexpr usize TAB_CONTROLS = 1;
inline constexpr usize TAB_UNTESTED = 2;

struct Menu {
  bool open = false;
  usize page = 0;
  // Per page: the option the cursor is on and the first one shown.
  std::array<usize, PAGE_COUNT> cursor{};
  std::array<usize, PAGE_COUNT> top{};
  // While a value is being chosen: its index in the option's picks (0 the
  // default).
  std::optional<usize> edit;
  // What was held at the last poll.
  u32 held = 0;
  // The pads' digital buttons and the keyboard's keys of the last poll (for
  // the swallow at the close).
  u32 last_pad_buttons = 0;
  std::vector<u8> last_vks;
  // The direction repeating and when it repeats next.
  std::optional<std::pair<u32, detail::Instant>> repeat;
  // Closed, and the title gets nothing of what was held at the close until
  // it is let go (at most SWALLOW_MAX).
  std::optional<detail::Swallow> swallow;
  // A line for the next panel (a confirmation or a refused change).
  std::optional<std::string> note;
  // Whether the last press came from a pad.
  bool pad = false;
  // After the import's file dialog: when the wait for the keys to come up started, and until when it waits.
  std::optional<std::pair<detail::Instant, detail::Instant>> dialog_release;
};

}  // namespace larp::hle::settings::menu
