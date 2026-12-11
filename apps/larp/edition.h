// What this edition calls itself wherever a user looks: the first lines of
// the log, `--version`, `config` and the window's title. It is LXlarp++, an
// unofficial community fork of LarpCity Neo (github.com/larpcity/larpcity-neo),
// the C++ edition of LarpCity. Neither LarpCity Neo nor the regular LarpCity
// builds (github.com/larpcity/larp) are made by this fork, and nobody should
// take one for the other.
#pragma once

#include <format>
#include <string>
#include <string_view>

#include "larp_build_name.h"  // generated: LARP_BUILD_NAME, LARP_BUILD_COMMIT, LARP_BUILD_TITLE (CMakeLists.txt)

namespace larp::app::edition {

inline constexpr std::string_view kName = "LXlarp++";
inline constexpr std::string_view kWhat = "LXlarp++ (an unofficial fork of LarpCity Neo, not a LarpCity build)";
inline constexpr std::string_view kNote =
    "LXlarp++ is an unofficial community fork of LarpCity Neo, not made or supported by LarpCity";

// `neo-t2 (61a7212)`: the build's name and the commit it was configured at.
inline std::string build() { return std::format("{} ({})", LARP_BUILD_NAME, LARP_BUILD_COMMIT); }

// `LXlarp++`, and for a named release `LXlarp++ · Test 2` (CMakeLists.txt: NEO_TEST, NEO_RELEASE).
inline std::wstring window_title() {
  std::wstring title(kName.begin(), kName.end());
  const std::string_view release = LARP_BUILD_TITLE;
  if (!release.empty()) {
    title += L" · ";
    title.append(release.begin(), release.end());
  }
  return title;
}

}  // namespace larp::app::edition
