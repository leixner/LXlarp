// Export and import of the F10 menu's settings, to share them as one `.ini` (port of larp-hle settings/share.rs at
// 06c7b857): the file's format, read and checked. The menu's side (what is exported, the import applied, the
// Windows file dialog) is in settings_menu.inc.
//
// The file names every setting the menu has by its stable key, in three sections: [settings] (the options of
// settings.ini), [menu] (the menu's own file and the start options) and [controls] (the Controls tab:
// controls.ini). It is self-describing: [larp-settings] has a `format` and a `version`.
//
// Nothing machine-specific goes in: no folder (the pipeline cache), no path, no DLL, nothing that names a device,
// and no memory budget. On import an unknown key is ignored, a value the option does not take is skipped, and so is
// an excluded key or a value that is a path, even if a hand-made file has them.
//
// LXlarp++'s menu has the classic panel only and does not write controls.ini nor the menu's own file
// (settings_menu.inc): of [menu] it takes `style = classic`, and every other value of [menu] and [controls] it
// checks as the Rust does and then skips, saying so; its export has [settings], the menu's style and the Controls
// tab's values it can read.
#pragma once

#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/game/settings.h"

namespace larp::hle::settings::share {

/// The file the export writes, beside settings.ini.
inline constexpr std::string_view kFileName = "larp-settings-export.ini";
inline constexpr std::string_view kFormat = "larp-settings";
inline constexpr u32 kVersion = 1;
/// A file larger than this is not a settings file.
inline constexpr u64 kMaxBytes = u64{1} << 20;
/// The columns a note has in the classic panel's one line.
inline constexpr usize kNoteColumns = 74;

inline constexpr std::string_view kHeader = "larp-settings";
inline constexpr std::string_view kSettingsSection = "settings";
inline constexpr std::string_view kMenuSection = "menu";
inline constexpr std::string_view kControlsSection = "controls";

/// Whether `key` is machine-specific: by name (the layer's folders, the memory budgets), or by looking like a
/// folder, a path, a library or a device.
[[nodiscard]] bool excluded(std::string_view key);
/// Whether `value` is a path (a drive, a UNC path or a slash).
[[nodiscard]] bool looks_like_path(std::string_view value) noexcept;

/// One `key = value` of the export.
struct Entry {
  std::string_view section;
  std::string key;
  std::string value;
  friend bool operator==(const Entry&, const Entry&) = default;
};
/// The export's text.
[[nodiscard]] std::string render(std::span<const Entry> entries);

/// A line of an import file: its number, section, key and value (section and key in lower case).
struct Line {
  usize number = 0;
  std::string section;
  std::string key;
  std::string value;
  friend bool operator==(const Line&, const Line&) = default;
};
/// The lines of an import file, or why it is not a settings file.
[[nodiscard]] std::expected<std::vector<Line>, std::string> parse(std::string_view text);

/// `1`, `on`, `true`, `yes` and their opposites, any case.
[[nodiscard]] std::optional<bool> flag(std::string_view value) noexcept;
/// The lines with a key that comes again later left out: of a key written twice the last line counts.
[[nodiscard]] std::vector<const Line*> last_line_wins(std::span<const Line> lines);

using Pick = std::optional<usize>;
/// An option's choice for a value: none if the option does not take it (settings_win.cpp's `parse`).
using ChoiceOf = std::optional<Pick> (*)(const game::settings::Setting& def, std::string_view value);

/// What an import will do, checked: nothing here is applied yet.
struct Plan {
  /// An option of SETTINGS (its index) and the pick.
  std::vector<std::pair<usize, Pick>> settings;
  /// `style = classic` asked (the one value of [menu] this build takes; nothing to change).
  usize classic_style = 0;
  /// Keys skipped and why ("section.key", why).
  std::vector<std::pair<std::string, std::string>> skipped;
  /// Keys the layer does not know (not a failure: a newer file's, say).
  std::vector<std::string> ignored;
};
/// Checks every line of an import file against what the menu has.
[[nodiscard]] Plan plan(std::span<const Line> lines, ChoiceOf choice_of);

/// `text` without a verbatim prefix: `\\?\C:\x` is `C:\x`, `\\?\UNC\h\s` is `\\h\s`.
[[nodiscard]] std::wstring strip_verbatim(std::wstring_view text);
/// `text` (UTF-8) in at most `width` characters, its end kept (`...` before it).
[[nodiscard]] std::string shorten_tail(std::string_view text, usize width);

}  // namespace larp::hle::settings::share
