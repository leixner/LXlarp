// The settings menu over the game (port of larp-hle settings/menu.rs at
// 06c7b857): toggled with F10 (View + Menu on a pad), driven by a pad's
// d-pad or left stick, A and B and the shoulders, or by the keyboard's
// arrows, Enter, Escape, Tab and the page keys (hle/modules/gameinput gives
// the actions held at each of its polls). While it is open, and until
// everything held at its close is let go, the title is given no pad or
// keyboard input. A change is written to the settings file at once and
// given to the title at once or at the next start, as the option says.
//
// The panel is the classic text panel, drawn by the GPU layer's overlay
// (`Host::show`, `Host::hide`; the hybrid passes the Rust layer's
// `overlay::show` and `overlay::hide`). Its texts are the released build's
// English ones (locales/en.json, src/hle/settings_texts.inc).
//
// Not ported, and said in the panel where a row asks for it: the new look
// (settings/look.rs, painted by the layer), the settings export and import
// (settings/share.rs), and the other languages (the `language` option is
// kept and has no effect).
#pragma once

#include <chrono>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "larp/core/base.h"
#include "larp/game/settings.h"

namespace larp::hle::settings::menu {

/// The menu's actions, bits of what is held (menu.rs).
inline constexpr u32 UP = 1;
inline constexpr u32 DOWN = 2;
inline constexpr u32 LEFT = 4;
inline constexpr u32 RIGHT = 8;
inline constexpr u32 CONFIRM = 0x10;
inline constexpr u32 BACK = 0x20;
inline constexpr u32 PREV_PAGE = 0x40;
inline constexpr u32 NEXT_PAGE = 0x80;
inline constexpr u32 TOGGLE = 0x100;
/// Not the menu's: F7 switches the `first_person` option, menu open or not.
inline constexpr u32 FIRST_PERSON = 0x200;
/// The row picked back to its default (X on a pad, Space): the new look's.
inline constexpr u32 RESET = 0x400;
/// Every option of the tab back to its default (Y on a pad, F): the new look's.
inline constexpr u32 RESET_ALL = 0x800;

/// The colour of a span of text (larp-gpu overlay.rs `Tone`, without `Rgb`).
enum class Tone : u8 { Heading, Text, Dim, Value, Fixed, Now, Later };
/// What a row is (overlay.rs `Band`, the four the menu uses).
enum class Band : u8 { Plain, Title, Selected, Rule };

/// Text at a column of the panel's grid.
struct Span {
  u16 column = 0;
  std::string text;
  Tone tone = Tone::Text;
  friend bool operator==(const Span&, const Span&) = default;
};
struct Row {
  Band band = Band::Plain;
  std::vector<Span> spans;
  friend bool operator==(const Row&, const Row&) = default;
};
/// A panel: rows of spans on a grid `columns` characters wide.
struct Panel {
  u16 columns = 0;
  std::vector<Row> rows;
  friend bool operator==(const Panel&, const Panel&) = default;
};

/// What the menu takes from the rest of the program. An empty slot is
/// skipped: a build without that part.
struct Host {
  /// overlay::show: the panel in the middle of the output from the next
  /// present on, in place of the one shown there.
  void (*show)(const Panel& panel) = nullptr;
  /// overlay::hide.
  void (*hide)() = nullptr;
  /// How one of the layer's own options stands, a line for the menu (empty:
  /// nothing to say): reflex::status, dlss::status, dlssfg::status,
  /// sharpen::status, cardmem::texture_drop_status by the option's target.
  std::string (*status)(game::settings::Target::Tag target) = nullptr;
  /// dlss::live: an upscaler of the layer answers the title's and its frame
  /// reset is hooked, so the upscaler and its mode change while it runs.
  bool (*upscaler_live)() = nullptr;
  /// The title's first-person view (apps/larp hooks): set, and whether on.
  void (*first_person_set)(bool on) = nullptr;
  bool (*first_person_on)() = nullptr;
};
/// Before the title runs.
void set_host(const Host& host) noexcept;
[[nodiscard]] const Host& host() noexcept;

/// Whether the last press came from a pad.
void from_pad(bool pad) noexcept;

/// The menu's share of a poll of the input: `held` menu actions,
/// `pad_buttons` (the pads' digital buttons) and `raw_vks` (the keyboard's
/// virtual keys held). Returns whether the title is to get no input from
/// this poll.
[[nodiscard]] bool input_with_state(u32 held, u32 pad_buttons, std::span<const u8> raw_vks);

/// Whether the menu is shown.
[[nodiscard]] bool is_open() noexcept;

/// The layer's texts (larp-core i18n.rs, English only).
namespace texts {
/// The text of `key`; none for a key the catalogue does not have.
[[nodiscard]] std::optional<std::string_view> lookup(std::string_view key) noexcept;
/// The text of `key`, or the key itself.
[[nodiscard]] std::string_view text(std::string_view key) noexcept;
/// `message` with every `{n}` replaced by `args[n]`; a brace that is no
/// such place stays.
[[nodiscard]] std::string format_template(std::string_view message, std::span<const std::string_view> args);
/// The text of `key` with its places filled.
[[nodiscard]] std::string format(std::string_view key, std::span<const std::string_view> args);
/// Columns a character takes on the panel's grid: 2 for CJK and full-width
/// characters, else 1.
[[nodiscard]] usize char_width(char32_t c) noexcept;
/// Columns `text` (UTF-8) takes.
[[nodiscard]] usize display_width(std::string_view text) noexcept;
}  // namespace texts

namespace detail {

/// Tests: the import's file dialog and Explorer's window. `pick` is given the folder to start in and returns the
/// file chosen, none if cancelled, or why not (called on the menu's thread, at once); `show` is given the file
/// written. menu::detail::reset_for_test puts in a dialog that is cancelled and an Explorer that does nothing.
struct ShareHooks {
  std::expected<std::optional<std::filesystem::path>, std::string> (*pick)(const std::filesystem::path& start) =
      nullptr;
  void (*show)(const std::filesystem::path& file) = nullptr;
};
void set_share_hooks_for_test(ShareHooks hooks);

using Clock = std::chrono::steady_clock;
using Instant = Clock::time_point;

/// A direction held repeats after this, then this often.
inline constexpr std::chrono::milliseconds REPEAT_AFTER{350};
inline constexpr std::chrono::milliseconds REPEAT_EVERY{90};
/// The longest the input held at the menu's close (or at the end of a
/// rebind) is kept from the title.
inline constexpr std::chrono::milliseconds SWALLOW_MAX{2000};
/// How long every key must be up after the import's file dialog closed.
inline constexpr std::chrono::milliseconds DIALOG_RELEASE{300};

/// Every digital input held when the menu closed: kept from the title until
/// let go, or until SWALLOW_MAX has passed.
class Swallow {
 public:
  [[nodiscard]] static Swallow start(u32 actions, u32 pad_buttons, std::span<const u8> raw_vks, Instant now);
  [[nodiscard]] bool any_held(u32 held, u32 pad_buttons, std::span<const u8> raw_vks) const noexcept;
  [[nodiscard]] bool active(u32 held, u32 pad_buttons, std::span<const u8> raw_vks, Instant now) const noexcept;
  [[nodiscard]] u32 actions() const noexcept { return actions_; }
  [[nodiscard]] u32 pad_buttons() const noexcept { return pad_buttons_; }

 private:
  u32 actions_ = 0;
  u32 pad_buttons_ = 0;
  std::vector<u8> vks_;
  Instant deadline_{};
};

/// One poll while the menu waits for the keys to come up after the file
/// dialog: the deadline to keep waiting for, or none when it is over.
[[nodiscard]] std::optional<Instant> release_step(Instant until, Instant now, bool anything) noexcept;
/// The same, never past `started + SWALLOW_MAX`.
[[nodiscard]] std::optional<Instant> release_step_bounded(Instant started, Instant until, Instant now,
                                                          bool anything) noexcept;
/// The swallow after the close, one poll on: whether the title is kept from
/// the input, and whether the swallow ran out with its input still held.
struct PostClose {
  bool block = false;
  bool expired_while_held = false;
  friend bool operator==(const PostClose&, const PostClose&) = default;
};
[[nodiscard]] PostClose post_close_step(std::optional<Swallow>& swallow, u32 held, u32 pad_buttons,
                                        std::span<const u8> raw_vks, Instant now);

/// Words of `text` in lines of at most `width` columns; a word longer than
/// a line is broken by characters.
[[nodiscard]] std::vector<std::string> wrap(std::string_view text, usize width);

/// The mouse sensitivities the Controls tab offers, and the one nearest.
inline constexpr float SENS_STEPS[] = {0.20f, 0.35f, 0.50f, 0.75f, 1.00f, 1.25f,
                                       1.50f, 2.00f, 2.50f, 3.00f, 4.00f, 5.00f};
[[nodiscard]] usize nearest_sens_idx(float sens) noexcept;

/// `input_with_state` at a time of the caller's.
[[nodiscard]] bool input_at(u32 held, u32 pad_buttons, std::span<const u8> raw_vks, Instant now);

/// For the unit tests: the panel last shown (none: hidden, or never shown).
[[nodiscard]] std::optional<Panel> shown_for_test();
/// For the unit tests: the menu closed and forgotten, no note, the first
/// page; and the menu's own file's values forgotten.
void reset_for_test();

}  // namespace detail

}  // namespace larp::hle::settings::menu
