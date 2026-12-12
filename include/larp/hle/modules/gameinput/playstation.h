// PlayStation pads read straight from HID (port of the pure part of larp-hle
// modules/gameinput/playstation.rs): the PS4's DualShock 4 (both revisions
// and Sony's wireless adapter) and the PS5's DualSense and DualSense Edge,
// over USB or Bluetooth. Here: which pads are Sony's, their input reports
// read as console pads, the output reports that set the motors, the
// DualSense's adaptive triggers and the light bar (with the CRC Bluetooth
// output reports carry), the settings' parsers, and how HID pads take the
// host's slots beside XInput's.
//
// Not here yet: the scan and reader threads over Windows' HID, and the hook
// on the title's pad apply that forwards its trigger effects (the Rust's
// `mod host` and `install_hook`); gameinput.h's stand-ins answer for them.
//
// The DualShock 4 reading and the rumble reports are ported, through the
// Rust, from FrancescoGelosoEterea/VIscosity, commit d8db7a0
// (`gameinput/hid.rs`, by marquezini), GPL-3.0. Its report layouts are the
// ones Linux's `hid-playstation` and `hid-sony` drivers read and write.
#pragma once

#include <array>
#include <functional>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/hle/modules/gameinput.h"

namespace larp::hle::gameinput::playstation {

inline constexpr u16 SONY = 0x054C;
/// The DualShock 4 wireless adapter: a USB device that sends the USB reports
/// of the pad paired with it, and reports while no pad is.
inline constexpr u16 DONGLE = 0x0BA0;

/// The pads read.
enum class Sony : u8 { DualShock4, DualSense };

/// The pad with this vendor and product id, nullopt for anything else.
[[nodiscard]] std::optional<Sony> sony_of(u16 vendor, u16 product) noexcept;
/// The calibration feature report: asking for it switches a pad on Bluetooth
/// from its short reports to the full ones.
[[nodiscard]] constexpr u8 full_reports_feature(Sony pad) noexcept { return pad == Sony::DualShock4 ? 0x02 : 0x05; }
/// The feature report with the pad's Bluetooth address at 1..7: the
/// DualSense's on both transports, the DualShock 4's over USB only.
[[nodiscard]] constexpr u8 pairing_feature(Sony pad) noexcept { return pad == Sony::DualShock4 ? 0x12 : 0x09; }
[[nodiscard]] constexpr std::string_view name(Sony pad) noexcept {
  return pad == Sony::DualShock4 ? "DualShock 4" : "DualSense";
}
/// The PlayStation pad a HID device path names by its vendor and product id
/// (any case): `vid_054c&pid_0ce6` on USB, `vid&0002054c_pid&0ce6` on
/// Bluetooth.
[[nodiscard]] std::optional<Sony> in_path(std::string_view path) noexcept;

/// One DualSense adaptive-trigger effect: the eleven bytes Sony's output
/// report carries (mode, then ten parameters).
using Trigger = std::array<u8, 11>;
/// The latest effect on each trigger. Zero mode: no active effect.
struct Triggers {
  Trigger left{};
  Trigger right{};
  friend constexpr bool operator==(const Triggers&, const Triggers&) = default;
};

using Rgb = std::array<u8, 3>;

/// Cleanly disables an adaptive trigger motor (DualSense mode 0x05).
[[nodiscard]] constexpr Trigger effect_off() noexcept { return Trigger{0x05}; }
/// Encodes a 10-zone strength array (0: zone inactive, 1..=8: force) into
/// the DualSense's 11-byte multi-position payload (0x21 feedback, 0x25
/// weapon, or 0x26 vibration with `frequency_hz` at byte 9). No zone: off.
[[nodiscard]] Trigger encode_multi_position(u8 mode, const std::array<u8, 10>& strengths, u8 frequency_hz) noexcept;
/// Sony's uniform zone-bitmask form across all ten zones (`force` 0..=7).
[[nodiscard]] Trigger zone_effect(u8 mode, u8 force, u8 frequency) noexcept;

/// The adaptive-trigger and light bar presets the title's PlayStation
/// version sets (its control settings), for the 1.0.2.1 build.
namespace title_presets {
/// 10-zone strength curves (0 disabled, 1..=8 resistance).
inline constexpr std::array<u8, 10> RIFLE_SHOTGUN_SNIPER{1, 1, 1, 1, 1, 1, 1, 2, 2, 1};
inline constexpr std::array<u8, 10> VEH_BRAKE_HEAVY{0, 0, 0, 2, 3, 5, 5, 3, 2, 2};
/// Light bar colours of `<Category>lightEffects</Category>`.
inline constexpr Rgb LIGHTBAR_MAGENTA{0xF3, 0x30, 0xD9};
inline constexpr Rgb LIGHTBAR_RED{0xFF, 0x00, 0x00};
inline constexpr Rgb LIGHTBAR_AMBER{0x94, 0x4F, 0x00};
inline constexpr Rgb LIGHTBAR_WHITE{0xFF, 0xFF, 0xFF};
[[nodiscard]] inline Trigger resistance(const std::array<u8, 10>& strengths) noexcept {
  return encode_multi_position(0x21, strengths, 0);
}
}  // namespace title_presets

/// The colour the PS5 build puts back with a type 2 effect on the light bar.
inline constexpr Rgb LIGHTBAR_DEFAULT{0, 0, 0x40};

/// `LARP_DS_TRIGGERS` (white space around it ignored): unset or empty Auto;
/// 0/off/false/no Off; 1/on/true/yes ForceOn; 2 Test (a fixed effect); 3
/// Demo (the title's presets); anything else Auto.
enum class TriggerSetting : u8 { Off, Auto, ForceOn, Test, Demo };
[[nodiscard]] TriggerSetting parse_trigger_setting(std::optional<std::string_view> raw) noexcept;
/// A flag as 1, on, true or yes (white space around it ignored).
[[nodiscard]] bool parse_flag(std::optional<std::string_view> raw) noexcept;
/// `LARP_DS_LIGHTBAR`: `off`, `blue`, `red`, `amber`/`orange`,
/// `magenta`/`pink`, `white`, or `#RRGGBB`/`RRGGBB`; nullopt for anything else.
[[nodiscard]] std::optional<Rgb> parse_lightbar_color(std::string_view raw) noexcept;
/// `LARP_DS_TRIGGER_RUMBLE=wall`, as the word reader of core/switch.h reads it.
[[nodiscard]] bool parse_wall_mode(std::optional<std::string_view> raw) noexcept;

/// `LARP_DUALSENSE`, named before the DualShock 4 was read and kept for
/// both: 0/off/false/no reads no PlayStation pad, 1 reads them beside
/// XInput's pads, anything else (and unset) only while XInput lists none.
enum class Mode : u8 { Off, Auto, Both };
[[nodiscard]] Mode parse_dualsense_mode(std::optional<std::string_view> raw) noexcept;

/// Each trigger's effect: the title's own when it has one on that trigger,
/// else the level `SetRumble` carries for it (an effect on one trigger does
/// not hide the other's level).
[[nodiscard]] Triggers per_trigger(const Triggers& built, const Triggers& levels) noexcept;
/// The triggers to send after `sent`, for `wanted`: a trigger that had an
/// active effect (mode neither 0 nor 0x05) and now has none gets effect_off()
/// so the pad lets it go.
[[nodiscard]] Triggers resolve_trigger_transition(const Triggers& sent, const Triggers& wanted) noexcept;
/// A scalar trigger rumble level (0..=1) as the DualSense's vibration (0x26,
/// 28..=80 Hz), or as a rigid wall (0x21) with `wall`; nothing (all zero) for
/// a level that rounds to no force, which the pad would latch as resistance.
[[nodiscard]] Trigger vibration_for_mode(float level, bool wall) noexcept;

/// The D-pad hat (low nibble of the first button byte): 0 up, clockwise in
/// eighths, 8 and above centred.
[[nodiscard]] u32 hat(u8 value) noexcept;
/// Offsets of (sticks, triggers, buttons) inside a Sony HID input report.
struct ReportOffsets {
  usize sticks, triggers, buttons;
};
[[nodiscard]] std::optional<ReportOffsets> report_offsets(Sony pad, u8 report_id, bool bluetooth) noexcept;
/// The raw (create or share held, touchpad click held) bits of a report.
[[nodiscard]] std::pair<bool, bool> raw_clicks(Sony pad, std::span<const u8> report, bool bluetooth) noexcept;
/// A split-click right-half press: VIEW becomes MENU, VIEW kept while
/// Create/Share is held too.
void apply_split_click(PadState& state, bool create_held) noexcept;
/// The pad in one input report, nullopt for a report of another kind or too
/// short. `bluetooth`: the DualSense's full report there is 0x31 (one byte
/// further in), and 0x01 is the short report it sends before it is asked for
/// the full one; the DualShock 4's 0x01 is alike on both transports, and its
/// full Bluetooth report 0x11 is that two bytes further in.
[[nodiscard]] std::optional<PadState> parse(Sony pad, std::span<const u8> report, bool bluetooth) noexcept;

/// The Bluetooth address in a pairing feature report (at 1..7), nullopt when
/// too short or all zeros.
[[nodiscard]] std::optional<std::array<u8, 6>> mac(std::span<const u8> pairing) noexcept;
/// The Bluetooth address in the serial number Windows gives a Bluetooth HID
/// device (twelve hex digits, `:` and `-` allowed), last byte first as the
/// pairing report has it; nullopt for anything else or all zeros.
[[nodiscard]] std::optional<std::array<u8, 6>> serial_mac(std::string_view serial) noexcept;
/// The DualShock 4 adapter's 64-byte USB report while no pad is paired.
[[nodiscard]] bool dongle_empty(std::span<const u8> report) noexcept;
/// CRC-32 (IEEE) over the parts in turn, as Sony's Bluetooth output reports
/// carry it.
[[nodiscard]] u32 crc32(std::span<const std::span<const u8>> parts) noexcept;

/// The output report that sets the motors (`low` the left, heavy one; `high`
/// the right, light one), on a DualSense the adaptive-trigger effects that
/// carry a mode, and the light bar when given. Over Bluetooth the report is
/// 78 bytes ending in its CRC (seeded with 0xA2, the HID output header),
/// padded with zeros to `length` (Windows takes writes as long as the
/// device's longest output report).
[[nodiscard]] std::vector<u8> rumble_report(Sony pad, bool bluetooth, usize length, u16 low, u16 high,
                                            const Triggers& triggers, std::optional<Rgb> lightbar = std::nullopt);
/// The report sent when the game exits: motors stopped, both DualSense
/// triggers released (0x05), and the default light bar back when asked.
[[nodiscard]] std::vector<u8> release_report(Sony pad, bool bluetooth, usize length, bool reset_lightbar);

/// The light bar's sources: the title's live colour, and the settings
/// menu's override.
class Lightbar {
 public:
  /// The menu's choice: a colour (or `off`) fixes it; nullopt, empty or
  /// `dynamic` follows the title (the default colour until it sets one).
  void set_live(std::optional<std::string_view> spec);
  void set_title(std::optional<Rgb> rgb) { title_ = rgb; }
  /// The colour to show: the menu's when it picked one, else `configured`
  /// (LARP_DS_LIGHTBAR) when the menu never chose, else the title's.
  [[nodiscard]] std::optional<Rgb> shown(std::optional<Rgb> configured) const noexcept;

 private:
  std::optional<Rgb> title_;
  // nullopt: no menu choice; holding nullopt: `dynamic`.
  std::optional<std::optional<Rgb>> live_;
};

/// XInput does not say which HID device a pad is. In Auto, XInput's pads
/// win when it lists any; in Both, each HID pad (`hid()`: id and state)
/// keeps the free slot it was given while it stays connected, and new ones
/// take the first free slots. `assigned` is each slot's HID pad.
[[nodiscard]] std::array<std::optional<PadState>, PADS> slots(
    Mode mode, std::array<std::optional<PadState>, PADS> xinput, std::array<std::optional<u64>, PADS>& assigned,
    const std::function<std::vector<std::pair<u64, PadState>>()>& hid);

}  // namespace larp::hle::gameinput::playstation
