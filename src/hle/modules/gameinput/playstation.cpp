// PlayStation pads' HID reports (port of larp-hle
// modules/gameinput/playstation.rs; see playstation.h).
#include "larp/hle/modules/gameinput/playstation.h"

#include <algorithm>
#include <cmath>

#include "larp/core/crc32.h"
#include "larp/core/switch.h"

namespace larp::hle::gameinput::playstation {

namespace {

// Rust's `str::trim`: Unicode's white space, not only ASCII's.
std::string_view trimmed(std::string_view s) noexcept { return switches::detail::trimmed(s); }

char lower(char c) noexcept { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c; }

bool same(std::string_view a, std::string_view b) noexcept {
  return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) { return lower(x) == lower(y); });
}

bool off_word(std::string_view v) noexcept { return v == "0" || same(v, "off") || same(v, "false") || same(v, "no"); }

std::optional<u8> hex_digit(char c) noexcept {
  if (c >= '0' && c <= '9') return static_cast<u8>(c - '0');
  if (c >= 'a' && c <= 'f') return static_cast<u8>(c - 'a' + 10);
  if (c >= 'A' && c <= 'F') return static_cast<u8>(c - 'A' + 10);
  return std::nullopt;
}

// Face buttons in the first button byte, the rest in the second and third
// (the PS button and the mute button have no console pad button). Both pads
// lay the three bytes out alike; the DualShock 4's Share is the DualSense's
// Create.
struct ButtonBit {
  usize byte;
  u8 mask;
  u32 bit;
};
constexpr ButtonBit kButtons[] = {
    {0, 0x10, X},              // square
    {0, 0x20, A},              // cross
    {0, 0x40, B},              // circle
    {0, 0x80, Y},              // triangle
    {1, 0x01, LEFT_SHOULDER},  //
    {1, 0x02, RIGHT_SHOULDER}, //
    {1, 0x10, VIEW},           // create
    {1, 0x20, MENU},           // options
    {1, 0x40, LEFT_STICK},     //
    {1, 0x80, RIGHT_STICK},    //
    {2, 0x02, VIEW},           // touchpad click
};

void put_le(std::span<u8> at, u32 v) noexcept {
  for (usize i = 0; i < 4; ++i) at[i] = static_cast<u8>(v >> (8 * i));
}

}  // namespace

std::optional<Sony> sony_of(u16 vendor, u16 product) noexcept {
  if (vendor != SONY) return std::nullopt;
  switch (product) {
    case 0x05C4:  // both revisions, and the wireless adapter
    case 0x09CC:
    case DONGLE:
      return Sony::DualShock4;
    case 0x0CE6:  // DualSense and DualSense Edge
    case 0x0DF2:
      return Sony::DualSense;
    default:
      return std::nullopt;
  }
}

std::optional<Sony> in_path(std::string_view path) noexcept {
  const auto find = [&](std::string_view key) -> std::optional<usize> {
    if (path.size() < key.size()) return std::nullopt;
    for (usize i = 0; i + key.size() <= path.size(); ++i) {
      if (same(path.substr(i, key.size()), key)) return i + key.size();
    }
    return std::nullopt;
  };
  const auto hex = [&](std::string_view key) -> std::optional<u16> {
    const auto at = find(key);
    if (!at || *at + 4 > path.size()) return std::nullopt;
    u16 v = 0;
    for (usize i = 0; i < 4; ++i) {
      const auto d = hex_digit(path[*at + i]);
      if (!d) return std::nullopt;
      v = static_cast<u16>(v << 4 | *d);
    }
    return v;
  };
  auto vendor = hex("vid_");
  if (!vendor) vendor = hex("vid&0002");
  if (!vendor) return std::nullopt;
  auto product = hex("pid_");
  if (!product) product = hex("pid&");
  if (!product) return std::nullopt;
  return sony_of(*vendor, *product);
}

Trigger encode_multi_position(u8 mode, const std::array<u8, 10>& strengths, u8 frequency_hz) noexcept {
  Trigger effect{};
  u16 mask = 0;
  u32 packed = 0;
  for (usize zone = 0; zone < strengths.size(); ++zone) {
    if (strengths[zone] == 0) continue;
    mask = static_cast<u16>(mask | (1u << zone));
    const u32 force = static_cast<u32>(std::min<u8>(strengths[zone], 8) - 1);
    packed |= force << (3 * zone);
  }
  if (mask == 0) return effect_off();
  effect[0] = mode;
  effect[1] = static_cast<u8>(mask & 0xFF);
  effect[2] = static_cast<u8>((mask >> 8) & 0x03);
  put_le(std::span(effect).subspan(3, 4), packed);
  effect[9] = frequency_hz;
  return effect;
}

Trigger zone_effect(u8 mode, u8 force, u8 frequency) noexcept {
  Trigger effect{};
  effect[0] = mode;
  effect[1] = 0xFF;  // zones 0..7
  effect[2] = 0x03;  // zones 8..9
  const u32 f = std::min<u8>(force, 7);
  u32 bits = 0;
  for (u32 zone = 0; zone < 10; ++zone) bits |= f << (3 * zone);
  put_le(std::span(effect).subspan(3, 4), bits);
  effect[9] = frequency;
  return effect;
}

TriggerSetting parse_trigger_setting(std::optional<std::string_view> raw) noexcept {
  if (!raw) return TriggerSetting::Auto;
  const std::string_view v = trimmed(*raw);
  if (v.empty()) return TriggerSetting::Auto;
  if (off_word(v)) return TriggerSetting::Off;
  if (v == "1") return TriggerSetting::ForceOn;
  if (v == "2") return TriggerSetting::Test;
  if (v == "3") return TriggerSetting::Demo;
  if (same(v, "on") || same(v, "true") || same(v, "yes")) return TriggerSetting::ForceOn;
  return TriggerSetting::Auto;
}

bool parse_flag(std::optional<std::string_view> raw) noexcept {
  if (!raw) return false;
  const std::string_view v = trimmed(*raw);
  return v == "1" || same(v, "on") || same(v, "true") || same(v, "yes");
}

std::optional<Rgb> parse_lightbar_color(std::string_view raw) noexcept {
  const std::string_view s = trimmed(raw);
  if (same(s, "off")) return Rgb{0, 0, 0};
  if (same(s, "blue")) return LIGHTBAR_DEFAULT;
  if (same(s, "red")) return title_presets::LIGHTBAR_RED;
  if (same(s, "amber") || same(s, "orange")) return title_presets::LIGHTBAR_AMBER;
  if (same(s, "magenta") || same(s, "pink")) return title_presets::LIGHTBAR_MAGENTA;
  if (same(s, "white")) return title_presets::LIGHTBAR_WHITE;
  const std::string_view hex = s.starts_with('#') ? s.substr(1) : s;
  if (hex.size() != 6) return std::nullopt;
  Rgb rgb{};
  for (usize i = 0; i < 3; ++i) {
    const auto hi = hex_digit(hex[2 * i]), lo = hex_digit(hex[2 * i + 1]);
    if (!hi || !lo) return std::nullopt;
    rgb[i] = static_cast<u8>(*hi << 4 | *lo);
  }
  return rgb;
}

bool parse_wall_mode(std::optional<std::string_view> raw) noexcept {
  static constexpr std::string_view kWall[] = {"wall"};
  return switches::word_in("LARP_DS_TRIGGER_RUMBLE", raw, kWall).has_value();
}

Mode parse_dualsense_mode(std::optional<std::string_view> raw) noexcept {
  if (!raw) return Mode::Auto;
  const std::string_view v = trimmed(*raw);
  if (off_word(v)) return Mode::Off;
  if (v == "1") return Mode::Both;
  return Mode::Auto;
}

Triggers per_trigger(const Triggers& built, const Triggers& levels) noexcept {
  const auto pick = [](const Trigger& own, const Trigger& level) { return own[0] != 0 ? own : level; };
  return Triggers{pick(built.left, levels.left), pick(built.right, levels.right)};
}

Triggers resolve_trigger_transition(const Triggers& sent, const Triggers& wanted) noexcept {
  const auto transition = [](const Trigger& prev, const Trigger& next) -> Trigger {
    if (next[0] != 0) return next;
    if (prev[0] != 0 && prev[0] != 0x05) return effect_off();
    return Trigger{};
  };
  return Triggers{transition(sent.left, wanted.left), transition(sent.right, wanted.right)};
}

Trigger vibration_for_mode(float level, bool wall) noexcept {
  if (!(level > 0.0f)) return Trigger{};
  const float clamped = std::clamp(level, 0.0f, 1.0f);
  const auto force = static_cast<u8>(std::round(clamped * 7.0f));
  // Never all zones with a packed force of 0, which the DualSense latches as
  // resistance level 1 (larp #875).
  if (force == 0) return Trigger{};
  if (wall) return zone_effect(0x21, force, 0);
  const auto freq = static_cast<u8>(std::round(28.0f + clamped * 52.0f));
  return zone_effect(0x26, force, freq);
}

u32 hat(u8 value) noexcept {
  switch (value & 0xF) {
    case 0: return UP;
    case 1: return UP | RIGHT;
    case 2: return RIGHT;
    case 3: return RIGHT | DOWN;
    case 4: return DOWN;
    case 5: return DOWN | LEFT;
    case 6: return LEFT;
    case 7: return LEFT | UP;
    default: return 0;
  }
}

std::optional<ReportOffsets> report_offsets(Sony pad, u8 report_id, bool bluetooth) noexcept {
  if (pad == Sony::DualSense) {
    if (report_id == 0x01 && !bluetooth) return ReportOffsets{1, 5, 8};
    if (report_id == 0x31 && bluetooth) return ReportOffsets{2, 6, 9};
    if (report_id == 0x01 && bluetooth) return ReportOffsets{1, 8, 5};
    return std::nullopt;
  }
  if (report_id == 0x01) return ReportOffsets{1, 8, 5};
  if (report_id == 0x11) return ReportOffsets{3, 10, 7};
  return std::nullopt;
}

std::pair<bool, bool> raw_clicks(Sony pad, std::span<const u8> report, bool bluetooth) noexcept {
  if (report.empty()) return {false, false};
  const auto at = report_offsets(pad, report[0], bluetooth);
  if (!at || report.size() < at->buttons + 3) return {false, false};
  return {(report[at->buttons + 1] & 0x10) != 0, (report[at->buttons + 2] & 0x02) != 0};
}

void apply_split_click(PadState& state, bool create_held) noexcept {
  if (!create_held) state.buttons &= ~VIEW;
  state.buttons |= MENU;
}

std::optional<PadState> parse(Sony pad, std::span<const u8> report, bool bluetooth) noexcept {
  if (report.empty()) return std::nullopt;
  const auto at = report_offsets(pad, report[0], bluetooth);
  if (!at) return std::nullopt;
  if (report.size() < at->sticks + 4 || report.size() < at->triggers + 2 || report.size() < at->buttons + 3)
    return std::nullopt;
  const std::span<const u8> bytes = report.subspan(at->buttons, 3);
  // 0 to 255 with 128 centred; down is positive on the pad, up here.
  const auto axis = [](u8 v) { return std::clamp((static_cast<float>(v) - 127.5f) / 127.5f, -1.0f, 1.0f); };
  u32 buttons = hat(bytes[0]);
  for (const ButtonBit& b : kButtons) {
    if ((bytes[b.byte] & b.mask) != 0) buttons |= b.bit;
  }
  PadState state;
  state.buttons = buttons;
  state.left_trigger = static_cast<float>(report[at->triggers]) / 255.0f;
  state.right_trigger = static_cast<float>(report[at->triggers + 1]) / 255.0f;
  state.left_x = axis(report[at->sticks]);
  state.left_y = -axis(report[at->sticks + 1]);
  state.right_x = axis(report[at->sticks + 2]);
  state.right_y = -axis(report[at->sticks + 3]);
  return state;
}

std::optional<std::array<u8, 6>> mac(std::span<const u8> pairing) noexcept {
  if (pairing.size() < 7) return std::nullopt;
  std::array<u8, 6> m{};
  std::copy_n(pairing.begin() + 1, 6, m.begin());
  if (m == std::array<u8, 6>{}) return std::nullopt;
  return m;
}

std::optional<std::array<u8, 6>> serial_mac(std::string_view serial) noexcept {
  std::array<u8, 12> digits{};
  usize n = 0;
  for (const char c : serial) {
    if (c == ':' || c == '-') continue;
    const auto d = hex_digit(c);
    if (!d || n == digits.size()) return std::nullopt;
    digits[n++] = *d;
  }
  if (n != 12) return std::nullopt;
  std::array<u8, 6> m{};
  // Last byte first.
  for (usize i = 0; i < 6; ++i) m[5 - i] = static_cast<u8>(digits[2 * i] << 4 | digits[2 * i + 1]);
  if (m == std::array<u8, 6>{}) return std::nullopt;
  return m;
}

bool dongle_empty(std::span<const u8> report) noexcept {
  return report.size() >= 64 && report[0] == 0x01 && (report[31] & 0x04) != 0;
}

u32 crc32(std::span<const std::span<const u8>> parts) noexcept {
  u32 crc = 0;
  for (const auto part : parts) crc = larp::crc32(crc, part);
  return crc;
}

std::vector<u8> rumble_report(Sony pad, bool bluetooth, usize length, u16 low16, u16 high16, const Triggers& triggers,
                              std::optional<Rgb> lightbar) {
  const auto low = static_cast<u8>(low16 >> 8), high = static_cast<u8>(high16 >> 8);
  const usize min_usb = (pad == Sony::DualSense && lightbar) ? 48 : 32;
  std::vector<u8> r(bluetooth ? 78 : std::max(length, min_usb), 0);
  // Where the part both transports share (flags, then the motors) starts.
  usize common = 1;
  if (pad == Sony::DualSense) {
    if (bluetooth) {
      r[0] = 0x31;
      r[1] = 0x00;  // sequence 0
      r[2] = 0x10;  // the tag Sony's driver sends
      common = 3;
    } else {
      r[0] = 0x02;
    }
  } else if (bluetooth) {
    r[0] = 0x11;
    r[1] = 0xC0;  // a HID report, with a CRC
    common = 3;
  } else {
    r[0] = 0x05;
  }
  // DualSense: compatible vibration and haptics select, plus the triggers
  // that carry an effect. DualShock 4: motors, plus the light bar when set.
  r[common] = pad == Sony::DualSense ? 0x03 : 0x01;
  const usize motors = pad == Sony::DualSense ? common + 2 : common + 3;
  r[motors] = high;
  r[motors + 1] = low;
  if (pad == Sony::DualSense) {
    if (triggers.right[0] != 0) {
      r[common] |= 0x04;
      std::copy(triggers.right.begin(), triggers.right.end(), r.begin() + static_cast<std::ptrdiff_t>(common + 10));
    }
    if (triggers.left[0] != 0) {
      r[common] |= 0x08;
      std::copy(triggers.left.begin(), triggers.left.end(), r.begin() + static_cast<std::ptrdiff_t>(common + 21));
    }
    if (lightbar && r.size() > common + 46) {
      r[common + 1] |= 0x04;   // DS_OUTPUT_VALID_FLAG1_LIGHTBAR_CONTROL_ENABLE
      r[common + 38] |= 0x02;  // light bar setup enable
      r[common + 41] = 0x02;   // enable the LEDs at once
      r[common + 44] = (*lightbar)[0];
      r[common + 45] = (*lightbar)[1];
      r[common + 46] = (*lightbar)[2];
    }
  } else if (lightbar && r.size() > common + 7) {
    // DS4_OUTPUT_VALID_FLAG0_LED: RGB at common+5..=common+7.
    r[common] |= 0x02;
    r[common + 5] = (*lightbar)[0];
    r[common + 6] = (*lightbar)[1];
    r[common + 7] = (*lightbar)[2];
  }
  if (bluetooth) {
    static constexpr u8 kHeader[] = {0xA2};
    const std::span<const u8> parts[] = {kHeader, std::span<const u8>(r).first(74)};
    put_le(std::span(r).subspan(74, 4), crc32(parts));
    r.resize(std::max<usize>(length, 78), 0);
  }
  return r;
}

std::vector<u8> release_report(Sony pad, bool bluetooth, usize length, bool reset_lightbar) {
  return rumble_report(pad, bluetooth, length, 0, 0, Triggers{effect_off(), effect_off()},
                       reset_lightbar ? std::optional<Rgb>(LIGHTBAR_DEFAULT) : std::nullopt);
}

void Lightbar::set_live(std::optional<std::string_view> spec) {
  std::optional<Rgb> parsed;
  if (spec) {
    const std::string_view s = trimmed(*spec);
    if (!s.empty() && !same(s, "dynamic")) parsed = parse_lightbar_color(s);
  }
  if (!parsed && !title_) title_ = LIGHTBAR_DEFAULT;
  live_ = parsed;
}

std::optional<Rgb> Lightbar::shown(std::optional<Rgb> configured) const noexcept {
  if (live_) return *live_ ? *live_ : title_;
  return configured ? configured : title_;
}

std::array<std::optional<PadState>, PADS> slots(Mode mode, std::array<std::optional<PadState>, PADS> xinput,
                                                std::array<std::optional<u64>, PADS>& assigned,
                                                const std::function<std::vector<std::pair<u64, PadState>>()>& hid) {
  const bool any_xinput = std::any_of(xinput.begin(), xinput.end(), [](const auto& s) { return s.has_value(); });
  if (mode == Mode::Off || (mode == Mode::Auto && any_xinput)) {
    assigned.fill(std::nullopt);
    return xinput;
  }
  const std::vector<std::pair<u64, PadState>> pads = hid();
  for (usize slot = 0; slot < PADS; ++slot) {
    const auto found = std::find_if(pads.begin(), pads.end(), [&](const auto& p) { return assigned[slot] == p.first; });
    if (!xinput[slot] && found != pads.end()) {
      xinput[slot] = found->second;
    } else {
      assigned[slot] = std::nullopt;
    }
  }
  for (const auto& [id, state] : pads) {
    if (std::find(assigned.begin(), assigned.end(), std::optional<u64>(id)) != assigned.end()) continue;
    const auto free = std::find_if(xinput.begin(), xinput.end(), [](const auto& s) { return !s.has_value(); });
    if (free == xinput.end()) break;
    const auto slot = static_cast<usize>(free - xinput.begin());
    xinput[slot] = state;
    assigned[slot] = id;
  }
  return xinput;
}

}  // namespace larp::hle::gameinput::playstation
