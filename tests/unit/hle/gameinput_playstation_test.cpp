// PlayStation pads' HID reports (port of larp-hle
// modules/gameinput/playstation.rs's tests of its pure part; those of the
// trigger hook, live intensity, shutdown and the pad-only ones need the HID
// threads and are not here).
#include <array>
#include <cmath>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/hle/modules/gameinput/playstation.h"

using namespace larp;
using namespace larp::hle::gameinput;
using namespace larp::hle::gameinput::playstation;

namespace {

std::span<const u8> bytes(const std::vector<u8>& v, usize from, usize to) {
  return std::span<const u8>(v).subspan(from, to - from);
}

template <usize N>
bool equal(std::span<const u8> got, const std::array<u8, N>& want) {
  return got.size() == N && std::equal(got.begin(), got.end(), want.begin());
}

bool equal(std::span<const u8> got, std::initializer_list<u8> want) {
  return got.size() == want.size() && std::equal(got.begin(), got.end(), want.begin());
}

PadState with(u32 buttons) {
  PadState s;
  s.buttons = buttons;
  return s;
}

bool at_rest(float v) { return std::fabs(v) < 0.01f; }

u32 crc_of(const std::vector<u8>& r) {
  static constexpr u8 kHeader[] = {0xA2};
  const std::span<const u8> parts[] = {kHeader, std::span<const u8>(r).first(74)};
  return playstation::crc32(parts);
}

bool crc_ends(const std::vector<u8>& r) {
  const u32 crc = crc_of(r);
  return r[74] == static_cast<u8>(crc) && r[75] == static_cast<u8>(crc >> 8) && r[76] == static_cast<u8>(crc >> 16) &&
         r[77] == static_cast<u8>(crc >> 24);
}

u32 le32(const Trigger& t, usize at) {
  return u32{t[at]} | u32{t[at + 1]} << 8 | u32{t[at + 2]} << 16 | u32{t[at + 3]} << 24;
}

// A DualSense USB report: sticks, triggers, counter, three button bytes,
// the rest zero.
std::vector<u8> dualsense_usb(std::array<u8, 4> sticks, std::array<u8, 2> triggers, std::array<u8, 3> buttons) {
  std::vector<u8> r(64, 0);
  r[0] = 0x01;
  std::copy(sticks.begin(), sticks.end(), r.begin() + 1);
  std::copy(triggers.begin(), triggers.end(), r.begin() + 5);
  std::copy(buttons.begin(), buttons.end(), r.begin() + 8);
  return r;
}

}  // namespace

TEST(playstation_an_effect_on_one_trigger_leaves_the_other_to_its_level) {
  Trigger weapon{0x25, 0x44, 0x00, 0x07};
  Trigger level{};
  level[0] = 0x26;
  level[9] = 40;
  const Triggers built{Trigger{}, weapon};
  const Triggers levels{level, level};
  CHECK((per_trigger(built, levels) == Triggers{level, weapon}));
  CHECK(per_trigger(Triggers{}, levels) == levels);
  CHECK(per_trigger(built, Triggers{}) == built);
}

TEST(playstation_a_pad_is_found_by_its_device_path) {
  CHECK(in_path(R"(\\?\HID#VID_054C&PID_0CE6&MI_03#8&1a2b3c&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030})") ==
        Sony::DualSense);
  CHECK(in_path(R"(\\?\hid#{00001124-0000-1000-8000-00805f9b34fb}_vid&0002054c_pid&0ce6#9&2b3c4d&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030})") ==
        Sony::DualSense);
  CHECK(in_path(R"(\\?\HID#VID_054C&PID_0DF2#7&aa&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030})") == Sony::DualSense);
  CHECK(in_path(R"(\\?\HID#VID_054C&PID_09CC#7&bb&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030})") == Sony::DualShock4);
  CHECK(!in_path(R"(\\?\HID#VID_045E&PID_0B13&IG_00#7&cc&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030})"));
  CHECK(!in_path(R"(\\?\HID#VID_054C&PID_1234#7&dd&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030})"));
  // Sony headphones share the vendor id: not a pad.
  CHECK(!in_path(R"(\\?\hid#{0000111e-0000-1000-8000-00805f9b34fb}_vid&0002054c_pid&0d58#a&2&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030})"));
  CHECK(!in_path("no ids here"));
}

TEST(playstation_automatic_input_prefers_the_remapper_and_falls_back_to_hid) {
  const PadState physical = with(A), remapped = with(Y);
  std::array<std::optional<u64>, PADS> assigned{};
  const std::array<std::optional<PadState>, PADS> none{};
  const std::array<std::optional<PadState>, PADS> xinput{std::nullopt, std::nullopt, remapped, std::nullopt};
  using Pads = std::vector<std::pair<u64, PadState>>;
  CHECK(slots(Mode::Auto, none, assigned, [&] { return Pads{{1, physical}}; })[0] == physical);
  bool asked = false;
  CHECK(slots(Mode::Auto, xinput, assigned, [&] { asked = true; return Pads{}; }) == xinput);
  CHECK(slots(Mode::Off, none, assigned, [&] { asked = true; return Pads{}; }) == none);
  CHECK(!asked);
  CHECK(slots(Mode::Auto, none, assigned, [&] { return Pads{{2, physical}}; })[0] == physical);
}

TEST(playstation_a_surviving_hid_pad_keeps_its_slot_through_disconnect_and_reconnect) {
  const PadState a = with(A), b = with(B), x = with(X);
  const std::array<std::optional<PadState>, PADS> xinput{std::nullopt, x, std::nullopt, std::nullopt};
  std::array<std::optional<u64>, PADS> assigned{};
  using Pads = std::vector<std::pair<u64, PadState>>;
  using Slots = std::array<std::optional<PadState>, PADS>;
  CHECK((slots(Mode::Both, xinput, assigned, [&] { return Pads{{7, a}, {8, b}}; }) == Slots{a, x, b, std::nullopt}));
  CHECK((slots(Mode::Both, xinput, assigned, [&] { return Pads{{8, b}}; }) ==
         Slots{std::nullopt, x, b, std::nullopt}));
  CHECK((slots(Mode::Both, xinput, assigned, [&] { return Pads{{8, b}, {9, a}}; }) == Slots{a, x, b, std::nullopt}));
}

TEST(playstation_the_pairing_report_holds_the_address) {
  std::array<u8, 20> pairing{};
  pairing[0] = 0x09;
  for (u8 i = 1; i <= 6; ++i) pairing[i] = i;
  CHECK((mac(pairing) == std::array<u8, 6>{1, 2, 3, 4, 5, 6}));
  // A pad that answered with nothing cannot be told apart.
  CHECK(!mac(std::array<u8, 1>{0x09}));
  CHECK(!mac(std::array<u8, 7>{0x09}));
}

TEST(playstation_a_usb_report_reads_as_a_pad) {
  std::vector<u8> report(64, 0);
  report[0] = 0x01;
  report[1] = 0, report[2] = 255, report[3] = 128, report[4] = 128;  // left stick: left, down
  report[5] = 255;                                                    // L2
  report[8] = 0x20 | 2;                                               // cross, D-pad right
  report[9] = 0x20 | 0x01;                                            // options, L1
  const auto pad = parse(Sony::DualSense, report, false);
  REQUIRE(pad.has_value());
  CHECK(pad->buttons == (A | RIGHT | MENU | LEFT_SHOULDER));
  CHECK(pad->left_x == -1.0f && pad->left_y == -1.0f && pad->left_trigger == 1.0f);
  CHECK(at_rest(pad->right_x) && at_rest(pad->right_y));
}

TEST(playstation_bluetooth_reports_read_one_byte_further_in) {
  std::vector<u8> report(78, 0);
  report[0] = 0x31;
  report[2] = 128, report[3] = 0, report[4] = 255, report[5] = 128;  // left up, right right
  report[7] = 255;                                                    // R2
  report[9] = 0x80 | 8;                                               // triangle, D-pad centred
  const auto pad = parse(Sony::DualSense, report, true);
  REQUIRE(pad.has_value());
  CHECK(pad->buttons == Y);
  CHECK(pad->left_y == 1.0f && pad->right_x == 1.0f && pad->right_trigger == 1.0f);
  // The same bytes over USB are not a pad report.
  CHECK(!parse(Sony::DualSense, report, false));
}

TEST(playstation_the_short_bluetooth_report_reads_too) {
  std::vector<u8> report(78, 0);
  report[0] = 0x01;
  for (usize i = 1; i < 5; ++i) report[i] = 128;
  report[5] = 0x40 | 4;  // circle, D-pad down
  report[7] = 0x02;      // touchpad click
  report[8] = 128;       // L2 halfway
  const auto pad = parse(Sony::DualSense, report, true);
  REQUIRE(pad.has_value());
  CHECK(pad->buttons == (B | DOWN | VIEW));
  CHECK(std::fabs(pad->left_trigger - 0.5f) < 0.01f);
}

// Ported from VIscosity's hid.rs tests (commit d8db7a0), through the Rust:
// sticks centre at 127.5 here, so 128 reads as nearly 0.
TEST(playstation_a_dualsense_on_usb_reads_as_a_console_pad) {
  // Cross, R1, Options, D-pad down-left; left stick fully up and left,
  // right stick at rest, L2 full.
  const auto r = dualsense_usb({0, 0, 128, 128}, {255, 0}, {0x20 | 5, 0x02 | 0x20, 0});
  const auto pad = parse(Sony::DualSense, r, false);
  REQUIRE(pad.has_value());
  CHECK(pad->buttons == (A | RIGHT_SHOULDER | MENU | DOWN | LEFT));
  CHECK(pad->left_x == -1.0f && pad->left_y == 1.0f);
  CHECK(at_rest(pad->right_x) && at_rest(pad->right_y));
  CHECK(pad->left_trigger == 1.0f && pad->right_trigger == 0.0f);
}

TEST(playstation_a_dualsense_on_bluetooth_reads_in_both_report_forms) {
  // The full report: the USB layout one byte later.
  const auto usb = dualsense_usb({255, 255, 0, 255}, {0, 128}, {0x80 | 8, 0x40, 0x02});
  std::vector<u8> full{0x31, 0x00};
  full.insert(full.end(), usb.begin() + 1, usb.end());
  full.resize(78, 0);
  const auto pad = parse(Sony::DualSense, full, true);
  REQUIRE(pad.has_value());
  CHECK(pad == parse(Sony::DualSense, usb, false));
  CHECK(pad->buttons == (Y | LEFT_STICK | VIEW));
  CHECK(pad->left_x == 1.0f && pad->left_y == -1.0f && pad->right_x == -1.0f && pad->right_y == -1.0f);
  // The short report before the full ones are asked for: buttons before
  // triggers.
  const std::array<u8, 10> short_report{0x01, 128, 128, 128, 128, 0x10, 0x01, 0, 0, 255};
  const auto shorter = parse(Sony::DualSense, short_report, true);
  REQUIRE(shorter.has_value());
  CHECK(shorter->buttons == (X | UP | LEFT_SHOULDER));
  CHECK(shorter->right_trigger == 1.0f);
}

TEST(playstation_a_dualshock_4_reads_on_usb_and_bluetooth) {
  std::vector<u8> usb(64, 0);
  usb[0] = 0x01;
  usb[1] = 128, usb[2] = 128, usb[3] = 255, usb[4] = 0;
  usb[5] = 0x40 | 2;     // circle, D-pad right
  usb[6] = 0x10 | 0x80;  // share, R3
  usb[7] = 0x02;         // touchpad click
  usb[8] = 0;
  usb[9] = 255;
  const auto pad = parse(Sony::DualShock4, usb, false);
  REQUIRE(pad.has_value());
  CHECK(pad->buttons == (B | RIGHT | VIEW | RIGHT_STICK));
  CHECK(pad->right_x == 1.0f && pad->right_y == 1.0f && pad->right_trigger == 1.0f);
  CHECK(at_rest(pad->left_x) && at_rest(pad->left_y) && pad->left_trigger == 0.0f);
  // The same 0x01 report on Bluetooth, before the full ones: 10 bytes.
  CHECK(parse(Sony::DualShock4, std::span<const u8>(usb).first(10), true) == pad);
  // The full Bluetooth report: two bytes further in.
  std::vector<u8> bt{0x11, 0xC0, 0x00};
  bt.insert(bt.end(), usb.begin() + 1, usb.end());
  bt.resize(547, 0);
  CHECK(parse(Sony::DualShock4, bt, true) == pad);
  // Reports that are not input state, or too short.
  CHECK(!parse(Sony::DualShock4, std::array<u8, 3>{0x05, 0, 0}, false));
  CHECK(!parse(Sony::DualShock4, std::span<const u8>(usb).first(9), false));
  CHECK(!parse(Sony::DualSense, std::span<const u8>{}, false));
  // A DualShock 4 report is not a DualSense's, nor the other way.
  CHECK(!parse(Sony::DualSense, bt, true));
  std::array<u8, 78> ds{};
  ds.fill(0x31);
  CHECK(!parse(Sony::DualShock4, ds, true));
}

// The raw click bits and the split click (used by the touchpad's right half).
TEST(playstation_raw_clicks_and_the_split_click) {
  const auto r = dualsense_usb({128, 128, 128, 128}, {0, 0}, {8, 0x10, 0x02});
  CHECK((raw_clicks(Sony::DualSense, r, false) == std::pair{true, true}));
  CHECK((raw_clicks(Sony::DualSense, std::span<const u8>(r).first(10), false) == std::pair{false, false}));
  CHECK((raw_clicks(Sony::DualSense, std::span<const u8>{}, false) == std::pair{false, false}));
  PadState s = with(VIEW | A);
  apply_split_click(s, false);
  CHECK(s.buttons == (MENU | A));
  s = with(VIEW);
  apply_split_click(s, true);
  CHECK(s.buttons == (MENU | VIEW));
}

TEST(playstation_the_adapter_without_a_pad_reads_as_no_pad) {
  std::array<u8, 64> report{};
  report[0] = 0x01;
  CHECK(!dongle_empty(report));
  report[31] = 0x04;
  CHECK(dongle_empty(report));
  // Only the 64-byte USB report says so.
  CHECK(!dongle_empty(std::span<const u8>(report).first(32)));
}

TEST(playstation_a_bluetooth_serial_number_holds_the_address_last_byte_first) {
  const std::optional<std::array<u8, 6>> pairing = std::array<u8, 6>{0x56, 0x34, 0x12, 0xEF, 0xCD, 0xAB};
  CHECK(serial_mac("abcdef123456") == pairing);
  CHECK(serial_mac("AB:CD:EF:12:34:56") == pairing);
  CHECK(serial_mac("ab-cd-ef-12-34-56") == pairing);
  CHECK(!serial_mac("000000000000"));
  CHECK(!serial_mac("abcdef12345"));
  CHECK(!serial_mac("abcdef1234567"));
  CHECK(!serial_mac("Wireless Controller"));
  CHECK(!serial_mac(""));
}

TEST(playstation_the_crc_is_ieee_crc_32) {
  static constexpr u8 kA[] = {'1', '2', '3', '4'}, kB[] = {'5', '6', '7', '8', '9'};
  const std::span<const u8> parts[] = {kA, kB};
  CHECK(playstation::crc32(parts) == 0xCBF43926u);
}

TEST(playstation_rumble_reports_put_the_motors_where_sony_reads_them) {
  auto r = rumble_report(Sony::DualSense, false, 48, 0xFF00, 0x8000, Triggers{});
  CHECK(r.size() == 48);
  CHECK(equal(bytes(r, 0, 5), {0x02, 0x03, 0x00, 0x80, 0xFF}));
  r = rumble_report(Sony::DualShock4, false, 32, 0x1000, 0x2000, Triggers{});
  CHECK(r.size() == 32);
  CHECK(equal(bytes(r, 0, 6), {0x05, 0x01, 0x00, 0x00, 0x20, 0x10}));
  // Over Bluetooth the CRC ends the 78-byte report however long the write is.
  for (const Sony pad : {Sony::DualSense, Sony::DualShock4}) {
    for (const usize length : {usize{78}, usize{547}}) {
      r = rumble_report(pad, true, length, 0xFFFF, 0, Triggers{});
      CHECK(r.size() == length);
      CHECK(crc_ends(r));
      CHECK(std::all_of(r.begin() + 78, r.end(), [](u8 b) { return b == 0; }));
    }
  }
  r = rumble_report(Sony::DualSense, true, 547, 0xFFFF, 0, Triggers{});
  CHECK(equal(bytes(r, 0, 7), {0x31, 0x00, 0x10, 0x03, 0x00, 0x00, 0xFF}));
  r = rumble_report(Sony::DualShock4, true, 547, 0xFFFF, 0, Triggers{});
  CHECK(equal(bytes(r, 0, 8), {0x11, 0xC0, 0x00, 0x01, 0x00, 0x00, 0x00, 0xFF}));
}

TEST(playstation_dualsense_reports_carry_trigger_effects) {
  const Triggers triggers{Trigger{0x03, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20},
                          Trigger{0x06, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}};
  auto r = rumble_report(Sony::DualSense, false, 48, 0, 0, triggers);
  CHECK(r[1] == (0x03 | 0x04 | 0x08));
  CHECK(equal(bytes(r, 11, 22), triggers.right));
  CHECK(equal(bytes(r, 22, 33), triggers.left));
  // Bluetooth moves the shared part three bytes in, so the effects too.
  r = rumble_report(Sony::DualSense, true, 547, 0, 0, triggers);
  CHECK(r[3] == (0x03 | 0x04 | 0x08));
  CHECK(equal(bytes(r, 13, 24), triggers.right));
  CHECK(equal(bytes(r, 24, 35), triggers.left));
  // The DualShock 4 has no adaptive triggers; only the motors.
  r = rumble_report(Sony::DualShock4, false, 32, 0, 0, triggers);
  CHECK(r[1] == 0x01);
  CHECK(std::all_of(r.begin() + 2, r.end(), [](u8 b) { return b == 0; }));
}

TEST(playstation_trigger_levels_use_the_vibration_form_and_release_cleanly) {
  const Trigger eff = vibration_for_mode(1.0f, false);
  CHECK(eff[0] == 0x26);
  CHECK(eff[1] == 0xFF && eff[2] == 0x03);
  CHECK(le32(eff, 3) == 0x3FFFFFFFu);
  CHECK(eff[9] == 80);
  CHECK(vibration_for_mode(0.0f, false) == Trigger{});
  const auto released = resolve_trigger_transition(Triggers{eff, Trigger{}}, Triggers{});
  CHECK(released.left == effect_off());
  CHECK(released.right == Trigger{});
  // An effect already released stays as nothing.
  CHECK(resolve_trigger_transition(Triggers{effect_off(), Trigger{}}, Triggers{}) == Triggers{});
}

TEST(playstation_title_presets_encode_multi_position_and_lightbar) {
  const Trigger pistol = title_presets::resistance({1, 1, 1, 1, 1, 1, 1, 1, 2, 1});
  CHECK(pistol[0] == 0x21);
  CHECK(pistol[1] == 0xFF && pistol[2] == 0x03);
  // Zone 8 has strength 2 (encoded 1), the others 1 (encoded 0).
  const u32 packed = le32(pistol, 3);
  CHECK(((packed >> (3 * 8)) & 0x7) == 1);
  CHECK(((packed >> (3 * 7)) & 0x7) == 0);
  const Trigger brake = title_presets::resistance(title_presets::VEH_BRAKE_HEAVY);
  CHECK(brake[0] == 0x21);
  // Zones 0..=2 off, 3..=9 on: 0x03F8.
  CHECK(brake[1] == 0xF8 && brake[2] == 0x03);
  // No zone at all: the trigger released.
  CHECK(title_presets::resistance({}) == effect_off());

  const auto usb = rumble_report(Sony::DualSense, false, 48, 0, 0, Triggers{}, title_presets::LIGHTBAR_MAGENTA);
  CHECK((usb[2] & 0x04) == 0x04);
  CHECK(equal(bytes(usb, 45, 48), {0xF3, 0x30, 0xD9}));
  // A USB write shorter than the light bar's bytes grows to hold them.
  CHECK(rumble_report(Sony::DualSense, false, 32, 0, 0, Triggers{}, title_presets::LIGHTBAR_RED).size() == 48);
  const auto bt = rumble_report(Sony::DualSense, true, 547, 0, 0, Triggers{}, title_presets::LIGHTBAR_RED);
  CHECK((bt[4] & 0x04) == 0x04);
  CHECK(equal(bytes(bt, 47, 50), {0xFF, 0x00, 0x00}));
}

TEST(playstation_dualshock4_lightbar_sets_rgb_over_usb_and_bluetooth_and_resets_on_exit) {
  // USB report 0x05: flags at [1] (rumble | LED), RGB at [6..9].
  const auto usb = rumble_report(Sony::DualShock4, false, 32, 0x8000, 0x4000, Triggers{}, title_presets::LIGHTBAR_MAGENTA);
  CHECK(usb[0] == 0x05 && usb[1] == 0x03);
  CHECK(usb[4] == 0x40 && usb[5] == 0x80);
  CHECK(equal(bytes(usb, 6, 9), title_presets::LIGHTBAR_MAGENTA));
  // Bluetooth report 0x11: flags at [3], RGB at [8..11], the CRC at [74..78].
  const auto bt = rumble_report(Sony::DualShock4, true, 547, 0x2000, 0x1000, Triggers{}, title_presets::LIGHTBAR_RED);
  CHECK(bt[0] == 0x11 && bt[1] == 0xC0 && bt[3] == 0x03);
  CHECK(bt[6] == 0x10 && bt[7] == 0x20);
  CHECK(equal(bytes(bt, 8, 11), title_presets::LIGHTBAR_RED));
  CHECK(crc_ends(bt));
  // The release on exit with the light bar reset puts the default blue back.
  const auto reset = release_report(Sony::DualShock4, false, 32, true);
  CHECK(reset[1] == 0x03);
  CHECK(reset[4] == 0 && reset[5] == 0);
  CHECK(equal(bytes(reset, 6, 9), LIGHTBAR_DEFAULT));
  // Without a colour the LED flag stays clear.
  const auto no_led = rumble_report(Sony::DualShock4, false, 32, 0x8000, 0, Triggers{});
  CHECK(no_led[1] == 0x01);
  CHECK(equal(bytes(no_led, 6, 9), {0, 0, 0}));
}

TEST(playstation_sony_pads_are_known_by_vendor_and_product) {
  CHECK(sony_of(0x054C, 0x0CE6) == Sony::DualSense);
  CHECK(sony_of(0x054C, 0x0DF2) == Sony::DualSense);
  CHECK(sony_of(0x054C, 0x05C4) == Sony::DualShock4);
  CHECK(sony_of(0x054C, 0x09CC) == Sony::DualShock4);
  CHECK(sony_of(0x054C, 0x0BA0) == Sony::DualShock4);
  CHECK(!sony_of(0x054C, 0x0268));  // DualShock 3
  CHECK(!sony_of(0x045E, 0x0B12));
}

TEST(playstation_env_parsers_trim_cmd_trailing_spaces) {
  // cmd's `set VAR=0 && ...` leaves a trailing space on the value.
  CHECK(parse_trigger_setting(std::nullopt) == TriggerSetting::Auto);
  CHECK(parse_trigger_setting("") == TriggerSetting::Auto);
  CHECK(parse_trigger_setting("   ") == TriggerSetting::Auto);
  CHECK(parse_trigger_setting("0") == TriggerSetting::Off);
  CHECK(parse_trigger_setting("0 ") == TriggerSetting::Off);
  CHECK(parse_trigger_setting(" off ") == TriggerSetting::Off);
  CHECK(parse_trigger_setting("FALSE") == TriggerSetting::Off);
  CHECK(parse_trigger_setting("1 ") == TriggerSetting::ForceOn);
  CHECK(parse_trigger_setting(" true ") == TriggerSetting::ForceOn);
  CHECK(parse_trigger_setting("2 ") == TriggerSetting::Test);
  CHECK(parse_trigger_setting(" 3 ") == TriggerSetting::Demo);

  CHECK(parse_dualsense_mode(std::nullopt) == Mode::Auto);
  CHECK(parse_dualsense_mode("0 ") == Mode::Off);
  CHECK(parse_dualsense_mode(" off ") == Mode::Off);
  CHECK(parse_dualsense_mode("1 ") == Mode::Both);

  CHECK(parse_flag("1") && parse_flag("1 ") && parse_flag(" true "));
  CHECK(!parse_flag("0 ") && !parse_flag(std::nullopt));
  // `str::trim`'s white space is Unicode's: a no-break space (U+00A0) and an
  // ideographic space (U+3000) are trimmed too.
  CHECK(parse_trigger_setting("\xE3\x80\x80off\xC2\xA0") == TriggerSetting::Off);
  CHECK(parse_flag("\xC2\xA0yes\xE3\x80\x80"));
  CHECK((parse_lightbar_color("\xE3\x80\x80#ff8000") == Rgb{0xFF, 0x80, 0x00}));

  CHECK(parse_wall_mode("wall") && parse_wall_mode("wall ") && parse_wall_mode(" WALL "));
  CHECK(!parse_wall_mode("0 ") && !parse_wall_mode(std::nullopt));

  const Trigger wall = vibration_for_mode(1.0f, true);
  CHECK(wall[0] == 0x21 && wall[9] == 0);
  const Trigger vib = vibration_for_mode(1.0f, false);
  CHECK(vib[0] == 0x26 && vib[9] == 80);
}

TEST(playstation_exit_release_report_releases_both_triggers_and_stops_motors) {
  const auto usb = release_report(Sony::DualSense, false, 48, false);
  CHECK(usb[0] == 0x02);
  CHECK(usb[1] == (0x03 | 0x04 | 0x08));
  CHECK((usb[2] & 0x04) == 0);  // light bar untouched
  CHECK(usb[3] == 0 && usb[4] == 0);
  CHECK(equal(bytes(usb, 11, 22), effect_off()));
  CHECK(equal(bytes(usb, 22, 33), effect_off()));
  const auto bt = release_report(Sony::DualSense, true, 547, true);
  CHECK(bt[0] == 0x31);
  CHECK(bt[3] == (0x03 | 0x04 | 0x08));
  CHECK((bt[4] & 0x04) == 0x04);  // light bar reset asked for
  CHECK(bt[5] == 0 && bt[6] == 0);
  CHECK(equal(bytes(bt, 13, 24), effect_off()));
  CHECK(equal(bytes(bt, 24, 35), effect_off()));
  CHECK(equal(bytes(bt, 47, 50), LIGHTBAR_DEFAULT));
  CHECK(crc_ends(bt));
  const auto ds4 = release_report(Sony::DualShock4, false, 32, false);
  CHECK(equal(bytes(ds4, 0, 6), {0x05, 0x01, 0x00, 0x00, 0x00, 0x00}));
}

TEST(playstation_zero_strength_vibration_releases_trigger_off) {
  // A scalar rumble that rounds to no force must not send 0x26 or 0x21 with
  // every zone on (larp #875).
  CHECK(vibration_for_mode(0.05f, false) == Trigger{});
  CHECK(vibration_for_mode(0.05f, true) == Trigger{});
  CHECK(vibration_for_mode(-1.0f, false) == Trigger{});
  const auto released = resolve_trigger_transition(Triggers{Trigger{}, vibration_for_mode(0.5f, false)}, Triggers{});
  CHECK(released.right == effect_off());
}

TEST(playstation_lightbar_color_parser_supports_off_and_named_presets) {
  CHECK((parse_lightbar_color("off") == Rgb{0, 0, 0}));
  CHECK((parse_lightbar_color(" OFF ") == Rgb{0, 0, 0}));
  CHECK(parse_lightbar_color("blue") == LIGHTBAR_DEFAULT);
  CHECK((parse_lightbar_color("#FF0080") == Rgb{0xFF, 0x00, 0x80}));
  CHECK((parse_lightbar_color("ff0080") == Rgb{0xFF, 0x00, 0x80}));
  CHECK(parse_lightbar_color("red ") == title_presets::LIGHTBAR_RED);
  CHECK(parse_lightbar_color("Orange") == title_presets::LIGHTBAR_AMBER);
  CHECK(!parse_lightbar_color("invalid"));
  CHECK(!parse_lightbar_color("#GG0000"));
}

TEST(playstation_live_lightbar_override_updates_and_returns_to_dynamic) {
  Lightbar bar;
  CHECK(!bar.shown(std::nullopt));
  CHECK(bar.shown(title_presets::LIGHTBAR_WHITE) == title_presets::LIGHTBAR_WHITE);
  bar.set_live("off");
  CHECK((bar.shown(std::nullopt) == Rgb{0, 0, 0}));
  bar.set_live("magenta");
  CHECK(bar.shown(std::nullopt) == title_presets::LIGHTBAR_MAGENTA);
  bar.set_live("blue");
  CHECK(bar.shown(std::nullopt) == LIGHTBAR_DEFAULT);
  bar.set_live("dynamic");
  CHECK(bar.shown(std::nullopt) == LIGHTBAR_DEFAULT);
  // Once the menu chose, LARP_DS_LIGHTBAR no longer counts.
  CHECK(bar.shown(title_presets::LIGHTBAR_WHITE) == LIGHTBAR_DEFAULT);
  bar.set_title(title_presets::LIGHTBAR_RED);
  CHECK(bar.shown(std::nullopt) == title_presets::LIGHTBAR_RED);
}
