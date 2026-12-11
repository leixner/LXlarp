#include "larp/hle/modules/gameinput/controls.h"

#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>

#include "check.h"

using namespace larp;
using namespace larp::hle::gameinput::controls;

namespace {

std::string read_all(const Path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

}  // namespace

TEST(controls_writer_vk_name_round_trips_with_parse_vk) {
  constexpr std::array<u8, 48> vks = {
      'W',  'E',  '0',  '9',  0x01, 0x02, 0x04, 0x05, 0x06, 0x20, 0x10, 0x11,
      0x12, 0x09, 0x0D, 0x1B, 0x08, 0x25, 0x26, 0x27, 0x28, 0x14, 0x2D, 0x2E,
      0x24, 0x23, 0x21, 0x22, 0x70, 0x7B, 0x60, 0x69, 0x6A, 0x6B, 0x6D, 0x6E,
      0x6F, 0xBD, 0xBB, 0xBC, 0xBE, 0xBF, 0xBA, 0xDB, 0xDD, 0xDC, 0xC0, 0xDE,
  };
  for (u8 vk : vks) {
    const std::string name = vk_name(vk);
    CHECK(parse_vk(name) == std::optional<u8>{vk});
  }
  CHECK(vk_name(0x01) == "Mouse1");
  CHECK(vk_name(0x05) == "Mouse4");
  CHECK(vk_name(0x06) == "Mouse5");
  CHECK(vk_name(0xF1) == "0xF1");

  CHECK(normalize_rebind_vk(0xA0) == 0x10);
  CHECK(normalize_rebind_vk(0xA1) == 0x10);
  CHECK(normalize_rebind_vk(0xA2) == 0x11);
  CHECK(normalize_rebind_vk(0xA3) == 0x11);
  CHECK(normalize_rebind_vk(0xA4) == 0x12);
  CHECK(normalize_rebind_vk(0xA5) == 0x12);
  CHECK(normalize_rebind_vk('W') == 'W');
}

TEST(controls_writer_upsert_preserves_comments_and_deduplicates_aliases) {
  // A mixed-case alias, the key twice (once in other case), a comment on a replaced line
  // (dropped with it) and unrelated lines (kept as they are).
  constexpr std::string_view raw =
      "# User comment\n[Controls]\nA = Shift ; old\nsensitivity = 1.5\nSPRINT = Alt\njump = Space\nsprint = x\n";
  constexpr std::array<std::string_view, 1> aliases = {"a"};
  const std::string updated = upsert_ini_key(raw, "sprint", aliases, "Ctrl");
  CHECK(updated == "# User comment\n[Controls]\nsprint = Ctrl\nsensitivity = 1.5\njump = Space\n");

  const Entries parsed = parse_ini(updated);
  CHECK(parsed.count("sprint") == 1 && parsed.at("sprint") == "Ctrl");
  CHECK(parsed.count("a") == 0);

  // An empty file gets the header comment and the key.
  CHECK(upsert_ini_key("", "invert_y", {}, "1") ==
        "# Mouse & Keyboard controls for larp (editable live via F10 -> Controls)\ninvert_y = 1\n");

  // CRLF line endings are kept.
  CHECK(upsert_ini_key("sensitivity = 1.0\r\n", "sensitivity", {}, "2.5") == "sensitivity = 2.5\r\n");
  CHECK(upsert_ini_key("x = 1\r\n# c\r\n", "y", {}, "2") == "x = 1\r\n# c\r\ny = 2\r\n");

  // `str::lines` keeps a bare `\r` that ends the text in its line.
  CHECK(upsert_ini_key("jump = Space\r", "sensitivity", {}, "2") == "jump = Space\r\nsensitivity = 2\n");

  // Keys are matched after Unicode white space is trimmed, as `str::trim` does.
  CHECK(upsert_ini_key("\xE3\x80\x80sprint\xC2\xA0= x\njump = Space\n", "sprint", {}, "Ctrl") ==
        "sprint = Ctrl\njump = Space\n");

  // Leading byte-order marks are dropped, every one of them.
  CHECK(upsert_ini_key("\xEF\xBB\xBF\xEF\xBB\xBFjump = Space\n", "jump", {}, "E") == "jump = E\n");
}

TEST(controls_writer_save_atomic_writes_and_replaces_file) {
  const Path dir = std::filesystem::temp_directory_path() / "larp_controls_writer_test";
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);

  const Path ini = dir / "sub" / "controls.ini";
  const auto r1 = save_atomic(ini, "sensitivity = 1.25\n");
  CHECK(r1.has_value());
  const auto r2 = save_atomic(ini, "sensitivity = 2.00\n");
  CHECK(r2.has_value());

  CHECK(read_all(ini) == "sensitivity = 2.00\n");
  CHECK(!std::filesystem::exists(dir / "sub" / "controls.ini.new"));

  std::filesystem::remove_all(dir, ec);
}

TEST(controls_writer_save_atomic_leaves_another_writers_temp_alone) {
  const Path dir = std::filesystem::temp_directory_path() / "larp_controls_writer_contended";
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);

  const Path ini = dir / "controls.ini";
  const Path tmp = dir / "controls.ini.new";
  {
    std::ofstream(ini, std::ios::binary) << "sensitivity = 1.00\n";
    std::ofstream(tmp, std::ios::binary) << "sentinel";
  }
  const auto r = save_atomic(ini, "sensitivity = 9.00\n");
  CHECK(!r.has_value());
  CHECK(read_all(tmp) == "sentinel");
  CHECK(read_all(ini) == "sensitivity = 1.00\n");

  std::filesystem::remove_all(dir, ec);
}
