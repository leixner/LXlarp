// The settings export's format (larp-hle settings/share.rs's tests at 06c7b857, as far as LXlarp++'s menu goes:
// it takes [settings] and the classic style; the rest is checked and skipped), and an import through the menu.
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <expected>
#include <ranges>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <vector>

#include "check.h"
#include "larp/game/settings.h"
#include "larp/hle/settings.h"
#include "larp/hle/settings_menu.h"
#include "larp/hle/settings_share.h"

using namespace larp;
namespace share = larp::hle::settings::share;
namespace gs = larp::game::settings;

namespace {

// The choice of `def` for `value`, as the menu reads one (text any case, `default`, or the number).
std::optional<share::Pick> choice(const gs::Setting& def, std::string_view value) {
  std::string v(value);
  for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (v == "default") return share::Pick{};
  for (usize i = 0; i < def.choices.size(); ++i) {
    std::string t(def.choices[i].text);
    for (char& c : t) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (t == v) return share::Pick{i};
  }
  return std::nullopt;
}

share::Plan plan_of(std::string_view text) {
  const auto lines = share::parse(text);
  CHECK(lines.has_value());
  return lines ? share::plan(*lines, &choice) : share::Plan{};
}

std::vector<std::string> skipped_keys(const share::Plan& p) {
  std::vector<std::string> out;
  for (const auto& [k, why] : p.skipped) out.push_back(k);
  return out;
}

}  // namespace

TEST(settings_share_what_is_exported_is_imported_as_it_was) {
  const std::vector<share::Entry> entries = {
      {share::kSettingsSection, "gamma", "default"},
      {share::kSettingsSection, "upscaler", "default"},
      {share::kMenuSection, "style", "classic"},
  };
  const std::string text = share::render(entries);
  CHECK(text.find("[larp-settings]\nformat = larp-settings\nversion = 1") != std::string::npos);
  const share::Plan p = plan_of(text);
  CHECK(p.skipped.empty());
  CHECK(p.ignored.empty());
  REQUIRE(p.settings.size() == 2);
  CHECK(gs::SETTINGS[p.settings[0].first].key == "gamma");
  CHECK(gs::SETTINGS[p.settings[1].first].key == "upscaler");
  CHECK(!p.settings[0].second && !p.settings[1].second);
  CHECK(p.classic_style == 1);
}

TEST(settings_share_a_choice_of_every_option_round_trips) {
  for (const gs::Setting& def : gs::SETTINGS) {
    std::vector<std::string_view> texts = {"default"};
    for (const auto& c : def.choices) texts.push_back(c.text);
    for (usize n = 0; n < texts.size(); ++n) {
      const std::vector<share::Entry> e = {{share::kSettingsSection, std::string(def.key), std::string(texts[n])}};
      const share::Plan p = plan_of(share::render(e));
      CHECK(p.skipped.empty());
      REQUIRE(p.settings.size() == 1);
      CHECK(gs::SETTINGS[p.settings[0].first].key == def.key);
      CHECK(p.settings[0].second == (n == 0 ? share::Pick{} : share::Pick{n - 1}));
    }
  }
}

TEST(settings_share_an_export_with_an_old_key_still_imports) {
  const share::Plan p = plan_of("[larp-settings]\nversion = 1\n[settings]\ntex_lod_scale_global = 0.75\n");
  REQUIRE(p.settings.size() == 1);
  CHECK(gs::SETTINGS[p.settings[0].first].key == "texture_distance_all");
  CHECK(p.ignored.empty());
}

TEST(settings_share_unknown_keys_are_ignored_and_invalid_values_are_skipped) {
  const share::Plan p = plan_of(
      "[larp-settings]\nversion = 1\n[settings]\nno_such_option = 3\ngamma = banana\nupscaler = default\n"
      "[menu]\nstyle = sideways\n[controls]\nsensitivity = 99\ninvert_y = maybe\n[extras]\nx = 1\n");
  REQUIRE(p.settings.size() == 1);
  CHECK(gs::SETTINGS[p.settings[0].first].key == "upscaler");
  CHECK(p.classic_style == 0);
  CHECK((skipped_keys(p) ==
         std::vector<std::string>{"settings.gamma", "menu.style", "controls.sensitivity", "controls.invert_y"}));
  CHECK((p.ignored == std::vector<std::string>{"settings.no_such_option", "extras.x"}));
}

TEST(settings_share_what_neo_does_not_have_is_checked_and_skipped) {
  const share::Plan p = plan_of(
      "[larp-settings]\nversion = 1\n[menu]\nstyle = new\nsee = 30\nadvisor = 0\n"
      "[controls]\nprofile = custom\nsensitivity = 1.50\nvehicle_auto_center = auto\nmove_up = Up\n");
  CHECK(p.settings.empty());
  CHECK(p.classic_style == 0);
  CHECK(p.ignored.empty());
  CHECK((skipped_keys(p) == std::vector<std::string>{"menu.style", "menu.see", "menu.advisor", "controls.profile",
                                                     "controls.sensitivity", "controls.vehicle_auto_center",
                                                     "controls.move_up"}));
  CHECK(p.skipped[0].second == "the new look is not in LXlarp++ yet");
  CHECK(p.skipped[3].second == "controls.ini is not written by LXlarp++ yet");
}

TEST(settings_share_machine_specific_keys_and_paths_are_never_imported) {
  const share::Plan p = plan_of(
      "[larp-settings]\nversion = 1\n[layer]\nkeep_graphics_pipelines = 1\npipeline_cache_dir = E:\\pso\n"
      "[settings]\npipeline_cache_dir = default\ngamma = D:\\x\n[menu]\nstream_budget = 4000\ncard_budget = 8192\n"
      "dlss_dll_path = C:\\a.dll\nstyle = /etc/passwd\n");
  CHECK(p.settings.empty() && p.classic_style == 0);
  CHECK(p.skipped.size() == 8);
  CHECK(p.ignored.empty());
}

TEST(settings_share_the_export_never_has_a_machine_specific_key) {
  for (const std::string_view key : larp::hle::settings::LAYER_KEYS) CHECK(share::excluded(key));
  CHECK(share::excluded("stream_budget") && share::excluded("card_budget"));
  for (const gs::Setting& def : gs::SETTINGS) CHECK(!share::excluded(def.key));
  const std::vector<share::Entry> e = {{share::kSettingsSection, "gamma", "default"}};
  std::string values;
  for (const std::string_view line : std::views::split(share::render(e), '\n') |
                                         std::views::transform([](auto r) { return std::string_view(r); }))
    if (!line.starts_with(';')) values += std::string(line) + "\n";
  for (const std::string_view bad : {"pipeline_cache_dir", "stream_budget", ":\\", "dll"})
    CHECK(values.find(bad) == std::string::npos);
}

TEST(settings_share_a_file_that_is_not_an_export_is_refused) {
  CHECK(!share::parse("gamma = default\n").has_value());
  CHECK(!share::parse("[larp-settings]\nversion = 0\n").has_value());
  CHECK(!share::parse("[larp-settings]\nversion = 2\n").has_value());
  CHECK(!share::parse("[larp-settings]\nformat = something-else\nversion = 1\n").has_value());
  CHECK(!share::parse("[larp-settings]\nversion = x\n").has_value());
  CHECK(share::parse("\xEF\xBB\xBF[LARP-SETTINGS]\nVersion = 1\n").has_value());
  CHECK(share::parse("[larp-settings]\nversion = 1 ; ours\n").has_value());
}

TEST(settings_share_a_key_written_twice_counts_once_and_the_last_line_wins) {
  const gs::Setting& def = gs::SETTINGS[0];
  const share::Plan p = plan_of(std::format("[larp-settings]\nversion = 1\n[settings]\n{0} = default\n{0} = {1}\n",
                                            def.key, def.choices[0].text));
  CHECK(p.skipped.empty() && p.ignored.empty());
  REQUIRE(p.settings.size() == 1);
  CHECK(p.settings[0].second == share::Pick{0});
  // A later bad line is the one that counts: the earlier good value is not applied.
  const share::Plan later =
      plan_of(std::format("[larp-settings]\nversion = 1\n[settings]\n{0} = {1}\n{0} = banana\n", def.key,
                          def.choices[0].text));
  CHECK(later.settings.empty());
  CHECK(later.skipped.size() == 1);
}

TEST(settings_share_paths_are_clean_and_a_long_one_keeps_its_end) {
  CHECK(share::strip_verbatim(L"\\\\?\\C:\\Games\\larp\\settings.ini") == L"C:\\Games\\larp\\settings.ini");
  CHECK(share::strip_verbatim(L"\\\\?\\UNC\\host\\share\\x.ini") == L"\\\\host\\share\\x.ini");
  CHECK(share::strip_verbatim(L"D:\\plain.ini") == L"D:\\plain.ini");
  // A folder whose name is not ASCII comes back as it went in (no trip through the ANSI code page).
  CHECK(share::strip_verbatim(L"\\\\?\\C:\\Spiele\\L\u00e4rp\\\u30c6\\x.ini") == L"C:\\Spiele\\L\u00e4rp\\\u30c6\\x.ini");
  CHECK(share::flag("ON") == std::optional<bool>(true) && share::flag("No") == std::optional<bool>(false));
  CHECK(!share::flag("onn").has_value() && !share::flag("").has_value());
  CHECK(share::shorten_tail("short", 10) == "short");
  const std::string s = share::shorten_tail("C:\\Users\\someone\\AppData\\Local\\Game\\larp-settings-export.ini", 30);
  CHECK(s.size() == 30);
  CHECK(s.starts_with("...") && s.ends_with("larp-settings-export.ini"));
}

// An import through the menu: the settings file is written the way a change in the menu writes it.
TEST(settings_share_an_import_changes_options_through_the_menus_own_save) {
  namespace menu = larp::hle::settings::menu;
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() / std::format("larp_share_{}", GetCurrentProcessId());
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "settings.ini";
  { std::ofstream(path, std::ios::binary) << ""; }
  const auto gamma = std::find_if(gs::SETTINGS.begin(), gs::SETTINGS.end(), [](const gs::Setting& d) { return d.key == "gamma"; });
  REQUIRE(gamma != gs::SETTINGS.end());
  const std::string_view chosen = gamma->choices[0].text;
  const std::filesystem::path file = dir / "shared.ini";
  {
    std::ofstream(file, std::ios::binary) << std::format(
        "[larp-settings]\nversion = 1\n[settings]\ngamma = {}\nbogus = 1\nresolution = D:\\x\n[menu]\nstyle = classic\n",
        chosen);
  }
  static std::filesystem::path g_file;
  g_file = file;
  larp::hle::settings::detail::reset_for_test();
  larp::hle::settings::load(path);
  menu::detail::reset_for_test();
  menu::detail::set_share_hooks_for_test(menu::detail::ShareHooks{
      .pick = [](const std::filesystem::path&) -> std::expected<std::optional<std::filesystem::path>, std::string> {
        return std::optional(g_file);
      },
      .show = [](const std::filesystem::path&) {},
  });
  auto now = menu::detail::Instant{} + std::chrono::hours(1);
  const auto press = [&](u32 action) {
    now += std::chrono::milliseconds(10);
    (void)menu::detail::input_at(action, 0, {}, now);
    now += std::chrono::milliseconds(10);
    (void)menu::detail::input_at(0, 0, {}, now);
  };
  press(menu::TOGGLE);
  press(menu::UP);  // the last row of the Picture tab: the import
  press(menu::CONFIRM);
  const auto panel = menu::detail::shown_for_test();
  std::string saved;
  {
    std::ifstream in(path, std::ios::binary);
    saved.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  }
  larp::hle::settings::detail::reset_for_test();
  menu::detail::reset_for_test();
  std::filesystem::remove_all(dir);
  REQUIRE(panel.has_value());
  bool noted = false;
  for (const auto& row : panel->rows)
    for (const auto& span : row.spans)
      if (span.text.starts_with("Imported: 2 applied, 1 skipped, 1 ignored.")) noted = true;
  CHECK(noted);
  CHECK(saved.find(std::format("gamma = {}", chosen)) != std::string::npos);
}
