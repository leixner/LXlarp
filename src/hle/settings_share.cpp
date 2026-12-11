// Port of larp-hle settings/share.rs's file format: see settings_share.h.
#include "larp/hle/settings_share.h"

#include <algorithm>
#include <charconv>
#include <format>
#include <set>

#include "larp/hle/modules/gameinput/controls.h"
#include "larp/hle/modules/gameinput/mouse.h"
#include "larp/hle/settings.h"

namespace larp::hle::settings::share {
namespace {

// Keys never exported nor imported besides the layer's own (LAYER_KEYS: folders): the memory budgets, which
// depend on the machine's card and memory.
constexpr std::string_view kExcluded[] = {"stream_budget", "card_budget"};

std::string lower(std::string_view s) {
  std::string out(s);
  for (char& c : out)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  return out;
}

std::string_view trim(std::string_view s) {
  const auto blank = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f'; };
  while (!s.empty() && blank(s.front())) s.remove_prefix(1);
  while (!s.empty() && blank(s.back())) s.remove_suffix(1);
  return s;
}

bool same(std::string_view a, std::string_view b) { return lower(a) == lower(b); }

void not_a_value(Plan& plan, const std::string& name, std::string_view value) {
  plan.skipped.emplace_back(name, std::format("`{}` is not a value it takes", value));
}

}  // namespace

bool excluded(std::string_view key) {
  const std::string k = lower(key);
  if (std::find(std::begin(LAYER_KEYS), std::end(LAYER_KEYS), k) != std::end(LAYER_KEYS)) return true;
  if (std::find(std::begin(kExcluded), std::end(kExcluded), k) != std::end(kExcluded)) return true;
  if (k.ends_with("_dir") || k.ends_with("_id")) return true;
  for (const std::string_view w : {"path", "folder", "dll", "device", "guid", "serial"})
    if (k.find(w) != std::string::npos) return true;
  return false;
}

bool looks_like_path(std::string_view value) noexcept {
  return value.find(":\\") != std::string_view::npos || value.find(":/") != std::string_view::npos ||
         value.starts_with("\\\\") || value.starts_with('/') || value.find('\\') != std::string_view::npos;
}

std::string render(std::span<const Entry> entries) {
  std::string out =
      "; LarpCity settings export (F10 menu). Share this file and import it with\n"
      "; F10 > Import settings (Picture tab; Display tab in the new look).\n"
      "; Never in it: folders (pipeline cache), paths, DLLs, device names,\n"
      "; memory budgets. Unknown keys are ignored and invalid values skipped.\n\n";
  out += std::format("[{}]\nformat = {}\nversion = {}\n", kHeader, kFormat, kVersion);
  for (const std::string_view section : {kSettingsSection, kMenuSection, kControlsSection}) {
    bool any = false;
    for (const Entry& e : entries) {
      if (e.section != section) continue;
      if (!any) {
        out += std::format("\n[{}]\n", section);
        any = true;
      }
      out += std::format("{} = {}\n", e.key, e.value);
    }
  }
  return out;
}

std::expected<std::vector<Line>, std::string> parse(std::string_view text) {
  if (text.starts_with("\xEF\xBB\xBF")) text.remove_prefix(3);
  std::string section;
  std::vector<Line> lines;
  usize number = 0;
  while (!text.empty() || number == 0) {
    const usize nl = text.find('\n');
    std::string_view raw = text.substr(0, nl);
    text = nl == std::string_view::npos ? std::string_view() : text.substr(nl + 1);
    ++number;
    const usize cut = raw.find_first_of(";#");
    const std::string_view t = trim(raw.substr(0, cut));
    if (!t.empty()) {
      if (t.front() == '[' && t.back() == ']' && t.size() >= 2) {
        section = lower(trim(t.substr(1, t.size() - 2)));
      } else if (const usize eq = t.find('='); eq != std::string_view::npos) {
        lines.push_back(Line{number, section, lower(trim(t.substr(0, eq))), std::string(trim(t.substr(eq + 1)))});
      }
    }
    if (text.empty()) break;
  }
  const auto header = [&](std::string_view key) -> std::optional<std::string_view> {
    for (auto it = lines.rbegin(); it != lines.rend(); ++it)
      if (it->section == kHeader && it->key == key) return it->value;
    return std::nullopt;
  };
  std::optional<u32> version;
  if (const auto v = header("version")) {
    u32 n = 0;
    const auto [end, ec] = std::from_chars(v->data(), v->data() + v->size(), n);
    if (ec == std::errc{} && end == v->data() + v->size()) version = n;
  }
  if (const auto f = header("format"); f && !same(*f, kFormat)) version.reset();
  if (!version) return std::unexpected(std::string("not a settings file made by the export (no [larp-settings] version)"));
  if (*version == 0 || *version > kVersion)
    return std::unexpected(std::format("version {} is not one this build reads (it reads up to {})", *version, kVersion));
  return lines;
}

std::optional<bool> flag(std::string_view value) noexcept {
  // ASCII case folded in place: nothing allocated (it is noexcept).
  const auto is = [&](std::string_view word) {
    if (value.size() != word.size()) return false;
    for (usize i = 0; i < word.size(); ++i) {
      const char c = value[i] >= 'A' && value[i] <= 'Z' ? static_cast<char>(value[i] - 'A' + 'a') : value[i];
      if (c != word[i]) return false;
    }
    return true;
  };
  if (is("1") || is("on") || is("true") || is("yes")) return true;
  if (is("0") || is("off") || is("false") || is("no")) return false;
  return std::nullopt;
}

std::vector<const Line*> last_line_wins(std::span<const Line> lines) {
  std::set<std::pair<std::string_view, std::string_view>> seen;
  std::vector<const Line*> kept;
  for (auto it = lines.rbegin(); it != lines.rend(); ++it)
    if (seen.emplace(it->section, it->key).second) kept.push_back(&*it);
  std::reverse(kept.begin(), kept.end());
  return kept;
}

Plan plan(std::span<const Line> lines, ChoiceOf choice_of) {
  namespace gs = game::settings;
  namespace gi = ::larp::hle::gameinput;
  Plan plan;
  for (const Line* l : last_line_wins(lines)) {
    if (l->section == kHeader) continue;
    const std::string name = std::format("{}.{}", l->section, l->key);
    if (excluded(l->key)) {
      plan.skipped.emplace_back(name, "machine-specific, never imported");
      continue;
    }
    if (looks_like_path(l->value)) {
      plan.skipped.emplace_back(name, "a path, never imported");
      continue;
    }
    if (l->section == kSettingsSection) {
      const std::string_view key = gs::renamed_key(l->key).value_or(std::string_view(l->key));
      const auto def = std::find_if(gs::SETTINGS.begin(), gs::SETTINGS.end(), [&](const gs::Setting& d) { return d.key == key; });
      if (def == gs::SETTINGS.end()) {
        plan.ignored.push_back(name);
      } else if (const std::optional<Pick> pick = choice_of(*def, l->value)) {
        plan.settings.emplace_back(static_cast<usize>(def - gs::SETTINGS.begin()), *pick);
      } else {
        not_a_value(plan, name, l->value);
      }
    } else if (l->section == kMenuSection) {
      if (l->key == "style") {
        const std::string v = lower(l->value);
        if (v == "classic") {
          ++plan.classic_style;
        } else if (v == "new") {
          plan.skipped.emplace_back(name, "the new look is not in LXlarp++ yet");
        } else {
          not_a_value(plan, name, l->value);
        }
      } else {
        // The menu's own file (see, text, console) and its start options: not in this build's menu.
        plan.skipped.emplace_back(name, "not in LXlarp++'s menu yet");
      }
    } else if (l->section == kControlsSection) {
      // Checked as the Rust checks them, then skipped: this build does not write controls.ini.
      bool ok = true;
      if (l->key == "profile") {
        ok = gi::controls::parse_profile(l->value).has_value();
      } else if (l->key == "enabled" || l->key == "invert_y" || l->key == "wheel_invert" ||
                 l->key == "keyboard_driving") {
        ok = flag(l->value).has_value();
      } else if (l->key == "sensitivity") {
        float v = 0;
        const auto [end, ec] = std::from_chars(l->value.data(), l->value.data() + l->value.size(), v);
        ok = ec == std::errc{} && end == l->value.data() + l->value.size() && v >= gi::mouse::MIN_SENS &&
             v <= gi::mouse::MAX_SENS;
      } else if (l->key == "vehicle_auto_center") {
        ok = gi::controls::parse_auto_center(l->value).has_value();
      }
      if (ok) {
        plan.skipped.emplace_back(name, "controls.ini is not written by LXlarp++ yet");
      } else {
        not_a_value(plan, name, l->value);
      }
    } else {
      plan.ignored.push_back(name);
    }
  }
  return plan;
}

// On the wide text, as the system gives it: no round trip through UTF-8 (or the ANSI code page) for a folder whose
// name is not ASCII.
std::wstring strip_verbatim(std::wstring_view text) {
  if (text.starts_with(L"\\\\?\\UNC\\")) return L"\\\\" + std::wstring(text.substr(8));
  if (text.starts_with(L"\\\\?\\")) return std::wstring(text.substr(4));
  return std::wstring(text);
}

std::string shorten_tail(std::string_view text, usize width) {
  // Characters, not bytes: a UTF-8 continuation byte starts none.
  std::vector<usize> starts;
  for (usize i = 0; i < text.size(); ++i)
    if ((static_cast<u8>(text[i]) & 0xC0) != 0x80) starts.push_back(i);
  const usize n = starts.size();
  if (n <= width) return std::string(text);
  const usize keep = width > 3 ? width - 3 : 0;
  return std::format("...{}", text.substr(keep == 0 ? text.size() : starts[n - keep]));
}

}  // namespace larp::hle::settings::share
