#include "larp/gpu/perf_flags.h"

#include <windows.h>

#include <atomic>
#include <string>

#include "larp/core/log.h"

namespace larp::gpu::perf_flags {
namespace {

// What a test forced: 0 nothing, 1 off, 2 on.
std::atomic<u8> g_forced[static_cast<usize>(Flag::Count)];

bool blank(char c) noexcept { return c == ' ' || (c >= '\t' && c <= '\r'); }

// The environment's answer for `var`, said in the log.
bool read(const char* var, const char* label) {
  char value[64];
  const DWORD n = GetEnvironmentVariableA(var, value, sizeof value);
  // Not set (or set to nothing, which leaves it on too); a value too long
  // for the buffer is neither of the two that turn it off.
  const bool on = n == 0 || n >= sizeof value || flag_on(std::string_view(value, n));
  const std::string text = std::string("perf: ") + label + " (" + var + ")";
  log_text(Level::Info, "larp_gpu::perf_flags", text + (on ? " on=true" : " on=false"));
  return on;
}

bool answer(Flag flag, bool from_environment) noexcept {
  const u8 forced = g_forced[static_cast<usize>(flag)].load(std::memory_order_relaxed);
  return forced == 0 ? from_environment : forced == 2;
}

}  // namespace

bool flag_on(std::optional<std::string_view> value) noexcept {
  if (!value) return true;
  std::string_view v = *value;
  while (!v.empty() && blank(v.front())) v.remove_prefix(1);
  while (!v.empty() && blank(v.back())) v.remove_suffix(1);
  if (v == "0") return false;
  if (v.size() != 3) return true;
  const auto lower = [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; };
  return !(lower(v[0]) == 'o' && lower(v[1]) == 'f' && lower(v[2]) == 'f');
}

bool fast_heap_tables() {
  static const bool on = read("LARP_FAST_HEAP_TABLES", "fast heap table cache");
  return answer(Flag::FastHeapTables, on);
}

bool opt_copy_batch() {
  static const bool on = read("LARP_OPT_COPY_BATCH", "copy-upload batching & coalescing");
  return answer(Flag::OptCopyBatch, on);
}

bool opt_view_mirror() {
  static const bool on = read("LARP_OPT_VIEW_MIRROR", "descriptor view mirror fast path");
  return answer(Flag::OptViewMirror, on);
}

bool opt_list_reuse() {
  static const bool on = read("LARP_OPT_LIST_REUSE", "command-list reset/recycle fast path");
  return answer(Flag::OptListReuse, on);
}

bool opt_release_held() {
  static const bool on = read("LARP_OPT_RELEASE_HELD", "non-blocking release_held + bounded COM reaper");
  return answer(Flag::OptReleaseHeld, on);
}

bool opt_skip_untouched_lists() {
  static const bool on = read("LARP_OPT_SKIP_UNTOUCHED_LISTS", "skip submitting untouched title command lists");
  return answer(Flag::OptSkipUntouchedLists, on);
}

namespace {
// 0 to 2, the mode read; 255 not read yet.
std::atomic<u8> g_record_priority{255};
// 0 nothing forced, else the mode + 1.
std::atomic<u8> g_record_priority_forced{0};
}  // namespace

u8 record_priority_mode(std::optional<std::string_view> value) noexcept {
  if (!value) return 0;
  std::string_view v = *value;
  while (!v.empty() && blank(v.front())) v.remove_prefix(1);
  while (!v.empty() && blank(v.back())) v.remove_suffix(1);
  const auto is = [&](std::string_view word) {
    if (v.size() != word.size()) return false;
    for (usize i = 0; i < v.size(); ++i) {
      const char c = v[i] >= 'A' && v[i] <= 'Z' ? static_cast<char>(v[i] - 'A' + 'a') : v[i];
      if (c != word[i]) return false;
    }
    return true;
  };
  if (v == "1" || is("on")) return 1;
  if (is("ab")) return 2;
  return 0;
}

u8 opt_record_priority() {
  if (const u8 forced = g_record_priority_forced.load(std::memory_order_relaxed); forced != 0) return forced - 1;
  static const u8 mode = [] {
    char value[64];
    const DWORD n = GetEnvironmentVariableA("LARP_OPT_RECORD_PRIORITY", value, sizeof value);
    const u8 m = n == 0 || n >= sizeof value ? u8{0} : record_priority_mode(std::string_view(value, n));
    log_text(Level::Info, "larp_gpu::perf_flags",
             "perf: title recording threads at HIGHEST priority (LARP_OPT_RECORD_PRIORITY) mode=" + std::to_string(m));
    g_record_priority.store(m, std::memory_order_relaxed);
    return m;
  }();
  return mode;
}

u8 record_priority_if_read() noexcept {
  if (const u8 forced = g_record_priority_forced.load(std::memory_order_relaxed); forced != 0) return forced - 1;
  const u8 m = g_record_priority.load(std::memory_order_relaxed);
  return m == 255 ? 0 : m;
}

namespace detail {
void force_record_priority(std::optional<u8> mode) noexcept {
  g_record_priority_forced.store(mode ? static_cast<u8>(*mode + 1) : u8{0}, std::memory_order_relaxed);
}

void force(Flag flag, std::optional<bool> on) noexcept {
  g_forced[static_cast<usize>(flag)].store(on ? (*on ? u8{2} : u8{1}) : u8{0}, std::memory_order_relaxed);
}
}  // namespace detail

}  // namespace larp::gpu::perf_flags
