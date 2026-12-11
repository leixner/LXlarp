// Switches of the layer's optimizations of CPU overhead, read from the
// environment (port of larp-gpu perf_flags.rs). Every optimization is on by
// default; <FLAG>=0 or <FLAG>=off turns it off, to compare with and without
// it with no rebuild. Each is read once and said once in the log.
#pragma once

#include <optional>
#include <string_view>

#include "larp/core/base.h"

namespace larp::gpu::perf_flags {

// Whether a flag's value (none: not set) leaves its optimization on: unset,
// or anything but 0 / off (any case). Blanks around the value are ignored:
// `set LARP_OPT_COPY_BATCH=0 ` in a .cmd keeps the space, and the switch must
// still turn the path off.
[[nodiscard]] bool flag_on(std::optional<std::string_view> value) noexcept;

// LARP_FAST_HEAP_TABLES: fast heap table cache.
[[nodiscard]] bool fast_heap_tables();
// LARP_OPT_COPY_BATCH: copy-upload batching & coalescing.
[[nodiscard]] bool opt_copy_batch();
// LARP_OPT_VIEW_MIRROR: descriptor view mirror fast path.
[[nodiscard]] bool opt_view_mirror();
// LARP_OPT_LIST_REUSE: command-list reset/recycle fast path.
[[nodiscard]] bool opt_list_reuse();
// LARP_OPT_RELEASE_HELD: non-blocking release_held + bounded COM reaper.
[[nodiscard]] bool opt_release_held();
// LARP_OPT_SKIP_UNTOUCHED_LISTS: skip submitting untouched title command lists.
[[nodiscard]] bool opt_skip_untouched_lists();
// LARP_OPT_RECORD_PRIORITY (upstream #3751, opt-in unlike the flags above): 1 (`1` or `on`) raises the title's
// recording threads to THREAD_PRIORITY_HIGHEST (list's recording_priority); 2 (`ab`) switches that at every
// frame-rate line, for a measurement in one run; 0 (unset or anything else) leaves them as the title made them.
// Read once, said once.
[[nodiscard]] u8 opt_record_priority();
// opt_record_priority's mode if it has been read (at the first reset of a title list), else 0, without reading it.
[[nodiscard]] u8 record_priority_if_read() noexcept;
// The mode a value of LARP_OPT_RECORD_PRIORITY asks for.
[[nodiscard]] u8 record_priority_mode(std::optional<std::string_view> value) noexcept;

// For tests: a switch's answer whatever the environment says (0 off, 1 on;
// none: what the environment said). Not for the title's threads.
enum class Flag : u8 {
  FastHeapTables,
  OptCopyBatch,
  OptViewMirror,
  OptListReuse,
  OptReleaseHeld,
  OptSkipUntouchedLists,
  Count,
};
namespace detail {
void force(Flag flag, std::optional<bool> on) noexcept;
// opt_record_priority's mode as a test wants it (none: the environment's).
void force_record_priority(std::optional<u8> mode) noexcept;
}

}  // namespace larp::gpu::perf_flags
