#include "larp/gpu/streamed.h"

#include <windows.h>

#include <atomic>
#include <format>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/finals.h"
#include "larp/gpu/mips.h"
#include "larp/gpu/texevents.h"

namespace larp::gpu::streamed {
namespace {

constexpr std::string_view kModule = "larp_gpu::streamed";

StreamedHooks g_hooks;

// The windows last told (placed, released): our own writes into window A are
// found in the registry through them. Never read torn (upstream #5538).
detail::WindowSlot g_windows;

void note_windows(Windows w) {
  if (!g_windows.note(w)) return;
  if (log_cap() >= Level::Debug)
    log_text(Level::Debug, kModule,
             std::format("streamed chunks: the pager's windows (a chunk's range is kept at its window-B address, which "
                         "the GPU is given) cpu={:#x} gpu={:#x} size={:#x}",
                         w.cpu, w.gpu, w.size));
}

// The content of `pages` (title memory, committed; sorted, apart) goes back
// to the system, the range left committed: DiscardVirtualMemory, which takes
// the pages out of the process's working set at once; where it refuses,
// VirtualAlloc with MEM_RESET. What each did is counted (mips::given_up).
void give_up(const std::vector<std::pair<usize, usize>>& pages) {
  if (pages.empty()) return;
  u64 discarded = 0, reset = 0, refused = 0;
  for (const auto& [a, b] : pages) {
    const usize len = b - a;
    if (DiscardVirtualMemory(reinterpret_cast<void*>(a), len) == ERROR_SUCCESS) {
      discarded += len;
      continue;
    }
    // The protection is ignored for a reset.
    if (VirtualAlloc(reinterpret_cast<void*>(a), len, MEM_RESET, PAGE_NOACCESS) != nullptr)
      reset += len;
    else
      refused += len;
  }
  mips::given_up(discarded, reset, refused);
}

}  // namespace

void set_streamed_hooks(const StreamedHooks& hooks) noexcept { g_hooks = hooks; }
const StreamedHooks& streamed_hooks() noexcept { return g_hooks; }

std::optional<usize> alias(usize at) noexcept { return g_windows.alias(at); }

void placed(Windows windows, std::span<const std::pair<usize, usize>> all) {
  note_windows(windows);
  std::vector<std::pair<usize, usize>> chunks;
  chunks.reserve(all.size());
  for (const auto& c : all)
    if (c.first != 0 && c.second != 0) chunks.push_back(c);
  // In window A, where the title's memory is.
  const std::vector<std::pair<usize, usize>> given = mips::placed_pages(chunks);
  mips::placed_arena_textures(chunks);
  for (const auto& [title, size] : chunks) {
    const usize start = windows.bound(title);
    const usize end = start + size;
    if (end < start) continue;
    (void)finals::make(finals::Class::Streamed, start, end, title, "a placement");
  }
  give_up(given);
}

void filled(Windows windows, usize memory, usize len) {
  if (memory == 0 || len == 0) return;
  note_windows(windows);
  if (g_hooks.pieces_filled != nullptr) g_hooks.pieces_filled(memory, len);
}

void released(Windows windows, usize title, usize size, Release how) {
  const usize len = size > 1 ? size : 1;
  // Textures the title placed there leave the registry.
  texevents::released(windows.bound(title), len);
  note_windows(windows);
  const usize start = windows.bound(title);
  const usize end = start + len < start ? ~usize{0} : start + len;
  finals::end(start, end, how == Release::Chunk ? finals::Ended::Released : finals::Ended::ReleasedInMap);
}

void install() {
  texevents::TexeventsHooks t = texevents::texevents_hooks();
  t.streamed_alias = [](usize at) { return alias(at).value_or(0); };
  texevents::set_texevents_hooks(t);

  mips::MipsHooks m = mips::mips_hooks();
  m.finals_in_streamed = [](usize address) { return finals::in_class(finals::Class::Streamed, address); };
  mips::set_mips_hooks(m);
}

namespace detail {
void reset() noexcept {
  g_windows.clear();
}
}  // namespace detail

}  // namespace larp::gpu::streamed
