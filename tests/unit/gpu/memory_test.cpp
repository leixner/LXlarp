// Title memory by address (memory.rs): the Rust's orphan rule, and the
// directory over plain memory: the copies around the addresses a dispatch
// names (root views, constant pairs, 256-byte units, the next 4 MiB) numbered
// and every whole page of theirs filled with number and offset; a heap's run
// of views shown once per handing; a list's refreshes and declared writes once
// per copy; the faults shaders noted taken at the next frame; refused memory
// left empty; idle copies counted.
#include <windows.h>

#include <map>
#include <set>
#include <vector>

#include "check.h"
#include "larp/gpu/memory.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace mm = larp::gpu::memory;
namespace sh = larp::gpu::shadow;

TEST(gpu_memory_a_numbered_copy_another_holder_has_keeps_its_number) {
  for (const usize holders : {usize{2}, usize{3}, usize{64}}) {
    CHK(!mm::detail::orphaned(holders, 0, 0));
    CHK(!mm::detail::orphaned(holders, 0, mm::kIdleFrames));
    CHK(!mm::detail::orphaned(holders, 0, u64{0xFFFF'FFFF}));
  }
}

TEST(gpu_memory_a_numbered_copy_only_the_table_holds_goes_once_idle) {
  constexpr u64 used = 100;
  for (u64 now = used; now < used + mm::kIdleFrames; ++now) CHK(!mm::detail::orphaned(1, used, now));
  CHK(mm::detail::orphaned(1, used, used + mm::kIdleFrames));
  CHK(mm::detail::orphaned(1, used, used + 10 * mm::kIdleFrames));
  CHK(!mm::detail::orphaned(1, used, used - 1));
}

namespace {

constexpr u64 kA = 0x1'0000'0000;   // a 4 MiB window's copy
constexpr u64 kB = 0x12'3400'0000;  // a buffer's copy, 1 MiB (the directory covers 2^37 bytes)
constexpr u64 kRefused = 0x5'0000'0000;

u64 g_frame = 10;
std::vector<sh::ShadowRef> g_copies;
std::set<usize> g_seen;
std::vector<std::pair<u32, u64>> g_views;  // slot, length (0: null)
std::vector<u64> g_refreshed, g_written;
int g_dynamic = 0;

sh::ShadowRef copy_at(u64 start, u64 len) {
  auto s = std::make_shared<sh::Shadow>();
  s->start = start;
  s->len = len;
  return s;
}

std::optional<mm::Mapped> mapped(u64 bytes) {
  auto* data = static_cast<u32*>(VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
  return mm::Mapped{nullptr, data, reinterpret_cast<u64>(data)};
}

void hooks() {
  mm::MemoryHooks h;
  h.shared_buffer = mapped;
  h.title_memory = [](u64 start, u64) { return start < kRefused || start >= kRefused + mm::kCell; };
  h.find = [](u64 address, u64) -> sh::ShadowRef {
    for (const auto& c : g_copies)
      if (c->offset_in(address)) return c;
    return nullptr;
  };
  h.heap_dynamic = [](const void*, u32 count) -> std::optional<u32> {
    ++g_dynamic;
    return count == mm::kCopies + 1 ? std::optional<u32>(100) : std::nullopt;
  };
  h.null_raw_uav_at = [](const void*, u32 slot) { g_views.emplace_back(slot, 0); };
  h.raw_uav_at = [](const void*, u32 slot, const sh::HostRef&, u64, u64 len) { g_views.emplace_back(slot, len); };
  h.first_use = [](void*, usize key) { return g_seen.insert(key).second; };
  h.refresh = [](void*, const sh::ShadowRef& c, u64, u64) { g_refreshed.push_back(c->start); };
  h.gpu_writes = [](void*, const sh::ShadowRef& c, u64, u64) { g_written.push_back(c->start); };
  h.frame = [] { return g_frame; };
  mm::set_memory_hooks(h);
}

}  // namespace

TEST(gpu_memory_the_directory_numbers_the_copies_a_dispatch_names) {
  mm::detail::reset_for_test();
  hooks();
  g_copies = {copy_at(kA, mm::kCell), copy_at(kA + mm::kCell, mm::kCell), copy_at(kB, 0x10'0000)};
  g_seen.clear();
  g_views.clear();
  g_refreshed.clear();
  g_written.clear();
  int list = 0, heap = 0;
  // A root view inside A: A numbered (1), every whole page of it filled, and
  // the next 4 MiB's copy too (2).
  const std::vector<u64> addresses = {kA + 0x1234};
  const auto r = mm::ready(&list, &heap, addresses, {}, true);
  REQUIRE(r.has_value());
  CHK(r->base == 100 && r->directory != 0 && r->faults != 0 && g_dynamic == 1);
  CHK(mm::detail::entry(kA / mm::kPage) == std::pair<u32, u32>{1, 0});
  CHK(mm::detail::entry(kA / mm::kPage + 5) == std::pair<u32, u32>{1, 5 * 0x1'0000});
  CHK(mm::detail::entry((kA + mm::kCell) / mm::kPage) == std::pair<u32, u32>{2, 0});
  CHK(mm::detail::numbered(1) == std::pair{kA, mm::kCell});
  CHK(mm::detail::entry(kB / mm::kPage).first == 0);
  // The heap's run: the null view at its base, a view of each copy.
  CHK(g_views == std::vector<std::pair<u32, u64>>{{100, 0}, {101, mm::kCell}, {102, mm::kCell}});
  // The list brought both up to date and declared them written, once.
  CHK(g_refreshed == std::vector<u64>{kA, kA + mm::kCell} && g_written == g_refreshed);
  CHK(mm::ready(&list, &heap, addresses, {}, true).has_value());
  CHK(g_refreshed.size() == 2 && g_written.size() == 2 && g_views.size() == 3);

  // Root constants: a pair (low, high 0x12) and a 256-byte unit address name B.
  const std::vector<u32> pair = {static_cast<u32>(kB & 0xFFFF'FFFF) + 0x40, static_cast<u32>(kB >> 32)};
  CHK(mm::ready(&list, &heap, {}, pair, false).has_value());
  CHK(mm::detail::entry(kB / mm::kPage).first == 3 && mm::detail::entry(kB / mm::kPage + 15).first == 3);
  // A new handing: the run shows the new copy only.
  CHK(g_views.back() == std::pair<u32, u64>{103, 0x10'0000});
  // Without stores the list declares nothing written; B is refreshed.
  CHK(g_refreshed.back() == kB && g_written.size() == 2);

  // Memory not the title's: left empty, refused for the frame.
  const std::vector<u64> refused = {kRefused + 0x100};
  CHK(mm::ready(&list, &heap, refused, {}, false).has_value());
  CHK(mm::detail::entry(kRefused / mm::kPage).first == 0);

  // A page shaders found empty: noted in the faults, taken at the next frame.
  g_copies.push_back(copy_at(0x7'0000'0000, 0x2'0000));
  u32* const faults = mm::detail::faults();
  REQUIRE(faults != nullptr);
  faults[1] = static_cast<u32>(0x7'0000'0000 / mm::kPage);
  CHK(mm::ready(&list, &heap, {}, {}, false).has_value());
  CHK(mm::detail::entry(0x7'0000'0000 / mm::kPage).first == 0);  // same frame: not yet
  ++g_frame;
  CHK(mm::ready(&list, &heap, {}, {}, false).has_value());
  CHK(mm::detail::entry(0x7'0000'0000 / mm::kPage).first == 4 && faults[1] == 0);

  // Idle: named by none for kIdleFrames frames.
  const auto before = mm::held();
  CHK(before[0] == 4 && before[1] == 2 * mm::kCell + 0x10'0000 + 0x2'0000 && before[2] == 0);
  g_frame += mm::kIdleFrames + 1;
  const auto idle = mm::held();
  CHK(idle[2] == 4 && idle[3] == idle[1]);

  // A heap that is gone gets a new run.
  mm::forget_heap(&heap);
  CHK(mm::ready(&list, &heap, {}, {}, false).has_value() && g_dynamic == 2);
  mm::detail::reset_for_test();
  g_copies.clear();
}
