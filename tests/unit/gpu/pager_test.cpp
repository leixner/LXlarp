// pager.rs: its own tests (the automatic budget, resting blocks, the
// refusals' line), and the allocator on an arena reserved here, with a
// stand-in for the title's lock and counters.
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <cstring>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/cardmem.h"
#include "larp/gpu/mips.h"
#include "larp/gpu/pager.h"
#include "larp/gpu/resource.h"

using namespace larp;
namespace pg = larp::gpu::pager;
namespace pd = larp::gpu::pager::detail;
using pd::Refused;

namespace {

constexpr u64 kMib = u64{1} << 20;
constexpr u64 kPage = pg::kPage;

// What the title keeps for its pager.
struct FakeTitle {
  int lock = 0;
  int locks = 0;
  u64 used = 0;
  u64 budget = 0;
  u64 peak = 0;
  u8 starved = 0;
  u64 categories[10] = {};
};
FakeTitle g_title;

void __stdcall take_lock(usize lock) {
  ++*reinterpret_cast<int*>(lock);
  ++g_title.locks;
}
void __stdcall give_lock(usize lock) { --*reinterpret_cast<int*>(lock); }

pg::Title where() {
  pg::Title t;
  t.lock = reinterpret_cast<usize>(&g_title.lock);
  t.lock_fn = reinterpret_cast<usize>(&take_lock);
  t.unlock_fn = reinterpret_cast<usize>(&give_lock);
  t.used = reinterpret_cast<usize>(&g_title.used);
  t.budget = reinterpret_cast<usize>(&g_title.budget);
  t.starved = reinterpret_cast<usize>(&g_title.starved);
  t.peak = reinterpret_cast<usize>(&g_title.peak);
  t.categories = reinterpret_cast<usize>(&g_title.categories[0]);
  return t;
}

// The range a storage read still writes.
usize g_busy[2] = {0, 0};
bool in_flight(usize at, usize len) { return at < g_busy[1] && g_busy[0] < at + len; }

std::vector<std::pair<usize, usize>> g_released;

// A resource map: `virtuals` then `physicals` chunks of `sizes`.
struct Map {
  u8 bytes[16 + 24 * 6] = {};
  Map(u8 virtuals, u8 physicals, std::initializer_list<u64> sizes) {
    bytes[0] = virtuals;
    bytes[1] = physicals;
    usize i = 0;
    for (const u64 s : sizes) std::memcpy(bytes + 16 + 24 * i++ + 16, &s, 8);
  }
  [[nodiscard]] usize at(usize i) const {
    u64 v;
    std::memcpy(&v, bytes + 16 + 24 * i + 8, 8);
    return static_cast<usize>(v);
  }
  [[nodiscard]] usize base() const {
    u64 v;
    std::memcpy(&v, bytes + 8, 8);
    return static_cast<usize>(v);
  }
  void keep(u16 slots) { std::memcpy(bytes + 2, &slots, 2); }
};

bool committed(usize at) {
  MEMORY_BASIC_INFORMATION info{};
  return VirtualQuery(reinterpret_cast<void*>(at), &info, sizeof info) != 0 && info.State == MEM_COMMIT;
}

// An arena of `pages` pages (and half a page more, which is not the
// allocator's), the title's budget `budget`.
struct Arena {
  usize base = 0;
  usize len = 0;
  gpu::pager::PagerHooks before;
  Arena(u32 pages, u64 budget, std::optional<u64> asked = std::nullopt) {
    before = pg::pager_hooks();
    pd::reset();
    g_title = {};
    g_title.budget = budget;
    g_busy[0] = g_busy[1] = 0;
    g_released.clear();
    len = pages * kPage + 0x8000;
    base = reinterpret_cast<usize>(VirtualAlloc(nullptr, len, MEM_RESERVE, PAGE_NOACCESS));
    pg::PagerHooks hooks;
    hooks.pieces_released = [](usize address, usize bytes) { g_released.emplace_back(address, bytes); };
    pg::set_pager_hooks(hooks);
    pg::install(where(), in_flight, asked);
    if (base != 0) pg::open(base, len);
  }
  ~Arena() {
    if (base != 0) VirtualFree(reinterpret_cast<void*>(base), 0, MEM_RELEASE);
    pd::reset();
    pg::set_pager_hooks(before);
  }
};

}  // namespace

TEST(gpu_pager_size_policy_does_not_mask_real_pressure) {
  CHECK(!pd::blocks_prefetch(true, 9, 8, true));
  CHECK(pd::blocks_prefetch(true, 8, 8, true));
  CHECK(pd::blocks_prefetch(false, 9, 8, true));
  CHECK(pd::blocks_prefetch(true, 9, 8, false));
  CHECK(pd::prefetch_frames(8, 133 * kMib, 100 * kMib, 64 * kMib, 0) == 0);
}

TEST(gpu_pager_near_bands_use_base_headroom_and_stop_on_pressure) {
  pd::NearPrefetch gate;
  const auto step = [&](u64 free, u64 spare, u64 refused = 0) {
    return gate.update(false, (100 - free) * kMib, 100 * kMib, spare * kMib, refused);
  };
  for (int i = 0; i < 3; ++i) CHECK(step(32, 96) == 0);
  CHECK(step(32, 96) == 6);
  for (u32 i = 6; i > 0; --i) CHECK(step(16, 80) == i - 1);
  CHECK(step(16, 80) == 0);
  CHECK(gate.update(true, 0, 100 * kMib, 512 * kMib, 0) == 7);
  CHECK(step(31, 96) == 6);
  CHECK(step(8, 64) == 5);
  CHECK(step(32, 96, 1) == 0);
  gate.step = 4;
  CHECK(step(7, 96) == 0);
  gate.step = 6;
  CHECK(step(32, 63) == 0);
  CHECK(gate.update(false, 0, 0, 100 * kMib, 0) == 0);
}

TEST(gpu_pager_prefetch_distinct_resume_margin) {
  CHECK(pd::prefetch_frames(7, 117 * kMib, 100 * kMib, 64 * kMib, 0, true) == 0);
  CHECK(pd::prefetch_frames(7, 116 * kMib, 100 * kMib, 64 * kMib, 0, true) == 8);
  CHECK(pd::prefetch_frames(8, 132 * kMib, 100 * kMib, 64 * kMib, 0, true) == 8);
  CHECK(pd::prefetch_frames(8, 133 * kMib, 100 * kMib, 64 * kMib, 0, true) == 0);
  CHECK(pd::prefetch_frames(8, 100 * kMib, 100 * kMib, 64 * kMib, 1, true) == 0);
}

TEST(gpu_pager_prefetch_hysteresis) {
  constexpr u64 m = 1u << 20;
  CHECK(pd::prefetch_frames(6, 100*m, 100*m, 64*m, 0) == 7);
  CHECK(pd::prefetch_frames(7, 132*m, 100*m, 64*m, 0) == 8);
  CHECK(pd::prefetch_frames(8, 132*m, 100*m, 64*m, 0) == 8);
  CHECK(pd::prefetch_frames(8, 132*m+1, 100*m, 64*m, 0) == 0);
  CHECK(pd::prefetch_frames(8, 90*m, 100*m, 31*m, 0) == 0);
  CHECK(pd::prefetch_frames(8, 90*m, 100*m, 64*m, 1) == 0);
  CHECK(pd::prefetch_frames(8, 0, 0, 64*m, 0) == 0);
}

TEST(gpu_pager_auto_stream_budget_only_lowers_small_cards_without_an_asked_budget) {
  constexpr u64 kGib = u64{1} << 30;
  // An asked-for budget always stands, whatever the card.
  CHECK(pd::auto_stream_budget(2000 * kMib, 8 * kGib, 8 * kGib) == 2000 * kMib);
  CHECK(pd::auto_stream_budget(2000 * kMib, 16 * kGib, 16 * kGib) == 2000 * kMib);
  // No ask: a third of the smaller of the process's budget and the adapter's
  // memory, where that memory is under 10 GiB, at least 2400 MiB (upstream #5690).
  CHECK(pd::auto_stream_budget(0, 8 * kGib, 8 * kGib) == ((8 * kGib / 3) & ~u64{0xFFFF}));
  CHECK(pd::auto_stream_budget(0, 6 * kGib, 8 * kGib) == pd::kAutoFloor);
  CHECK(pd::auto_stream_budget(0, 5226 * kMib, 6 * kGib) == pd::kAutoFloor);
  CHECK(pd::auto_stream_budget(1500 * kMib, 5226 * kMib, 6 * kGib) == 1500 * kMib);
  static_assert((pd::kAutoFloor & 0xFFFF) == 0);  // Not a CHECK: a constant condition is C4127 on MSVC 19.44.
  // A larger adapter whose process budget is under the gate is no small card.
  CHECK(pd::auto_stream_budget(0, 8 * kGib, 16 * kGib) == 0);
  CHECK(pd::auto_stream_budget(0, 4 * kGib, 16 * kGib) == 0);
  CHECK(pd::auto_stream_budget(0, 10 * kGib, 10 * kGib) == 0);
  CHECK(pd::auto_stream_budget(0, 16 * kGib, 16 * kGib) == 0);
  CHECK(pd::auto_stream_budget(0, 0, 0) == 0);
  CHECK(pd::auto_stream_budget(0, 8 * kGib, 0) == 0);
}

TEST(gpu_pager_settling_resting_entries_reuses_capacity_while_reads_remain_in_flight) {
  std::vector<pd::Resting> resting;
  resting.reserve(8);
  for (const u32 page : {1u, 2u, 3u, 4u}) resting.emplace_back(page, usize{0}, 1u);
  const usize capacity = resting.capacity();
  std::vector<u32> released;
  pd::settle_resting(
      resting, [](u32 page, usize) { return page % 2 == 0; }, [&](u32 page, usize, u32) { released.push_back(page); });
  std::sort(released.begin(), released.end());
  CHECK((released == std::vector<u32>{1, 3}));
  CHECK(resting.size() == 2);
  for (const auto& r : resting) CHECK(std::get<0>(r) % 2 == 0);
  CHECK(resting.capacity() == capacity);
  int gone = 0;
  for (int i = 0; i < 32; ++i) {
    pd::settle_resting(
        resting, [](u32, usize) { return true; }, [&](u32, usize, u32) { ++gone; });
    CHECK(resting.capacity() == capacity);
  }
  CHECK(gone == 0);
}

TEST(gpu_pager_refusals_are_said_at_once_then_at_most_once_a_period) {
  using std::chrono::milliseconds;
  using std::chrono::seconds;
  const auto t0 = pd::Refusals::Clock::now();
  const auto every = pd::kRefusalsEvery;
  {
    // Quiet until a hand-out is refused.
    pd::Refusals r;
    CHECK(!r.note(t0, Refused{}));
    CHECK(!r.note(t0 + seconds(600), Refused{}));
  }
  {
    pd::Refusals r;
    const auto first = r.note(t0, Refused{3, 3 << 20, 1, 64 << 10});
    REQUIRE(first.has_value());
    CHECK((first->first == Refused{3, 3 << 20, 1, 64 << 10}) && !first->second);
    // Within the period: counted and summed, not said.
    CHECK(!r.note(t0 + seconds(1), Refused{5, 5 << 20, 0, 0}));
    CHECK(!r.note(t0 + every - milliseconds(1), Refused{2, 8 << 10, 4, 4 << 20}));
    // At the period: the sums since the last line, and the time since it.
    const auto second = r.note(t0 + every, Refused{});
    REQUIRE(second.has_value());
    CHECK((second->first == Refused{7, (5 << 20) + (8 << 10), 4, 4 << 20}) && second->second == every);
    // Counts and bytes start again from zero.
    CHECK(!r.note(t0 + 3 * every, Refused{}));
    const auto third = r.note(t0 + 3 * every, Refused{0, 0, 2, 128 << 10});
    REQUIRE(third.has_value());
    CHECK((third->first == Refused{0, 0, 2, 128 << 10}) && third->second == 2 * every);
  }
  {
    // The lock is taken only with refusals new or held.
    CHECK(!pd::must_note(Refused{}, false));
    CHECK(pd::must_note(Refused{}, true));
    CHECK(pd::must_note(Refused{0, 0, 1, 0}, false));
    CHECK(pd::must_note(Refused{0, 64 << 10, 0, 0}, false));
    pd::Refusals r;
    CHECK(!r.held());
    CHECK(r.note(t0, Refused{1, 1, 0, 0}).has_value());
    CHECK(!r.held());
    CHECK(!r.note(t0, Refused{0, 0, 1, 1}));
    CHECK(r.held());
    CHECK(r.note(t0 + every, Refused{}).has_value());
    CHECK(!r.held());
  }
  {
    // The sums saturate.
    pd::Refusals r;
    CHECK(r.note(t0, Refused{1, 1, 0, 0}).has_value());
    CHECK(!r.note(t0, Refused{1, ~u64{0}, 0, 0}));
    const auto said = r.note(t0 + every, Refused{});
    REQUIRE(said.has_value());
    CHECK((said->first == Refused{1, ~u64{0}, 0, 0}) && said->second == every);
  }
}

TEST(gpu_pager_refusals_line_says_the_bytes_refused_per_reason) {
  const std::string line = pd::refusals_line(Refused{12, 48 << 20, 3, 1'258'291}, pd::kRefusalsEvery, u64{1998} << 20,
                                             u64{2000} << 20, pd::budget_from(pd::kBudgetAuto));
  CHECK(line ==
        "streamed memory: 12 refusals of 48.0 MB in all for the title's budget and 3 of 1.2 MB for room in the arena in "
        "the last 60 s (in use 1998.0 MB of a 2000.0 MB budget, automatic for this card's memory); while refused, the "
        "title may show lower-detail or missing streamed models and textures");
  const std::string first =
      pd::refusals_line(Refused{1, 64 << 10, 0, 0}, std::nullopt, 0, 0, pd::budget_from(pd::kBudgetTitles));
  CHECK(first.find("1 refusal of 0.1 MB in all for the title's budget and 0 of 0.0 MB for room in the arena since the "
                   "start (in use 0.0 MB of a 0.0 MB budget, the title's own)") != std::string::npos);
  CHECK(pd::budget_from(pd::kBudgetAsked) == "asked for at launch");
}

TEST(gpu_pager_shapes) {
  CHECK((pd::longest_free(0) == std::pair<u32, u32>{0, 16}));
  CHECK((pd::longest_free(0xFFFF) == std::pair<u32, u32>{0, 0}));
  CHECK((pd::longest_free(0b0000'1111'0000'0011) == std::pair<u32, u32>{2, 6}));
  CHECK((pd::longest_free(0b0000'0000'1000'0000) == std::pair<u32, u32>{8, 8}));
  CHECK(pd::first_fit(0, 16) == 0u && !pd::first_fit(1, 16));
  CHECK(pd::first_fit(0b0000'1111'0000'0011, 4) == 2u && pd::first_fit(0b0000'1111'0000'0011, 7) == std::nullopt);
  CHECK(pd::first_fit(0x7FFF, 1) == 15u);
  CHECK(pd::order_for(0) == 0 && pd::order_for(1) == 0 && pd::order_for(kPage) == 0 && pd::order_for(kPage + 1) == 1);
  CHECK(pd::order_for(3 * kPage) == 2 && pd::order_for(4 * kPage) == 2 && pd::order_for(5 * kPage) == 3);
  CHECK(pd::round64k(0) == 0 && pd::round64k(1) == kPage && pd::round64k(kPage) == kPage && pd::round64k(~u64{0}) == 0);
  CHECK(pd::slots_for(0) == 1 && pd::slots_for(1) == 1 && pd::slots_for(4096) == 1 && pd::slots_for(4097) == 2);
  CHECK(pd::slots_for(61441) == 16 && pd::slots_for(1 << 20) == 16);
  // The buddy allocator: the lowest free block that fits, joined again when given back.
  pd::Buddy b(11);
  CHECK(b.take(3) == 0u && b.take(0) == 8u && b.take(1) == std::nullopt && b.take(0) == 9u && b.take(0) == 10u);
  CHECK(b.take(0) == std::nullopt);
  b.give(8, 0);
  b.give(9, 0);
  CHECK(b.take(1) == 8u);
  b.give(0, 3);
  CHECK(b.take(0) == 0u && b.take(0) == 1u && b.take(1) == 2u && b.take(2) == 4u);
  b.give(1, 0);
  b.give(4, 2);
  b.give(0, 0);
  b.give(2, 1);
  CHECK(b.take(3) == 0u);
}

TEST(gpu_pager_hands_out_blocks_and_slots_of_its_arena) {
  CHECK(!pg::in_arena(0x10000, 1) && !pg::meets_window(0x10000, 1));
  Arena a(64, 32 * kPage);
  REQUIRE(a.base != 0);
  CHECK(pg::in_arena(a.base, 64 * kPage) && !pg::in_arena(a.base, 64 * kPage + 1) && !pg::in_arena(a.base - 1, 2));
  CHECK(!pg::in_arena(a.base + 1, ~usize{0}));
  // The windows are the reservation's whole length.
  CHECK(pg::meets_window(a.base + 64 * kPage, 0) && !pg::meets_window(a.base + a.len, 1) && pg::meets_window(a.base - 1, 2));
  CHECK(!pg::meets_window(a.base - 1, 1));

  // Two CPU chunks (a block of 3 pages in one of 4, 5 slots) and two GPU
  // chunks (a page, a slot): the CPU's and the GPU's slots in pages apart.
  Map m(2, 2, {3 * kPage, 5 * 4096 - 1, 61442, 100});
  CHECK(pg::alloc_map(m.bytes));
  CHECK(g_title.lock == 0 && g_title.locks == 1);
  CHECK(m.at(0) == a.base && m.base() == a.base);
  CHECK(m.at(1) == a.base + 4 * kPage && m.at(2) == a.base + 5 * kPage && m.at(3) == a.base + 6 * kPage);
  // Committed: the chunk's pages, not the rest of its block.
  CHECK(committed(a.base) && committed(a.base + 3 * kPage - 1) && !committed(a.base + 3 * kPage));
  CHECK(committed(m.at(1)) && committed(m.at(2)) && committed(m.at(3)) && !committed(a.base + 7 * kPage));
  CHECK(pd::committed_bytes() == 6 * kPage);
  // The title's count: the blocks' 64 KiB and a page for each small page.
  CHECK(g_title.used == 3 * kPage + kPage + kPage + kPage && g_title.peak == g_title.used && g_title.starved == 0);
  CHECK(pd::counted_resting().first == 6 * kPage);
  // More slots of each class come from the pages there are, first fit.
  Map n(1, 1, {4096, 16 * 4096 - 4095});
  CHECK(pg::alloc_map(n.bytes));
  CHECK(n.at(0) == a.base + 4 * kPage + 5 * 4096);
  // 16 slots take a page of their own.
  CHECK(n.at(1) == a.base + 7 * kPage);
  CHECK(g_title.used == 7 * kPage);
  // An empty map: its base is whatever its first chunk's place holds.
  Map none(0, 0, {});
  const u64 mark = 0x1234;
  std::memcpy(none.bytes + 24, &mark, 8);
  CHECK(pg::alloc_map(none.bytes) && none.base() == 0x1234);

  // Given back: the pieces of the buffers there are released, the pages decommitted.
  g_released.clear();
  pg::free_map(m.bytes);
  CHECK((g_released == std::vector<std::pair<usize, usize>>{
                           {a.base, 4 * kPage}, {a.base + 4 * kPage, 5 * 4096}, {a.base + 5 * kPage, kPage}, {a.base + 6 * kPage, 4096}}));
  CHECK(!committed(a.base) && committed(a.base + 4 * kPage) && !committed(a.base + 5 * kPage) && !committed(a.base + 6 * kPage));
  CHECK(g_title.used == 2 * kPage);
  pg::free_map(n.bytes);
  CHECK(g_title.used == 0 && pd::committed_bytes() == 0 && pd::counted_resting().first == 0);
  CHECK(g_title.peak == 7 * kPage);
  CHECK(pd::breaches() == 0);
  const auto c = pd::take_counts();
  CHECK(c[pd::kBlocksCpu] == 1 && c[pd::kBlocksGpu] == 1 && c[pd::kSlotsCpu] == 2 && c[pd::kSlotsGpu] == 2);
  CHECK(c[pd::kFreedCpu] == 1 && c[pd::kFreedGpu] == 1 && c[pd::kFreedSlotsCpu] == 2 && c[pd::kFreedSlotsGpu] == 2);
  CHECK(c[pd::kSmallPages] == 3 && c[pd::kSmallEmptied] == 3 && c[pd::kCommits] == 5 && c[pd::kDecommits] == 5);
  // The whole arena is free again: a block of all of it fits.
  Map all(1, 0, {64 * kPage});
  g_title.budget = 64 * kPage;
  CHECK(pg::alloc_map(all.bytes) && all.at(0) == a.base);
  pg::free_map(all.bytes);
}

TEST(gpu_pager_refuses_past_the_budget_and_undoes_a_map_with_no_room) {
  Arena a(8, 6 * kPage);
  REQUIRE(a.base != 0);
  // The estimate does not fit: refused, the title starved.
  Map big(1, 0, {7 * kPage});
  CHECK(!pg::alloc_map(big.bytes));
  CHECK(g_title.starved == 1 && g_title.used == 0);
  auto c = pd::take_counts();
  CHECK(c[pd::kRefusedBudget] == 1 && c[pd::kRefusedBudgetBytes] == 7 * kPage);
  // It fits the budget but not the arena: 4 pages, then 4 more that are not
  // free in one block after a small page took one. All goes back.
  Map m(2, 1, {100, 4 * kPage, 2 * kPage});
  g_title.budget = 16 * kPage;
  Map hold(1, 0, {4 * kPage});
  CHECK(pg::alloc_map(hold.bytes) && hold.at(0) == a.base);
  CHECK(!pg::alloc_map(m.bytes));
  c = pd::take_counts();
  CHECK(c[pd::kRefusedRoom] == 1 && c[pd::kRefusedRoomBytes] == 4 * kPage && c[pd::kRefusedMaps] == 1);
  CHECK(g_title.used == 4 * kPage && pd::counted_resting().first == 4 * kPage && pd::committed_bytes() == 4 * kPage);
  // A new small page is refused where the use stands at the budget.
  g_title.budget = g_title.used;
  Map slot(1, 0, {0});
  CHECK(!pg::alloc_map(slot.bytes));
  c = pd::take_counts();
  CHECK(c[pd::kRefusedBudget] == 1 && c[pd::kRefusedBudgetBytes] == 4096);
  // The refusals are said by the frame's line (its counts were taken above:
  // nothing to say, nothing held).
  pg::line(1.0);
  CHECK(pd::breaches() == 0);
  pg::free_map(hold.bytes);
}

TEST(gpu_pager_trims_a_chunk_to_its_first_slots_and_says_what_does_not_match) {
  Arena a(16, 16 * kPage);
  REQUIRE(a.base != 0);
  // A one-page block trimmed to 5 slots: a small page with those handed out.
  Map m(1, 0, {kPage});
  CHECK(pg::alloc_map(m.bytes) && m.at(0) == a.base);
  m.keep(5);
  g_released.clear();
  pg::free_map(m.bytes);
  CHECK((g_released == std::vector<std::pair<usize, usize>>{{a.base + 5 * 4096, 11 * 4096}}));
  CHECK(g_title.used == kPage && committed(a.base) && pd::breaches() == 0);
  auto c = pd::take_counts();
  CHECK(c[pd::kTrims] == 1 && c[pd::kMadeSmall] == 1 && c[pd::kFreedCpu] == 0);
  // The page's other slots are handed out again, to the CPU's chunks only.
  Map cpu(1, 1, {11 * 4096, 4096});
  CHECK(pg::alloc_map(cpu.bytes));
  CHECK(cpu.at(0) == a.base + 5 * 4096 && cpu.at(1) == a.base + kPage);
  // The kept slots go back as a small chunk's.
  Map kept(1, 0, {5 * 4096});
  u64 at = a.base;
  std::memcpy(kept.bytes + 16 + 8, &at, 8);
  pg::free_map(kept.bytes);
  pg::free_map(cpu.bytes);
  CHECK(g_title.used == 0 && pd::committed_bytes() == 0 && pd::breaches() == 0);

  // What does not match is refused and counted: a release of what is not
  // handed out, of the other processor's block, of slots twice, a trim of a
  // block of several pages.
  pg::free_map(kept.bytes);
  CHECK(pd::breaches() == 1);
  Map block(0, 1, {2 * kPage});
  CHECK(pg::alloc_map(block.bytes));
  Map wrong(1, 0, {2 * kPage});
  at = block.at(0);
  std::memcpy(wrong.bytes + 16 + 8, &at, 8);
  pg::free_map(wrong.bytes);
  CHECK(pd::breaches() == 2 && g_title.used == 2 * kPage);
  wrong.keep(3);
  pg::free_map(wrong.bytes);
  CHECK(pd::breaches() == 3);
  at = block.at(0) + 4096;
  Map inside(0, 1, {2 * kPage});
  std::memcpy(inside.bytes + 16 + 8, &at, 8);
  pg::free_map(inside.bytes);
  CHECK(pd::breaches() == 4);
  Map outside(1, 0, {100});
  at = a.base + 64 * kPage;
  std::memcpy(outside.bytes + 16 + 8, &at, 8);
  pg::free_map(outside.bytes);
  CHECK(pd::breaches() == 5);
  pg::free_map(block.bytes);
  CHECK(pd::breaches() == 5 && g_title.used == 0);
}

TEST(gpu_pager_a_block_a_read_still_writes_rests) {
  Arena a(8, 8 * kPage);
  REQUIRE(a.base != 0);
  Map m(1, 0, {2 * kPage});
  CHECK(pg::alloc_map(m.bytes) && m.at(0) == a.base);
  g_busy[0] = a.base + kPage;
  g_busy[1] = a.base + kPage + 1;
  pg::free_map(m.bytes);
  // The title's count leaves at the release; the pages stay committed and
  // are not handed out.
  CHECK((g_title.used == 0 && pd::counted_resting() == std::pair<u64, usize>(0, 1) && committed(a.base)));
  Map n(1, 0, {2 * kPage});
  CHECK(pg::alloc_map(n.bytes) && n.at(0) == a.base + 2 * kPage);
  // The read done: the block is free again before the next is taken.
  g_busy[0] = g_busy[1] = 0;
  Map o(1, 0, {2 * kPage});
  CHECK(pg::alloc_map(o.bytes) && o.at(0) == a.base);
  CHECK(pd::counted_resting().second == 0);
  const auto c = pd::take_counts();
  CHECK(c[pd::kRested] == 1 && c[pd::kInFlightAsks] >= 2);
  pg::free_map(n.bytes);
  pg::free_map(o.bytes);
  CHECK(pd::committed_bytes() == 0 && pd::breaches() == 0);
}

// Upstream #4097 (pager.rs small_alloc_reserve_protects_small_handouts_without_raising_large_cap): with a budget asked
// for at launch, hand-outs of 256 KiB or less may use up to 128 MiB past it, never past the title's own budget.
TEST(gpu_pager_a_small_reserve_past_a_lowered_budget_is_for_small_hand_outs_only) {
  constexpr u64 kKib = u64{1} << 10;
  const u64 lowered = 2800 * kMib;
  const u64 native = 6236 * kMib;
  CHECK(pd::budget_limit_for(64 * kKib, lowered, native) == (2800 + 128) * kMib);
  CHECK(pd::budget_limit_for(256 * kKib, lowered, native) == (2800 + 128) * kMib);
  CHECK(pd::budget_limit_for(320 * kKib, lowered, native) == lowered);
  CHECK(pd::budget_limit_for(4 * kMib, lowered, native) == lowered);
  CHECK(pd::budget_limit_for(64 * kKib, native, 0) == native);
  CHECK(pd::budget_limit_for(64 * kKib, native, native) == native);
  CHECK(pd::budget_limit_for(64 * kKib, (6236 - 32) * kMib, native) == native);
  CHECK(pd::small_reserve_native_ceiling(pd::kBudgetAsked, native, 7131 * kMib) == native);
  CHECK(pd::small_reserve_native_ceiling(pd::kBudgetAuto, native, 7131 * kMib) == 0);
  CHECK(pd::small_reserve_native_ceiling(pd::kBudgetAsked, native, 0) == 0);
  CHECK(pd::allows_handout(lowered, 64 * kKib, kPage, lowered, native));
  CHECK(pd::allows_handout(lowered, 256 * kKib, 256 * kKib, lowered, native));
  CHECK(!pd::allows_handout(lowered, 256 * kKib + 4096, kPage, lowered, native));
  CHECK(!pd::allows_handout(lowered, 256 * kKib + kPage, 256 * kKib + kPage, lowered, native));
  CHECK(!pd::allows_handout((2800 + 128) * kMib, 64 * kKib, kPage, lowered, native));
}

TEST(gpu_pager_full_pool_reuses_only_compatible_free_slots) {
  const auto saved = gpu::cardmem::cardmem_hooks();
  gpu::cardmem::CardmemHooks card;
  card.host_initialized = [] { return true; };
  card.host_video_memory = [](std::array<u64, 4>* out) {
    *out = {u64{6} << 30, u64{4} << 30, 0, 0};
    return true;
  };
  gpu::cardmem::set_cardmem_hooks(card);
  gpu::cardmem::detail::reset();
  for (const bool reuse : {false, true}) {
    Arena a(8, 0);
    REQUIRE(a.base != 0);
    pd::reset();
    pg::PagerHooks hooks;
    hooks.host_adapter_memory = [] { return u64{8} << 30; };
    pg::set_pager_hooks(hooks);
    pd::set_stream_options_for_tests(reuse, false);
    g_title.budget = 3000 * kMib;
    pg::install(where(), in_flight, std::nullopt);
    pg::open(a.base, a.len);
    pd::set_stream_options_for_tests(std::nullopt, std::nullopt);
    CHECK(g_title.budget == 2400 * kMib);
    const u64 initial = g_title.budget - kPage;
    g_title.used = initial;
    Map first(1, 0, {4096}), rest(1, 0, {15 * 4096}), other(0, 1, {4096});
    REQUIRE(pg::alloc_map(first.bytes));
    CHECK(pg::alloc_map(rest.bytes) == reuse);
    CHECK(g_title.used == g_title.budget && pd::committed_bytes() == kPage);
    if (reuse) {
      CHECK(rest.base() == first.base() + 4096 && rest.at(0) == rest.base());
      CHECK(g_title.starved == 0);
      pg::free_map(rest.bytes);
    }
    const auto before = pg::pressure_sample();
    CHECK(!pg::alloc_map(other.bytes));
    CHECK(g_title.starved == 1 && g_title.used == g_title.budget);
    const auto after = pg::pressure_sample();
    CHECK(before && after && (*after)[0] == (*before)[0] + 1);
    pg::free_map(first.bytes);
    REQUIRE(pg::alloc_map(other.bytes));
    pg::free_map(other.bytes);
    CHECK(g_title.used == initial && pd::breaches() == 0);
  }
  gpu::cardmem::set_cardmem_hooks(saved);
  gpu::cardmem::detail::reset();
}

TEST(gpu_pager_stream_experiments_leave_native_and_manual_budgets_alone) {
  for (const bool manual : {false, true}) {
    pd::set_stream_options_for_tests(true, true);
    pd::set_small_reserve_for_tests(false);
    Arena a(8, manual ? 4 * kPage : kPage, manual ? std::optional<u64>{kPage} : std::nullopt);
    pd::set_small_reserve_for_tests(std::nullopt);
    pd::set_stream_options_for_tests(std::nullopt, std::nullopt);
    REQUIRE(a.base != 0);
    Map first(1, 0, {4096}), second(1, 0, {4096});
    REQUIRE(pg::alloc_map(first.bytes));
    CHECK(!pg::alloc_map(second.bytes));
    CHECK(g_title.used == kPage && g_title.starved == 1);
    pg::free_map(first.bytes);
  }
}

TEST(gpu_pager_burst_sizes_are_disjoint_at_each_boundary) {
  constexpr u64 kib = 1024;
  for (usize i = 0; i < 6; ++i) {
    const u64 upper = (256 * kib) << i;
    CHECK(pd::map_bin(upper) == i);
    CHECK(pd::map_bin(upper + 1) == i + 1);
  }
  CHECK(pd::map_bin(0) == 0);
  CHECK(pd::map_bin(~u64{0}) == 6);
}

TEST(gpu_pager_raised_pool_requires_capacity_and_spare) {
  constexpr u64 base = 2400 * kMib, own = 3500 * kMib, process = 7200 * kMib, physical = 8192 * kMib;
  constexpr u64 reserve = 128 * kMib, spare = 400 * kMib + reserve + pd::kBurstGuard;
  CHECK(pd::raised_pool(base, own, process, physical, spare, reserve) == 2800 * kMib);
  CHECK(pd::raised_pool(base, own, process, physical, spare - 1, reserve) == base);
  CHECK(pd::raised_pool(base, own, 6000 * kMib, physical, spare, reserve) == base);
  CHECK(pd::raised_pool(base, own, process, 7000 * kMib, spare, reserve) == base);
  CHECK(pd::raised_pool(base, 2700 * kMib, process, physical, spare, reserve) == base);
  CHECK(pd::raised_pool(0, own, process, physical, spare, reserve) == 0);
}

TEST(gpu_pager_partial_reserve_is_a_total_limit_across_requests) {
  const auto saved = gpu::cardmem::cardmem_hooks();
  gpu::cardmem::CardmemHooks card;
  card.host_initialized = [] { return true; };
  card.host_video_memory = [](std::array<u64, 4>* out) {
    *out = {u64{7} << 30, u64{4} << 30, 0, 0};
    return true;
  };
  gpu::cardmem::set_cardmem_hooks(card);
  gpu::cardmem::detail::reset();
  Arena a(256, 0);
  REQUIRE(a.base != 0);
  pd::reset();
  pg::PagerHooks hooks;
  hooks.host_adapter_memory = [] { return u64{8} << 30; };
  pg::set_pager_hooks(hooks);
  pd::set_stream_options_for_tests(false, true, {true, true, true, true});
  const u64 base = 2800 * kMib;
  g_title.budget = 3000 * kMib;
  pg::install(where(), in_flight, std::nullopt);
  pg::open(a.base, a.len);
  pd::set_stream_options_for_tests(std::nullopt, std::nullopt);
  CHECK(g_title.budget == base);
  constexpr u64 cap = 128 * kMib, guard = pd::kBurstGuard;
  CHECK(pd::burst_allowance(0, cap, true) == 0);
  CHECK(pd::burst_allowance(guard + kPage - 1, cap, true) == 0);
  CHECK(pd::burst_allowance(guard + 3 * kPage - 1, cap, true) == 2 * kPage);
  CHECK(pd::burst_allowance(guard + cap - 1, cap, false) == 0);
  CHECK(pd::burst_allowance(guard + cap, cap, false) == cap);
  CHECK(pd::burst_allowance(~u64{0}, cap, true) == cap);
  g_title.used = base;
  pg::stream_headroom(guard + 8 * kMib + kPage - 1);
  Map first(1, 0, {8 * kMib}), more(1, 0, {kPage});
  const bool ok = pg::alloc_map(first.bytes);
  CHECK(ok && g_title.used == base + 8 * kMib);
  CHECK(!pg::alloc_map(more.bytes));
  pg::stream_headroom(0);
  CHECK(!pg::alloc_map(more.bytes));
  if (ok) pg::free_map(first.bytes);
  CHECK(g_title.used == base && pd::breaches() == 0);
  gpu::cardmem::set_cardmem_hooks(saved);
  gpu::cardmem::detail::reset();
}

TEST(gpu_pager_expanded_streaming_preserves_charge_and_headroom_limits) {
  const auto saved = gpu::cardmem::cardmem_hooks();
  gpu::cardmem::CardmemHooks card;
  card.host_initialized = [] { return true; };
  card.host_video_memory = [](std::array<u64, 4>* out) {
    *out = {u64{7} << 30, u64{4} << 30, 0, 0};
    return true;
  };
  gpu::cardmem::set_cardmem_hooks(card);
  gpu::cardmem::detail::reset();
  Arena a(256, 0);
  REQUIRE(a.base != 0);
  pd::reset();
  pg::PagerHooks hooks;
  hooks.host_adapter_memory = [] { return u64{8} << 30; };
  pg::set_pager_hooks(hooks);
  pd::set_stream_options_for_tests(false, true, {true, true, true});
  const u64 base = 2800 * kMib;
  g_title.budget = 3000 * kMib;
  pg::install(where(), in_flight, std::nullopt);
  pg::open(a.base, a.len);
  pd::set_stream_options_for_tests(std::nullopt, std::nullopt);
  CHECK(g_title.budget == base);
  g_title.used = base;
  constexpr u64 reserve = 128 * kMib;
  Map over(1, 0, {8 * kMib + 1}), exact(1, 0, {8 * kMib}), page(1, 0, {kPage});
  pg::stream_headroom(reserve + pd::kBurstGuard - 1);
  CHECK(!pg::alloc_map(exact.bytes));
  pg::stream_headroom(reserve + pd::kBurstGuard);
  CHECK(!pg::alloc_map(over.bytes));
  g_title.used += 120 * kMib;
  const bool admitted = pg::alloc_map(exact.bytes);
  CHECK(admitted && g_title.used == base + reserve);
  CHECK(!pg::alloc_map(page.bytes));
  if (admitted) pg::free_map(exact.bytes);
  CHECK(g_title.used == base + 120 * kMib && pd::breaches() == 0);
  pd::MapSizes sizes;
  CHECK(pd::take_counts(&sizes)[pd::kRefusedBudget] == 3);
  CHECK(sizes.refused[6] == 1 && sizes.burst[5] == 1);
  gpu::cardmem::set_cardmem_hooks(saved);
  gpu::cardmem::detail::reset();
}

TEST(gpu_pager_automatic_burst_admits_two_mib_and_caps_total_charge) {
  const auto saved = gpu::cardmem::cardmem_hooks();
  gpu::cardmem::CardmemHooks card;
  card.host_initialized = [] { return true; };
  card.host_video_memory = [](std::array<u64, 4>* out) {
    *out = {u64{6} << 30, u64{4} << 30, 0, 0};
    return true;
  };
  gpu::cardmem::set_cardmem_hooks(card);
  gpu::cardmem::detail::reset();
  Arena a(128, 0);
  REQUIRE(a.base != 0);
  pd::reset();
  pg::PagerHooks hooks;
  hooks.host_adapter_memory = [] { return u64{8} << 30; };
  pg::set_pager_hooks(hooks);
  pd::set_stream_options_for_tests(false, true);
  const u64 base = 2400 * kMib;
  g_title.budget = 3000 * kMib;
  pg::install(where(), in_flight, std::nullopt);
  pg::open(a.base, a.len);
  pd::set_stream_options_for_tests(std::nullopt, std::nullopt);
  CHECK(g_title.budget == base);
  g_title.used = base;
  Map over(1, 0, {2 * kMib + 1}), exact(1, 0, {2 * kMib}), page(1, 0, {kPage});
  CHECK(!pg::alloc_map(over.bytes));
  pg::stream_headroom(0);
  CHECK(!pg::alloc_map(exact.bytes));
  pg::stream_headroom(pd::kBurstBytes + pd::kBurstGuard);
  // One CPU and one GPU small page make the actual charge 33 pages.
  Map mixed(2, 1, {31 * kPage, 4096, 4096});
  CHECK(!pg::alloc_map(mixed.bytes));
  CHECK(g_title.used == base && pd::counted_resting().first == 0);
  // Simulate 62 MiB already in the reserve. The next 2 MiB fit exactly.
  g_title.used += 62 * kMib;
  const bool admitted = pg::alloc_map(exact.bytes);
  CHECK(admitted && g_title.used == base + 64 * kMib);
  CHECK(!pg::alloc_map(page.bytes));
  if (admitted) pg::free_map(exact.bytes);
  CHECK(g_title.used == base + 62 * kMib && pd::breaches() == 0);
  pd::MapSizes sizes;
  const auto totals = pd::take_counts(&sizes);
  CHECK(totals[pd::kRefusedBudget] == 4 && totals[pd::kRefusedRoom] == 0);
  CHECK(sizes.refused[0] == 1 && sizes.refused[3] == 2 && sizes.refused[4] == 1);
  CHECK(sizes.burst_total == 1 && sizes.burst[3] == 1);
  CHECK(pd::take_counts(&sizes)[pd::kRefusedBudget] == 0 && sizes.burst_total == 0);
  gpu::cardmem::set_cardmem_hooks(saved);
  gpu::cardmem::detail::reset();
}

TEST(gpu_pager_automatic_burst_tracks_card_room_and_bounds_mixed_maps) {
  CHECK(pd::burst_ceiling(2400 * kMib, 3000 * kMib) == 2464 * kMib);
  CHECK(pd::burst_ceiling(2400 * kMib, 2410 * kMib) == 2410 * kMib);
  CHECK(pd::burst_ceiling(2400 * kMib, 2400 * kMib) == 0);
  const auto saved = gpu::cardmem::cardmem_hooks();
  gpu::cardmem::CardmemHooks card;
  card.host_initialized = [] { return true; };
  card.host_video_memory = [](std::array<u64, 4>* out) {
    *out = {u64{6} << 30, u64{4} << 30, 0, 0};
    return true;
  };
  gpu::cardmem::set_cardmem_hooks(card);
  gpu::cardmem::detail::reset();
  Arena a(16, 0);
  REQUIRE(a.base != 0);
  pd::reset();
  pg::PagerHooks hooks;
  hooks.host_adapter_memory = [] { return u64{8} << 30; };
  pg::set_pager_hooks(hooks);
  pd::set_stream_options_for_tests(false, true);
  // Only four extra pages fit before reaching the original title limit.
  const u64 base = 2400 * kMib;
  g_title.budget = base + 4 * kPage;
  pg::install(where(), in_flight, std::nullopt);
  pg::open(a.base, a.len);
  pd::set_stream_options_for_tests(std::nullopt, std::nullopt);
  CHECK(g_title.budget == base);
  g_title.used = base;
  Map large(1, 0, {5 * kPage}), exact(1, 0, {4 * kPage}), one(1, 0, {kPage});
  CHECK(!pg::alloc_map(large.bytes));
  const bool admitted = pg::alloc_map(exact.bytes);
  CHECK(admitted);
  CHECK(g_title.used == base + 4 * kPage);
  CHECK(!pg::alloc_map(one.bytes));
  pg::stream_headroom(0);
  if (admitted) pg::free_map(exact.bytes);
  CHECK(!pg::alloc_map(one.bytes));
  pg::stream_headroom(pd::kBurstBytes + pd::kBurstGuard - 1);
  CHECK(!pg::alloc_map(one.bytes));
  pg::stream_headroom(pd::kBurstBytes + pd::kBurstGuard);
  const bool resumed = pg::alloc_map(one.bytes);
  CHECK(resumed);
  if (resumed) pg::free_map(one.bytes);
  // Two page classes plus three blocks exceed the four-page cap even
  // though the initial estimate packs both small chunks into one page.
  Map mixed(2, 1, {3 * kPage, 4096, 4096});
  CHECK(!pg::alloc_map(mixed.bytes));
  CHECK(g_title.used == base && pd::counted_resting().first == 0 && pd::breaches() == 0);
  gpu::cardmem::set_cardmem_hooks(saved);
  gpu::cardmem::detail::reset();
}

TEST(gpu_pager_the_small_reserve_takes_hand_outs_past_a_launch_budget_with_its_switch) {
  const gpu::cardmem::CardmemHooks card_before = gpu::cardmem::cardmem_hooks();
  gpu::cardmem::CardmemHooks card;
  card.host_initialized = [] { return true; };
  card.host_video_memory = [](std::array<u64, 4>* out) {
    *out = {u64{6} << 30, 0, 0, 0};
    return true;
  };
  gpu::cardmem::set_cardmem_hooks(card);
  for (const bool on : {true, false}) {
    gpu::cardmem::detail::reset();
    pd::set_small_reserve_for_tests(on);
    Arena a(8, 0);
    REQUIRE(a.base != 0);
    pd::reset();
    g_title.budget = 3000 * kMib;
    pg::install(where(), nullptr, 2 * kPage);
    pg::open(a.base, a.len);
    CHECK(g_title.budget == 2 * kPage);
    CHECK(pd::small_reserve_ceiling() == (on ? 3000 * kMib : 0));
    // The lowered budget filled by a large hand-out.
    Map big(1, 0, {2 * kPage});
    CHECK(pg::alloc_map(big.bytes));
    // A small one past it: the reserve's with the switch, refused without.
    Map small(1, 0, {4096});
    CHECK(pg::alloc_map(small.bytes) == on);
    // A large one past it: refused either way.
    Map large(1, 0, {5 * kPage});
    CHECK(!pg::alloc_map(large.bytes));
    if (on) pg::free_map(small.bytes);
    pg::free_map(big.bytes);
    CHECK(g_title.used == 0 && pd::breaches() == 0);
  }
  pd::set_small_reserve_for_tests(std::nullopt);
  gpu::cardmem::set_cardmem_hooks(card_before);
  gpu::cardmem::detail::reset();
}

TEST(gpu_pager_lowers_the_titles_budgets_for_the_launch_or_a_small_card) {
  const auto categories = [] {
    for (usize i = 0; i < 10; ++i) g_title.categories[i] = (i + 1) * 100 * kMib;
  };
  {
    // The launch's budget, below the title's: the categories in its ratio,
    // on 64 KiB.
    Arena a(4, 0);
    REQUIRE(a.base != 0);
    pd::reset();
    g_title.budget = 3000 * kMib;
    categories();
    pg::install(where(), nullptr, 1000 * kMib + 12345);
    pg::open(a.base, a.len);
    CHECK(g_title.budget == 1000 * kMib);
    for (usize i = 0; i < 10; ++i) CHECK(g_title.categories[i] == (((i + 1) * 100 * kMib / 3) & ~u64{0xFFFF}));
  }
  {
    // At or above the title's: the title's stays.
    Arena a(4, 0);
    REQUIRE(a.base != 0);
    pd::reset();
    g_title.budget = 3000 * kMib;
    categories();
    pg::install(where(), nullptr, 3000 * kMib);
    pg::open(a.base, a.len);
    CHECK(g_title.budget == 3000 * kMib && g_title.categories[9] == 1000 * kMib);
  }
  {
    // No ask, a card of 8 GiB whose budget is 6 GiB: a third of the budget.
    const gpu::cardmem::CardmemHooks card_before = gpu::cardmem::cardmem_hooks();
    gpu::cardmem::CardmemHooks card;
    card.host_initialized = [] { return true; };
    card.host_video_memory = [](std::array<u64, 4>* out) {
      *out = {u64{6} << 30, 0, 0, 0};
      return true;
    };
    gpu::cardmem::set_cardmem_hooks(card);
    gpu::cardmem::detail::reset();
    Arena a(4, 0);
    REQUIRE(a.base != 0);
    pd::reset();
    g_title.budget = 3000 * kMib;
    categories();
    pg::PagerHooks hooks;
    hooks.host_adapter_memory = [] { return u64{8} << 30; };
    static u64 opened[2];
    hooks.rt_window_opened = [](u64 base, u64 len) {
      opened[0] = base;
      opened[1] = len;
    };
    pg::set_pager_hooks(hooks);
    pg::install(where(), nullptr, std::nullopt);
    pg::open(a.base, a.len);
    // A third is 2 GiB; the floor raises it to 2400 MiB (upstream #5690).
    CHECK(g_title.budget == 2400 * kMib && g_title.categories[2] == ((300 * kMib * 2400 / 3000) & ~u64{0xFFFF}));
    CHECK(opened[0] == a.base && opened[1] == a.len);
    // A card of 16 GiB: the title's own.
    pd::reset();
    g_title.budget = 3000 * kMib;
    hooks.host_adapter_memory = [] { return u64{16} << 30; };
    pg::set_pager_hooks(hooks);
    pg::install(where(), nullptr, std::nullopt);
    pg::open(a.base, a.len);
    CHECK(g_title.budget == 3000 * kMib);
    gpu::cardmem::set_cardmem_hooks(card_before);
    gpu::cardmem::detail::reset();
  }
  // install_hooks() puts in_arena behind the resources' and the mips' tables.
  const gpu::resource::ResourceHooks resource_before = gpu::resource::resource_hooks();
  const gpu::mips::MipsHooks mips_before = gpu::mips::mips_hooks();
  pg::install_hooks();
  {
    Arena a(4, kPage);
    REQUIRE(a.base != 0);
    CHECK(gpu::resource::resource_hooks().pager_in_arena(a.base + 5, 1) && gpu::mips::mips_hooks().pager_in_arena(a.base, kPage));
    CHECK(!gpu::mips::mips_hooks().pager_in_arena(a.base + 4 * kPage, 1));
  }
  gpu::resource::set_resource_hooks(resource_before);
  gpu::mips::set_mips_hooks(mips_before);
}

// ---- Upstream #3746 (pager.rs refusal backoff tests): a refused streaming thread parks ----

namespace {

using Kind = pd::RefusalKind;
using Clock = std::chrono::steady_clock;
using std::chrono::milliseconds;

Kind budget_kind() { return Kind{}; }
Kind cpu_slots(u32 n) { return Kind{Kind::Of::CpuSlots, n}; }

// A thread refused `kind` past the threshold, parked at the wait (up to `backoff`); join() gives how long it waited.
struct Parked {
  std::thread thread;
  std::atomic<bool> ready{false};
  Clock::duration waited{};
  Kind kind;
  Parked(Kind k, Clock::duration backoff) : kind(k) {
    const usize before = pd::free_waiters(k);
    thread = std::thread([this, backoff] {
      pd::reset_refusal_spin();
      for (u32 i = 0; i < pd::kRefusalSpinThreshold; ++i) pd::backoff_refusal(kind, backoff);
      const auto start = Clock::now();
      pd::backoff_refusal(
          kind, backoff, [](void* flag) { static_cast<std::atomic<bool>*>(flag)->store(true); }, &ready);
      waited = Clock::now() - start;
    });
    const auto deadline = Clock::now() + std::chrono::seconds(5);
    while (!ready.load() && Clock::now() < deadline) std::this_thread::yield();
    CHECK(ready.load());
    // Read under the signal's lock: the waiter is at its wait, not past it.
    CHECK(pd::free_waiters(k) == before + 1);
  }
  Clock::duration join() {
    if (thread.joinable()) thread.join();
    return waited;
  }
  ~Parked() {
    if (thread.joinable()) {
      pd::notify_freed(true, {});
      thread.join();
    }
  }
};

bool no_waiters() {
  if (pd::free_waiters(budget_kind()) != 0) return false;
  for (u32 n = 1; n <= pd::kMaxReusableSlots; ++n)
    if (pd::free_waiters(cpu_slots(n)) != 0 || pd::free_waiters(Kind{Kind::Of::GpuSlots, n}) != 0) return false;
  return true;
}

}  // namespace

TEST(gpu_pager_a_refusal_burst_returns_at_once_then_parks_until_its_backoff) {
  pd::reset_refusal_spin();
  const auto burst = [] {
    const auto t0 = Clock::now();
    for (u32 i = 0; i < pd::kRefusalSpinThreshold; ++i) pd::backoff_refusal(budget_kind(), milliseconds(200));
    return Clock::now() - t0;
  };
  CHECK(burst() < milliseconds(50));
  // A hand-out that succeeds gives the burst back.
  pd::reset_refusal_spin();
  CHECK(burst() < milliseconds(50));
  // So does a matching free.
  pd::notify_freed(true, {});
  CHECK(burst() < milliseconds(50));
  // The next refusal parks for the whole backoff.
  const auto t0 = Clock::now();
  pd::backoff_refusal(budget_kind(), milliseconds(60));
  CHECK(Clock::now() - t0 >= milliseconds(35));
  CHECK(no_waiters());
  pd::reset_refusal_spin();
}

TEST(gpu_pager_a_parked_refusal_wakes_at_a_matching_free) {
  CHECK(no_waiters());
  Parked waiter(budget_kind(), std::chrono::seconds(5));
  pd::notify_freed(true, {});
  CHECK(waiter.join() < std::chrono::seconds(1));
  CHECK(no_waiters());
}

TEST(gpu_pager_a_slot_only_free_leaves_a_budget_refusal_parked_until_its_page_empties) {
  pd::set_park_for_tests(true);
  {
    Arena a(4, 2 * kPage);
    REQUIRE(a.base != 0);
    // Two 4 KiB chunks share one small page: 64 KiB used, 64 KiB of budget left.
    Map ma(1, 0, {4096});
    Map mb(1, 0, {4096});
    CHECK(pg::alloc_map(ma.bytes) && pg::alloc_map(mb.bytes));
    CHECK(ma.at(0) / kPage == mb.at(0) / kPage);
    CHECK(g_title.used == kPage);
    // 128 KiB is past the budget: refused (a burst, no park).
    Map big(1, 0, {2 * kPage});
    pd::reset_refusal_spin();
    for (u32 i = 0; i < pd::kRefusalSpinThreshold; ++i) CHECK(!pg::alloc_map(big.bytes));
    CHECK(g_title.starved == 1);

    // Freeing one chunk leaves its page charged: the CPU 1-slot signal moves, the budget's and the GPU's do not.
    const u64 budget_before = pd::free_epoch(budget_kind());
    const u64 cpu_before = pd::free_epoch(cpu_slots(1));
    const u64 gpu_before = pd::free_epoch(Kind{Kind::Of::GpuSlots, 1});
    {
      Parked cpu_waiter(cpu_slots(1), std::chrono::seconds(5));
      Parked budget_waiter(budget_kind(), milliseconds(250));
      pg::free_map(ma.bytes);
      CHECK(g_title.used == kPage);
      CHECK(pd::free_epoch(budget_kind()) == budget_before);
      CHECK(pd::free_epoch(Kind{Kind::Of::GpuSlots, 1}) == gpu_before);
      CHECK(pd::free_epoch(cpu_slots(1)) == cpu_before + 1);
      CHECK(cpu_waiter.join() < std::chrono::seconds(1));
      CHECK(budget_waiter.join() >= milliseconds(120));
    }

    // Slot churn on another thread inside the charged page does not start this thread's budget streak again.
    std::thread churner([] {
      Map mc(1, 0, {4096});
      for (int i = 0; i < 4; ++i) {
        CHECK(pg::alloc_map(mc.bytes));
        pg::free_map(mc.bytes);
      }
    });
    churner.join();
    CHECK(g_title.used == kPage && pd::free_epoch(budget_kind()) == budget_before);
    const auto t0 = Clock::now();
    pd::backoff_refusal(budget_kind(), milliseconds(80));
    CHECK(Clock::now() - t0 >= milliseconds(45));

    // Freeing the last slot empties the page: the budget's signal moves and wakes a parked budget refusal.
    {
      Parked empty_waiter(budget_kind(), std::chrono::seconds(5));
      pg::free_map(mb.bytes);
      CHECK(g_title.used == 0);
      CHECK(pd::free_epoch(budget_kind()) == budget_before + 1);
      CHECK(empty_waiter.join() < std::chrono::seconds(1));
    }
    // The refused 128 KiB fits now.
    CHECK(pg::alloc_map(big.bytes));
    CHECK(g_title.used == 2 * kPage);
    pg::free_map(big.bytes);
    CHECK(g_title.used == 0);
    CHECK(no_waiters());
    CHECK(pd::breaches() == 0);
  }
  pd::set_park_for_tests(std::nullopt);
  pd::reset_refusal_spin();
}

TEST(gpu_pager_a_refusal_waits_for_the_kind_of_free_it_needs) {
  CHECK((Kind::for_failed_chunk(pd::kBig, false) == budget_kind()));
  CHECK((Kind::for_failed_chunk(16 * 4096, true) == budget_kind()));
  CHECK((Kind::for_failed_chunk(4096, false) == cpu_slots(1)));
  CHECK((Kind::for_failed_chunk(2 * 4096, true) == Kind{Kind::Of::GpuSlots, 2}));
  CHECK((Kind::for_failed_chunk(15 * 4096, false) == cpu_slots(15)));
  pd::FreedSlots f = pd::FreedSlots::single(true, 3);
  f.merge(pd::FreedSlots::single(false, 7));
  f.merge(pd::FreedSlots::single(true, 2));
  CHECK(f.cpu_run == 7 && f.gpu_run == 3);
}
