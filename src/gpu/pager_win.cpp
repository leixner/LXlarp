#include "larp/gpu/pager.h"

#include <windows.h>

#include <intrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <mutex>
#include <system_error>
#include <unordered_map>

#include "larp/core/log.h"
#include "larp/gpu/cardmem.h"
#include "larp/gpu/mips.h"
#include "larp/gpu/resource.h"
#include "larp/gpu/submit_profile.h"
#include "larp/gpu/texevents.h"

namespace larp::gpu::pager {
namespace {

using namespace detail;
using SteadyClock = std::chrono::steady_clock;

constexpr std::string_view kModule = "larp_gpu::pager";

PagerHooks g_hooks;

// Where the title keeps the allocator's lock and counters (install).
std::atomic<bool> g_installed{false};
Title g_title;
// The pool budget the launch asked for, in bytes; 0 for the title's own.
std::atomic<u64> g_asked{0};
// Whether a storage read the layer serves, not finished, writes
// [at, at + len).
bool (*g_in_flight)(usize, usize) = nullptr;
// The arena's start and length, from open.
std::atomic<usize> g_arena[2];
// The length of the reservation open was given, which the title is told as
// its windows' size (the arena is its whole 64 KiB pages).
std::atomic<usize> g_reserved{0};
// Where the title's pool budget came from: kBudgetTitles until lower_budget
// lowers it.
std::atomic<u8> g_budget_from{kBudgetTitles};
// The title's own pool budget, the small reserve's ceiling, where lower_budget lowered it with the reserve on
// (0: no reserve).
std::atomic<u64> g_native_budget{0};
std::atomic<int> g_small_reserve_for_tests{-1};

// Published by open before any hand-outs. The optional burst applies only
// to an automatically lowered pool, never to a user-specified limit.
bool g_reuse_slots = false;
std::atomic<bool> g_adaptive{false};
std::atomic<u64> g_partial_hits{0}, g_too_large{0}, g_no_spare{0}, g_cap_hit{0};
std::atomic<u64> g_burst_ceiling{0};
std::optional<bool> g_test_reuse, g_test_burst;
StreamOptions g_test_options;
std::atomic<u64> g_burst_room{0};
std::atomic<u64> g_spare{0}, g_reserve{kBurstBytes};
u64 g_max_map = kBurstMaxMap;
u64 available_burst() {
  return burst_allowance(g_burst_room.load(std::memory_order_relaxed), g_reserve.load(std::memory_order_relaxed),
                         g_adaptive.load(std::memory_order_relaxed));
}
std::atomic<u64> g_reuse_hits{0};
// Count by the map estimate used for admission. Fold into the existing
// totals at report time instead of adding a second atomic on every retry.
std::array<std::atomic<u64>, MapSizes::bins> g_budget_bins{}, g_burst_bins{};

bool requested(const char* name) noexcept {
  char value[2]{};
  return GetEnvironmentVariableA(name, value, 2) == 1 && value[0] == '1';
}

// LarpCity Neo: upstream's reserve is behind LARP_NEO_STREAM_SMALL_RESERVE=1 (off by default) until it is gated;
// without it the ceiling is 0, upstream's own "no reserve".
bool small_reserve_on() {
  if (const int t = g_small_reserve_for_tests.load(std::memory_order_relaxed); t >= 0) return t != 0;
  static const bool on = [] {
    char value[16];
    const DWORD n = GetEnvironmentVariableA("LARP_NEO_STREAM_SMALL_RESERVE", value, sizeof value);
    std::string_view v = n != 0 && n < sizeof value ? std::string_view(value, n) : std::string_view();
    while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.remove_prefix(1);
    while (!v.empty() && (v.back() == ' ' || v.back() == '\t' || v.back() == '\r' || v.back() == '\n'))
      v.remove_suffix(1);
    const bool asked = v == "1" || (v.size() == 2 && _strnicmp(v.data(), "on", 2) == 0);
    log_text(Level::Info, "larp_gpu::neo",
             std::format("neo: 128 MiB above a lowered stream budget for allocations of 256 KiB or less (upstream "
                         "#4097) (LARP_NEO_STREAM_SMALL_RESERVE, off unless 1) on={}",
                         asked));
    return asked;
  }();
  return on;
}

std::atomic<u64> g_frame[kCounts];
std::atomic<u64> g_breaches{0};
// Bytes of the arena committed now.
std::atomic<u64> g_committed{0};

// Hand-outs refused since the start, for any reason: never reset, so a reader
// takes differences (cardmem's streaming pressure).
std::atomic<u64> g_refused_total{0}, g_pressure_total{0};
std::atomic<u64> g_band_samples{0}, g_band_ready{0}, g_wider{0};
std::array<std::atomic<u64>, 4> g_advanced{};
std::atomic<u32> g_prefetch{0};
std::atomic<u64> g_near_frames{0}, g_taper_frames{0};
std::atomic<u64> g_ready_frames{0};
// Count actual sleeps separately from the refusal burst and the generation
// recheck. Timed only with submission diagnostics enabled.
std::atomic<u64> g_parks{0}, g_park_ns{0}, g_park_wakes{0};

void add(usize i, u64 n) noexcept { g_frame[i].fetch_add(n, std::memory_order_relaxed); }

// A hand-out of `bytes` refused for the reason `i` (kRefusedBudget or
// kRefusedRoom): counted, and its bytes summed.
void refuse(usize i, u64 bytes, u64 map_bytes = 0, bool pressure = true) noexcept {
  if (i == kRefusedBudget)
    g_budget_bins[map_bin(map_bytes)].fetch_add(1, std::memory_order_relaxed);
  else
    add(i, 1);
  // All refusal writers hold the title lock. The pressure reader only
  // samples this monotonic total, so it needs no locked read-modify-write.
  if (pressure) g_pressure_total.store(g_pressure_total.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
  g_refused_total.store(g_refused_total.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
  add(i == kRefusedBudget ? kRefusedBudgetBytes : kRefusedRoomBytes, bytes);
}

u64 nanos_since(SteadyClock::time_point started) noexcept {
  return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - started).count());
}

std::string last_error() {
  const DWORD code = GetLastError();
  return std::format("{} (os error {})", std::system_category().message(static_cast<int>(code)), code);
}

// Something the allocator was asked that does not match what it holds: said
// loudly (the first kSaid of them), counted for the report.
void breach(const std::string& what) {
  constexpr u64 kSaid = 64;
  const u64 n = g_breaches.fetch_add(1, std::memory_order_relaxed);
  if (n < kSaid)
    log_text(Level::Error, kModule,
             std::format("streamed memory: {} (an invariant of the allocator broken; {} so far)", what, n + 1));
  else if (n == kSaid)
    log_text(Level::Error, kModule, "streamed memory: further broken invariants are counted in the report only");
}

const Title& title() {
  if (!g_installed.load(std::memory_order_acquire)) {
    log_text(Level::Error, kModule, "the allocator is installed before the title runs");
    std::abort();
  }
  return g_title;
}

u64 read64(usize at) noexcept { return *reinterpret_cast<const volatile u64*>(at); }
void write64(usize at, u64 v) noexcept { *reinterpret_cast<volatile u64*>(at) = v; }

// The title's lock, held while this lives.
class Locked {
 public:
  Locked() : t_(title()) { reinterpret_cast<void(__stdcall*)(usize)>(t_.lock_fn)(t_.lock); }
  ~Locked() { reinterpret_cast<void(__stdcall*)(usize)>(t_.unlock_fn)(t_.lock); }
  Locked(const Locked&) = delete;
  Locked& operator=(const Locked&) = delete;

  // The title's counters, in its image; written under the lock this holds.
  [[nodiscard]] u64 used() const noexcept { return read64(t_.used); }
  void set_used(u64 v) const noexcept { write64(t_.used, v); }
  [[nodiscard]] u64 budget() const noexcept { return read64(t_.budget); }
  void starve() const noexcept { *reinterpret_cast<volatile u8*>(t_.starved) = 1; }
  void peak() const noexcept {
    const u64 now = used();
    if (read64(t_.peak) < now) write64(t_.peak, now);
  }

 private:
  const Title& t_;
};

// What a block was handed out for.
enum class Kind : u8 {
  // A resource map's virtual chunk: the CPU's.
  Cpu,
  // A physical chunk: the GPU's.
  Gpu,
};

constexpr std::string_view kind_name(Kind k) noexcept { return k == Kind::Cpu ? "Cpu" : "Gpu"; }

struct Block {
  u8 order = 0;
  Kind kind = Kind::Cpu;
  // Its first pages that are committed: its chunk's.
  u32 held = 0;
};

// A small page: whether it holds GPU chunks, and which of its 16 slots are
// handed out.
struct Small {
  bool gpu = false;
  u16 used = 0;
};

constexpr u16 run_mask(u32 n, u32 slot) noexcept {
  return static_cast<u16>(static_cast<u32>(static_cast<u16>((u32{1} << n) - 1)) << slot);
}

// Whether a storage read still writes the block of 2^`order` pages at
// `page`. Asks the scheduler's destination index with the allocator's lock
// held: counted, with its time.
bool written_at(usize base, u32 page, usize order) {
  if (g_in_flight == nullptr) return false;
  const auto started = SteadyClock::now();
  const bool written = g_in_flight(base + usize{page} * kPage, kPage << order);
  add(kInFlightAsks, 1);
  add(kInFlightNs, nanos_since(started));
  return written;
}

// The `count` committed pages from `page`, of a block that goes back to the
// free ones, go back to the system. Refused (said): they stay committed and
// counted, a later hand-out's commit finds them so, and the count of
// committed bytes runs high by them from then on.
void decommit_at(usize base, u32 page, u32 count) {
  const auto started = SteadyClock::now();
  const usize at = base + usize{page} * kPage, len = usize{count} * kPage;
  // Pages of the arena's reservation that nothing is handed out in and no
  // storage read writes (give, settle).
  const bool done = VirtualFree(reinterpret_cast<void*>(at), len, MEM_DECOMMIT) != 0;
  add(kSystemNs, nanos_since(started));
  if (!done) {
    log_text(Level::Error, kModule,
             std::format("streamed memory: the host refused to decommit pages of the arena; they stay committed "
                         "at={:#x} len={:#x} error={}",
                         at, len, last_error()));
    return;
  }
  add(kDecommits, 1);
  g_committed.fetch_sub(len, std::memory_order_relaxed);
}

struct State {
  usize base;
  u32 pages;
  Buddy buddy;
  // Live blocks by first page. Looked up by key only, never walked: the
  // order of its entries is not observable.
  std::unordered_map<u32, Block> blocks;
  // Small pages by page (by key only, as the blocks), and per class (CPU 0,
  // GPU 1) and longest free run (1 to 16) the pages that have it.
  using Smalls = std::unordered_map<u32, Small>;
  Smalls smalls;
  std::set<u32> runs[2][17];
  // Blocks given back while a storage read still wrote them: free again
  // once it does not (settle).
  std::vector<Resting> resting;
  // What is handed out, by the allocator's own count: blocks of chunks
  // (their chunks' bytes rounded to 64 KiB), small pages (64 KiB each).
  u64 counted = 0;

  State(usize base_, u32 pages_) : base(base_), pages(pages_), buddy(pages_) {}

  [[nodiscard]] usize address(u32 page) const noexcept { return base + usize{page} * kPage; }

  // The arena page of `at`, if it lies in the arena.
  [[nodiscard]] std::optional<u32> page_of(usize at) const noexcept {
    if (at < base) return std::nullopt;
    const u32 page = static_cast<u32>((at - base) / kPage);
    return page < pages ? std::optional(page) : std::nullopt;
  }

  // A block nothing holds any more, its first `held` pages committed, goes
  // back to the free ones and its pages to the system, unless a storage
  // read still writes it: then it rests as it is.
  void give(u32 page, usize order, u32 held) {
    if (written_at(base, page, order)) {
      resting.emplace_back(page, order, held);
      add(kRested, 1);
    } else {
      decommit_at(base, page, held);
      buddy.give(page, order);
    }
  }

  // The resting blocks whose reads are done go back to the free ones.
  void settle() {
    settle_resting(
        resting, [this](u32 page, usize order) { return written_at(base, page, order); },
        [this](u32 page, usize order, u32 held) {
          decommit_at(base, page, held);
          buddy.give(page, order);
        });
  }

  // Commits `count` pages from `page`, which a hand-out takes from the free
  // ones (none of them committed); false if the host refused.
  [[nodiscard]] bool commit(u32 page, u32 count) const {
    const auto started = SteadyClock::now();
    const usize at = address(page), len = usize{count} * kPage;
    // Inside the arena's reservation, which is ours.
    const void* const done = VirtualAlloc(reinterpret_cast<void*>(at), len, MEM_COMMIT, PAGE_READWRITE);
    add(kSystemNs, nanos_since(started));
    if (done == nullptr) {
      log_text(Level::Error, kModule,
               std::format("streamed memory: the host refused to commit pages of the arena; the hand-out is refused "
                           "at={:#x} len={:#x} error={}",
                           at, len, last_error()));
      return false;
    }
    add(kCommits, 1);
    g_committed.fetch_add(len, std::memory_order_relaxed);
    return true;
  }

  // A block that holds `bytes`, handed out as `kind`: it counts `bytes` (a
  // multiple of 64 KiB).
  [[nodiscard]] std::optional<usize> block(u64 bytes, Kind kind) {
    const usize order = order_for(bytes);
    settle();
    const std::optional<u32> page = buddy.take(order);
    if (!page) {
      refuse(kRefusedRoom, round64k(bytes));
      return std::nullopt;
    }
    const u32 held = static_cast<u32>(round64k(bytes) / kPage);
    if (!commit(*page, held)) {
      buddy.give(*page, order);
      refuse(kRefusedRoom, round64k(bytes));
      return std::nullopt;
    }
    blocks[*page] = Block{static_cast<u8>(order), kind, held};
    counted += round64k(bytes);
    return address(*page);
  }

  // Gives back the block at `at` that was handed out as `kind` for `bytes`:
  // its bytes counted, or none (said) if no such block is live.
  [[nodiscard]] std::optional<Block> unblock(usize at, u64 bytes, Kind kind, std::string_view what) {
    const std::optional<u32> page = page_of(at);
    const auto it = page && address(*page) == at ? blocks.find(*page) : blocks.end();
    if (it == blocks.end()) {
      breach(std::format("{}: {:#x}+{:#x} is no block handed out; nothing is given back", what, at, bytes));
      return std::nullopt;
    }
    const Block b = it->second;
    if (b.kind != kind || (kPage << b.order) < static_cast<usize>(round64k(bytes))) {
      breach(std::format("{}: {:#x}+{:#x} does not match the block handed out there ({}, {:#x} bytes); nothing is "
                         "given back",
                         what, at, bytes, kind_name(b.kind), kPage << b.order));
      return std::nullopt;
    }
    blocks.erase(it);
    give(*page, b.order, b.held);
    counted = counted > round64k(bytes) ? counted - round64k(bytes) : 0;
    // The buffers whose memory lies in it have their pieces released, and
    // the ray-tracing structures named in it end.
    if (g_hooks.pieces_released != nullptr) g_hooks.pieces_released(at, kPage << b.order);
    if (g_hooks.rt_released != nullptr) g_hooks.rt_released(at, kPage << b.order);
    return b;
  }

  void index(u32 page, Small s, bool on) {
    const usize run = s.used == 0xFFFF ? 0 : longest_free(s.used).second;
    if (run == 0) return;
    std::set<u32>& set = runs[s.gpu ? 1 : 0][run];
    if (on)
      set.insert(page);
    else
      set.erase(page);
  }

  // The set that indexes a page with the bitmap of `s`: its class's, for its
  // longest free run; none for a page with no free slot.
  [[nodiscard]] std::set<u32>* run_set(Small s) noexcept {
    const usize run = s.used == 0xFFFF ? 0 : longest_free(s.used).second;
    return run == 0 ? nullptr : &runs[s.gpu ? 1 : 0][run];
  }

  // `page`, indexed as `old`, is indexed as `now`: the sets hold what
  // index(page, old, false) then index(page, now, true) leave in them, with
  // no node freed and allocated again where the page stays indexed.
  void reindex(u32 page, Small old, Small now) {
    std::set<u32>* const from = run_set(old);
    std::set<u32>* const to = run_set(now);
    if (from == to) {
      // Taken out of a set and put back in it: the page is in it.
      if (to != nullptr) to->insert(page);
      return;
    }
    if (to == nullptr) {
      from->erase(page);
      return;
    }
    if (from != nullptr) {
      auto node = from->extract(page);
      if (!node.empty()) {
        // The node goes over with its key; one the set already holds is
        // dropped, as an insert of a key it holds does nothing.
        (void)to->insert(std::move(node));
        return;
      }
    }
    to->insert(page);
  }

  // The page's entry, after it.
  Smalls::iterator set_small(u32 page, Small s) {
    const auto [it, fresh] = smalls.try_emplace(page, s);
    if (fresh) {
      index(page, s, true);
    } else {
      const Small old = it->second;
      it->second = s;
      reindex(page, old, s);
    }
    return it;
  }

  // A run in an already charged page of the requested class, if present.
  [[nodiscard]] std::optional<usize> existing_slots(u32 n, bool gpu) {
    if (n <= 15) {
      std::optional<u32> found;
      for (usize run = n; run <= 16; ++run) {
        const std::set<u32>& set = runs[gpu ? 1 : 0][run];
        if (!set.empty() && (!found || *set.begin() < *found)) found = *set.begin();
      }
      if (found) {
        Small& entry = smalls.at(*found);
        const Small old = entry;
        // A page indexed by its longest free run has it.
        const u32 slot = first_fit(old.used, n).value_or(0);
        Small s = old;
        s.used = static_cast<u16>(s.used | run_mask(n, slot));
        entry = s;
        reindex(*found, old, s);
        return address(*found) + usize{slot} * kSlot;
      }
    }
    return std::nullopt;
  }

  [[nodiscard]] std::optional<usize> slots(const Locked& t, u32 n, bool gpu, u64 page_limit, u64 map_bytes) {
    if (const auto found = existing_slots(n, gpu)) return found;
    const u64 asked = u64{n} * kSlot;
    if (!allows_handout(t.used(), asked, kPage, page_limit, 0)) {
      refuse(kRefusedBudget, asked, map_bytes);
      return std::nullopt;
    }
    settle();
    const std::optional<u32> page = buddy.take(0);
    if (!page) {
      refuse(kRefusedRoom, asked);
      return std::nullopt;
    }
    if (!commit(*page, 1)) {
      buddy.give(*page, 0);
      refuse(kRefusedRoom, asked);
      return std::nullopt;
    }
    t.set_used(t.used() + kPage);
    counted += kPage;
    set_small(*page, Small{gpu, run_mask(n, 0)});
    add(kSmallPages, 1);
    return address(*page);
  }

  // Gives back `n` slots from `at`: a page handed out as a one-page block
  // becomes a small page first, all of its slots handed out; a small page
  // emptied goes back, and takes 64 KiB from the title's count.
  // Returns the longest run of free slots left in the page it touched.
  detail::FreedSlots unslot(const Locked& t, usize at, u32 n, std::string_view what) {
    const std::optional<u32> page = page_of(at);
    if (!page) {
      breach(std::format("{}: {:#x} is outside the arena; nothing is given back", what, at));
      return {};
    }
    const u32 slot = static_cast<u32>((at - address(*page)) / kSlot);
    if (n == 0 || slot + n > 16 || at % kSlot != 0) {
      breach(std::format("{}: {} slots from {:#x} do not lie in one small page; nothing is given back", what, n, at));
      return {};
    }
    // The page's entry, found once: nothing below changes the small pages
    // before its last use (the hooks cannot reach this state, whose lock
    // this thread holds).
    auto entry = smalls.find(*page);
    if (entry == smalls.end()) {
      const auto it = blocks.find(*page);
      if (it != blocks.end() && it->second.order == 0) {
        const bool gpu = it->second.kind == Kind::Gpu;
        blocks.erase(it);
        // Its 64 KiB stay counted, as the small page's.
        entry = set_small(*page, Small{gpu, 0xFFFF});
        add(kMadeSmall, 1);
      } else {
        breach(std::format("{}: {} slots from {:#x}, a page that is no small page; nothing is given back", what, n, at));
        return {};
      }
    }
    Small s = entry->second;
    const u16 mask = run_mask(n, slot);
    if ((s.used & mask) != mask) {
      breach(std::format("{}: {} slots from {:#x}, of which some were not handed out (page {:#06x}); nothing is "
                         "given back",
                         what, n, at, s.used));
      return {};
    }
    s.used = static_cast<u16>(s.used & ~mask);
    // The buffers whose memory lies in the slots have their pieces released,
    // and the ray-tracing structures named in them end.
    if (g_hooks.pieces_released != nullptr) g_hooks.pieces_released(at, usize{n} << 12);
    if (g_hooks.rt_released != nullptr) g_hooks.rt_released(at, usize{n} << 12);
    if (s.used != 0) {
      const Small old = entry->second;
      entry->second = s;
      reindex(*page, old, s);
      return detail::FreedSlots::single(s.gpu, longest_free(s.used).second);
    }
    index(*page, entry->second, false);
    smalls.erase(entry);
    give(*page, 0, 1);
    t.set_used(t.used() - kPage);
    counted = counted > kPage ? counted - kPage : 0;
    add(kSmallEmptied, 1);
    // The title's pager unmaps it for both processors.
    texevents::unmapped(address(*page), kPage);
    return detail::FreedSlots::single(s.gpu, detail::kMaxReusableSlots);
  }
};

std::mutex g_state_mu;
std::optional<State> g_state;

// The budget the launch asked for takes the place of the title's, with the
// category budgets lowered in its ratio. Where the launch asked for none and
// the adapter's dedicated memory is under 10 GiB, a third of the smaller of
// that and the process's card budget is asked for instead
// (auto_stream_budget).
//
// The title's budgets are constants its graphics init sets by the console it
// sees, sized for a console's memory; it asks the system nothing. The card's
// memory the layer takes for streamed textures and buffers follows what the
// title streams, so a card with less memory than the console needs the title
// to stream less, and the budgets are the title's own means for that.
// Lowering the pool's alone would refuse loads without telling the title's
// fit what to thin, hence the categories.
//
// Called from open: the title's init calls the pager's init right after it
// has set the budgets, and no hand-out comes before it. A budget is a
// multiple of 64 KiB, as the title counts its use. Only lower: one at or
// above the title's leaves the title's.
void lower_budget() {
  g_prefetch = 0;
  g_near_frames = g_taper_frames = 0;
  g_ready_frames = 0;
  g_reuse_slots = false;
  g_burst_ceiling = 0;
  const u64 launch = g_asked.load(std::memory_order_relaxed) & ~u64{0xFFFF};
  const u8 from = launch != 0 ? kBudgetAsked : kBudgetAuto;
  const std::string_view source = launch != 0 ? "--stream-budget" : "auto for this card's memory";
  const u64 physical = g_hooks.host_adapter_memory != nullptr ? g_hooks.host_adapter_memory() : 0;
  const auto figures = cardmem::figures();
  const u64 process = figures ? figures->budget : 0;
  const auto options = g_test_burst.has_value() ? g_test_options : [&] {
    const bool map16 = requested("LARP_STREAM_MAP_16M");
    const bool pool3300 = requested("LARP_STREAM_POOL_3300M");
    const bool pool3050 = !pool3300 && requested("LARP_STREAM_POOL_3050M");
    const u64 pool_mb = pool3300 ? u64{3300} : (pool3050 ? u64{3050} : u64{0});
    return StreamOptions{map16 || requested("LARP_STREAM_MAP_8M"), requested("LARP_STREAM_RESERVE_128M"),
                         pool_mb != 0 || requested("LARP_STREAM_POOL_2800M"), requested("LARP_STREAM_ADAPTIVE"),
                         pool_mb, map16 ? u64{16} : u64{0}};
  }();
  g_max_map = options.max_map_mb ? (options.max_map_mb << 20) : (options.wide ? (u64{8} << 20) : kBurstMaxMap);
  const u64 reserve = options.large ? (u64{128} << 20) : kBurstBytes;
  g_reserve.store(reserve, std::memory_order_relaxed);
  u64 asked = auto_stream_budget(launch, process, physical);
  if (asked == 0) return;
  const Title& t = title();
  // The title's pool budget, eight bytes in its mapped image.
  const u64 own = read64(t.budget);
  if (!launch && options.raised)
    asked = raised_pool(asked, own, process, physical, g_spare.load(std::memory_order_relaxed), reserve,
                        options.pool_mb ? options.pool_mb : u64{2800});
  if (own == 0 || asked >= own) {
    log_text(Level::Warn, kModule,
             std::format("streamed memory: the budget asked for ({}) is not below the title's, which stays "
                         "asked_mb={} title_mb={}",
                         source, asked >> 20, own >> 20));
    return;
  }
  u64 categories[kCategories][2] = {};
  for (usize i = 0; i < kCategories; ++i) {
    // The title's ten budgets, eight bytes each, in its mapped image; its
    // init thread is in the pager's init and nothing reads them before a
    // hand-out.
    const usize at = t.categories + i * 8;
    categories[i][0] = read64(at);
    // The 128-bit product over the title's own budget; the quotient fits in
    // 64 bits, the budget asked for being below the title's.
    u64 high = 0, rem = 0;
    const u64 low = _umul128(categories[i][0], asked, &high);
    categories[i][1] = _udiv128(high, low, own, &rem) & ~u64{0xFFFF};
    write64(at, categories[i][1]);
  }
  write64(t.budget, asked);
  g_budget_from.store(from, std::memory_order_relaxed);
  const u64 reserve_ceiling = small_reserve_on() ? small_reserve_native_ceiling(from, own, process) : 0;
  g_native_budget.store(reserve_ceiling, std::memory_order_relaxed);
  // Keep the title's original and explicitly requested policies intact.
  g_adaptive.store(options.adaptive, std::memory_order_relaxed);
  g_reuse_slots = from == kBudgetAuto && g_test_reuse.value_or(requested("LARP_STREAM_REUSE_SLOTS"));
  const bool burst = from == kBudgetAuto && process && g_test_burst.value_or(requested("LARP_STREAM_BURST"));
  const u64 ceiling = burst ? burst_ceiling(asked, own, reserve) : 0;
  g_burst_ceiling.store(ceiling, std::memory_order_relaxed);
  if (ceiling || g_reuse_slots)
    log_text(Level::Info, kModule,
             std::format("streaming: reuse_slots={} automatic burst={} KiB, max map={} KiB", g_reuse_slots,
                         ceiling ? (ceiling - asked) >> 10 : 0, ceiling ? g_max_map >> 10 : 0));
  const auto mb = [&](usize k) {
    std::string out;
    for (usize i = 0; i < kCategories; ++i) {
      if (i != 0) out += ", ";
      out += std::format("{:.1f}", static_cast<f64>(categories[i][k]) / 1048576.0);
    }
    return out;
  };
  if (reserve_ceiling > asked) {
    const u64 reserve_mb = (budget_limit_for(kSmallReserveMaxAlloc, asked, reserve_ceiling) - asked) >> 20;
    log_text(Level::Info, kModule,
             std::format("streamed memory: the title's pool budget lowered from {} MB to {} MB (+{} MB reserve for "
                         "<=256 KiB allocations, {}), its category budgets from {} MB to {} MB",
                         own >> 20, asked >> 20, reserve_mb, source, mb(0), mb(1)));
  } else {
    log_text(Level::Info, kModule,
             std::format("streamed memory: the title's pool budget lowered from {} MB to {} MB ({}), its category "
                         "budgets from {} MB to {} MB",
                         own >> 20, asked >> 20, source, mb(0), mb(1)));
  }
}

// A chunk of a resource map, 24 bytes from +16: {source, destination, size};
// the virtual chunks first.
u64 field(const u8* map, usize i, usize f) noexcept {
  u64 v;
  std::memcpy(&v, map + 16 + 24 * i + 8 * f, 8);
  return v;
}
void set_field(u8* map, usize i, usize f, u64 v) noexcept { std::memcpy(map + 16 + 24 * i + 8 * f, &v, 8); }

// The trim of the chunk at `at`, `size` bytes, to its first `kept` slots
// (the title's release of a map with a page count): the 64 KiB pages past
// the kept slots' go back (and leave the title's count), and the kept slots'
// last page becomes a small page whose slots past them go back.
// Returns the longest run of free slots it left.
detail::FreedSlots trim(State& st, const Locked& t, usize at, u64 size, u16 kept) {
  add(kTrims, 1);
  const u64 keep = ((u64{kept} << 12) + 0xFFFF) & 0x1FFF'0000;
  const u64 gone = ((size + 4095) & ~u64{0xFFFF}) - keep;
  if (size >= kBig) {
    const std::optional<u32> page = st.page_of(at);
    const auto it = page && st.address(*page) == at ? st.blocks.find(*page) : st.blocks.end();
    if (it == st.blocks.end()) {
      breach(std::format("a trim of {:#x}+{:#x}, which is no block; nothing is given back", at, size));
      return {};
    }
    const Block b = it->second;
    if (b.order != 0 || gone != 0) {
      // The title's trim writer trims chunks of at most 64 KiB, which are
      // one page.
      breach(std::format("a trim of {:#x}+{:#x} to {} slots, a block of {} pages: not a shape the title makes; the "
                         "chunk is kept whole",
                         at, size, kept, u32{1} << b.order));
      return {};
    }
    const u32 past = kept & 0xFu;
    if (past != 0) return st.unslot(t, at + (usize{kept} << 12), 16 - past, "a trim");
    return {};
  }
  // A chunk of slots: the slots past the kept ones go back. Under 61441
  // bytes the title's own arithmetic would also give back a range of pages
  // that is not there (its 64 KiB rounding of the size is 0 and of the kept
  // slots is not).
  if (gone != 0)
    breach(std::format("a trim of the small chunk {:#x}+{:#x} to {} slots, which the title's release would mishandle; "
                       "its slots past those go back",
                       at, size, kept));
  const u32 n = slots_for(size);
  if (u32{kept} < n) return st.unslot(t, at + (usize{kept} << 12), n - u32{kept}, "a trim of a small chunk");
  return {};
}

std::mutex g_refusals_mu;
Refusals g_refusals;
// Refusals::held as of the last report, so a report with nothing refused and
// nothing held skips the lock.
std::atomic<bool> g_refusals_held{false};

// The title's streamed pool's use and budget, in bytes; read without its
// lock, for the log.
std::pair<u64, u64> title_use() {
  const Title& t = title();
  return {read64(t.used), read64(t.budget)};
}

}  // namespace

namespace detail {

std::string_view budget_from(u8 from) noexcept {
  switch (from) {
    case kBudgetAsked: return "asked for at launch";
    case kBudgetAuto: return "automatic for this card's memory";
    default: return "the title's own";
  }
}

Buddy::Buddy(u32 pages) : free(kMaxOrder + 1) {
  u32 at = 0;
  while (at < pages) {
    u32 order = 0;
    for (u32 k = kMaxOrder + 1; k-- > 0;)
      if (at % (u32{1} << k) == 0 && u64{at} + (u64{1} << k) <= u64{pages}) {
        order = k;
        break;
      }
    free[order].insert(at);
    at += u32{1} << order;
  }
}

std::optional<u32> Buddy::take(usize order) {
  std::optional<std::pair<usize, u32>> best;
  for (usize k = order; k <= kMaxOrder; ++k)
    if (!free[k].empty() && (!best || *free[k].begin() < best->second)) best = std::pair(k, *free[k].begin());
  if (!best) return std::nullopt;
  usize k = best->first;
  const u32 at = best->second;
  free[k].erase(at);
  while (k > order) {
    k -= 1;
    free[k].insert(at + (u32{1} << k));
  }
  return at;
}

void Buddy::give(u32 at, usize order) {
  while (order < kMaxOrder) {
    const u32 buddy = at ^ (u32{1} << order);
    if (free[order].erase(buddy) == 0) break;
    at = at < buddy ? at : buddy;
    order += 1;
  }
  free[order].insert(at);
}

std::optional<std::pair<Refused, std::optional<Refusals::Clock::duration>>> Refusals::note(Clock::time_point now,
                                                                                           Refused r) {
  const auto add_sat = [](u64 a, u64 b) { return a + b < a ? ~u64{0} : a + b; };
  // Saturating: an estimate of garbage must not wrap the sums.
  sum.budget = add_sat(sum.budget, r.budget);
  sum.budget_bytes = add_sat(sum.budget_bytes, r.budget_bytes);
  sum.room = add_sat(sum.room, r.room);
  sum.room_bytes = add_sat(sum.room_bytes, r.room_bytes);
  if (sum.budget == 0 && sum.room == 0) return std::nullopt;
  std::optional<Clock::duration> since;
  if (said) since = now > *said ? now - *said : Clock::duration::zero();
  if (since && *since < kRefusalsEvery) return std::nullopt;
  said = now;
  const Refused out = sum;
  sum = {};
  return std::pair(out, since);
}

std::string refusals_line(Refused r, std::optional<std::chrono::steady_clock::duration> since, u64 used, u64 budget,
                          std::string_view from) {
  const auto mb = [](u64 b) { return static_cast<f64>(b) / static_cast<f64>(1 << 20); };
  const std::string when =
      since ? std::format("in the last {} s", std::chrono::duration_cast<std::chrono::seconds>(*since).count())
            : std::string("since the start");
  return std::format("streamed memory: {} {} of {:.1f} MB in all for the title's budget and {} of {:.1f} MB for room in "
                     "the arena {} (in use {:.1f} MB of a {:.1f} MB budget, {}); while refused, the title may show "
                     "lower-detail or missing streamed models and textures",
                     r.budget, r.budget == 1 ? "refusal" : "refusals", mb(r.budget_bytes), r.room, mb(r.room_bytes),
                     when, mb(used), mb(budget), from);
}

std::array<u64, kCounts> take_counts(MapSizes* sizes) noexcept {
  std::array<u64, kCounts> n{};
  for (usize i = 0; i < kCounts; ++i) n[i] = g_frame[i].exchange(0, std::memory_order_relaxed);
  MapSizes window;
  for (usize i = 0; i < MapSizes::bins; ++i) {
    window.refused[i] = g_budget_bins[i].exchange(0, std::memory_order_relaxed);
    window.burst[i] = g_burst_bins[i].exchange(0, std::memory_order_relaxed);
    n[kRefusedBudget] += window.refused[i];
    window.burst_total += window.burst[i];
  }
  if (sizes) *sizes = window;
  return n;
}

std::pair<u64, usize> counted_resting() {
  const std::lock_guard guard(g_state_mu);
  return g_state ? std::pair(g_state->counted, g_state->resting.size()) : std::pair(u64{0}, usize{0});
}

u64 breaches() noexcept { return g_breaches.load(std::memory_order_relaxed); }
u64 committed_bytes() noexcept { return g_committed.load(std::memory_order_relaxed); }

void reset() {
  {
    const std::lock_guard guard(g_state_mu);
    g_state.reset();
  }
  {
    const std::lock_guard guard(g_refusals_mu);
    g_refusals = {};
  }
  g_refusals_held.store(false, std::memory_order_relaxed);
  g_installed.store(false, std::memory_order_release);
  g_title = {};
  g_in_flight = nullptr;
  g_asked.store(0, std::memory_order_relaxed);
  g_arena[0].store(0, std::memory_order_relaxed);
  g_arena[1].store(0, std::memory_order_relaxed);
  g_reserved.store(0, std::memory_order_relaxed);
  g_budget_from.store(kBudgetTitles, std::memory_order_relaxed);
  g_native_budget.store(0, std::memory_order_relaxed);
  g_burst_ceiling = 0;
  g_prefetch = 0;
  g_near_frames = g_taper_frames = 0;
  g_ready_frames = 0;
  g_reuse_slots = false;
  g_partial_hits = g_too_large = g_no_spare = g_cap_hit = 0;
  g_reuse_hits.store(0, std::memory_order_relaxed);
  for (auto& bin : g_budget_bins) bin.store(0, std::memory_order_relaxed);
  for (auto& bin : g_burst_bins) bin.store(0, std::memory_order_relaxed);
  for (auto& c : g_frame) c.store(0, std::memory_order_relaxed);
  g_breaches.store(0, std::memory_order_relaxed);
  g_committed.store(0, std::memory_order_relaxed);
}

void set_stream_options_for_tests(std::optional<bool> reuse, std::optional<bool> burst, StreamOptions options) noexcept {
  g_test_options = options;
  g_test_reuse = reuse;
  g_test_burst = burst;
}

void set_small_reserve_for_tests(std::optional<bool> on) noexcept {
  g_small_reserve_for_tests.store(on ? (*on ? 1 : 0) : -1, std::memory_order_relaxed);
}

u64 small_reserve_ceiling() noexcept { return g_native_budget.load(std::memory_order_relaxed); }

}  // namespace detail

void stream_headroom(u64 bytes, u64 heap_credit) noexcept {
  // Do not reclaim any live allocations when room falls. Future hand-outs
  // immediately return to the ordinary ceiling until the next good sample.
  // Only runtime burst admission sees this estimate. Startup pool sizing
  // and base-pool prefetch still require actual unused card headroom.
  const u64 room = bytes && heap_credit <= ~u64{0} - bytes ? bytes + heap_credit : bytes;
  g_burst_room.store(room, std::memory_order_relaxed);
  g_spare.store(bytes, std::memory_order_relaxed);
}

void set_pager_hooks(const PagerHooks& hooks) noexcept { g_hooks = hooks; }
const PagerHooks& pager_hooks() noexcept { return g_hooks; }

bool meets_window(u64 at, u64 len) noexcept {
  const u64 base = g_arena[0].load(std::memory_order_relaxed), size = g_reserved.load(std::memory_order_relaxed);
  const u64 span = len > 1 ? len : 1;
  const u64 end = at + span < at ? ~u64{0} : at + span;
  return size != 0 && at < base + size && base < end;
}

bool in_arena(usize at, usize len) noexcept {
  const usize base = g_arena[0].load(std::memory_order_relaxed), size = g_arena[1].load(std::memory_order_relaxed);
  return size != 0 && at >= base && at + len >= at && at + len <= base + size;
}

void install(const Title& where, bool (*in_flight)(usize, usize), std::optional<u64> budget) {
  // The first install's title and question stay.
  if (!g_installed.load(std::memory_order_acquire)) {
    g_title = where;
    g_in_flight = in_flight;
    g_installed.store(true, std::memory_order_release);
  }
  g_asked.store(budget.value_or(0), std::memory_order_relaxed);
}

void open(usize base, usize len) {
  const u32 pages = static_cast<u32>(len / kPage);
  g_reserved.store(len, std::memory_order_relaxed);
  g_arena[0].store(base, std::memory_order_relaxed);
  g_arena[1].store(usize{pages} * kPage, std::memory_order_relaxed);
  {
    const std::lock_guard guard(g_state_mu);
    g_state.emplace(base, pages);
  }
  lower_budget();
  if (log_cap() >= Level::Debug)
    log_text(Level::Debug, kModule,
             std::format("streamed memory: the layer's allocator serves the pager's hand-outs from this arena (both "
                         "of the pager's windows) base={:#x} len={:#x}",
                         base, usize{pages} * kPage));
  // A structure buffer made before the range was known may meet it (counted).
  if (g_hooks.rt_window_opened != nullptr) g_hooks.rt_window_opened(base, len);
}

void not_reserved(usize len) {
  log_text(Level::Error, kModule,
           std::format("streamed memory: the arena could not be reserved; the pager's windows stay unset len={:#x}",
                       len));
}

namespace {

// ---- A refused streaming thread parks (upstream #3746) ----

// A generation and a wait per kind of free, woken by free_map after it lets go of the title's lock. Separate signals
// for budget and for each class and run of small-page slots keep unrelated slot churn from waking, or starting
// again, a thread refused for budget or for the other class.
template <usize N>
struct FreeSignal {
  std::array<std::atomic<u64>, N> generations{};
  std::array<std::atomic<usize>, N> waiters{};
  std::atomic<usize> total_waiters{0};
  std::mutex mu;
  std::condition_variable cv;

  u64 epoch(usize i) const noexcept { return generations[i].load(std::memory_order_acquire); }
  void notify_up_to(usize count) {
    const usize limit = count < N ? count : N;
    if (limit == 0) return;
    for (usize i = 0; i < limit; ++i) generations[i].fetch_add(1, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (total_waiters.load(std::memory_order_relaxed) == 0) return;
    bool any = false;
    for (usize i = 0; i < limit; ++i) any = any || waiters[i].load(std::memory_order_relaxed) != 0;
    if (any) {
      { const std::lock_guard g(mu); }
      cv.notify_all();
    }
  }
  void wait(usize i, u64 epoch_seen, std::chrono::nanoseconds backoff, void (*on_enter_wait)(void*), void* context) {
    std::unique_lock g(mu);
    waiters[i].fetch_add(1, std::memory_order_relaxed);
    total_waiters.fetch_add(1, std::memory_order_seq_cst);
    if (generations[i].load(std::memory_order_acquire) == epoch_seen) {
      if (on_enter_wait != nullptr) on_enter_wait(context);
      const bool timed = submit_profile::enabled();
      const auto began = timed ? SteadyClock::now() : SteadyClock::time_point{};
      const bool freed = cv.wait_for(g, backoff, [&] {
        return generations[i].load(std::memory_order_acquire) != epoch_seen;
      });
      if (timed) {
        g_park_ns.fetch_add(nanos_since(began), std::memory_order_relaxed);
        if (freed) g_park_wakes.fetch_add(1, std::memory_order_relaxed);
        g_parks.fetch_add(1, std::memory_order_relaxed);
      }
    }
    total_waiters.fetch_sub(1, std::memory_order_relaxed);
    waiters[i].fetch_sub(1, std::memory_order_release);
  }
  usize waiting(usize i) {
    const std::lock_guard g(mu);
    return waiters[i].load(std::memory_order_seq_cst);
  }
};

// Bumped where free_map lowers the title's count: budget refusals, whole blocks and 16-slot requests wait on it.
FreeSignal<1> g_budget_free;
// Bumped per run 1 to 15 where a CPU small page gives back slots (up to its longest free run after), or where
// budget is freed (every run: a new small page can be made).
FreeSignal<detail::kMaxReusableSlots> g_cpu_slot_free;
FreeSignal<detail::kMaxReusableSlots> g_gpu_slot_free;

constexpr usize kRefusalKinds = 1 + 2 * usize{detail::kMaxReusableSlots};

usize slot_index(u32 n) noexcept { return n == 0 ? 0 : std::min<usize>(n - 1, detail::kMaxReusableSlots - 1); }
usize spin_index(detail::RefusalKind k) noexcept {
  switch (k.of) {
    case detail::RefusalKind::Of::Budget: return 0;
    case detail::RefusalKind::Of::CpuSlots: return 1 + slot_index(k.slots);
    case detail::RefusalKind::Of::GpuSlots: return 1 + detail::kMaxReusableSlots + slot_index(k.slots);
  }
  return 0;
}

struct RefusalSpin {
  u64 epoch = 0;
  u32 streak = 0;
};
thread_local std::array<RefusalSpin, kRefusalKinds> t_spin{};
thread_local bool t_spin_active = false;

std::atomic<int> g_park_for_tests{-1};

// LarpCity Neo: upstream's parking is behind LARP_NEO_PAGER_PARK=1 (off by default) until it is gated; without it a
// refusal returns at once, as in the release (the frees still bump their signals).
bool park() {
  if (const int t = g_park_for_tests.load(std::memory_order_relaxed); t >= 0) return t != 0;
  static const bool on = [] {
    char value[16];
    const DWORD n = GetEnvironmentVariableA("LARP_NEO_PAGER_PARK", value, sizeof value);
    std::string_view v = n != 0 && n < sizeof value ? std::string_view(value, n) : std::string_view();
    while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.remove_prefix(1);
    while (!v.empty() && (v.back() == ' ' || v.back() == '\t' || v.back() == '\r' || v.back() == '\n'))
      v.remove_suffix(1);
    const bool asked = v == "1" || (v.size() == 2 && _strnicmp(v.data(), "on", 2) == 0);
    log_text(Level::Info, "larp_gpu::neo",
             std::format("neo: the streaming thread parks while the stream budget is full (upstream #3746) "
                         "(LARP_NEO_PAGER_PARK, off unless 1) on={}",
                         asked));
    return asked;
  }();
  return on;
}

}  // namespace

namespace {

// alloc_map under the title's lock; `refused`: what a refusal waits for.
bool alloc_map_in(u8* map, std::optional<detail::RefusalKind>& refused) {
  const Locked t;
  const usize virtuals = map[0], physicals = map[1];
  const usize count = virtuals + physicals;
  const auto size = [&](usize i) { return field(map, i, 2); };
  // The title's estimate before any hand-out: blocks by their 64 KiB, the
  // slots of the small chunks (4 KiB each, summed in 32 bits) by the 64 KiB
  // pages they would fill together.
  u32 slot_bytes = 0;
  u64 block_bytes = 0;
  for (usize i = 0; i < count; ++i) {
    const u64 s = size(i);
    if (s + 4095 < 0x10000)
      slot_bytes += static_cast<u32>((s + 4095) & 0xF000);
    else
      block_bytes += round64k(s);
  }
  const u64 total = block_bytes + u64{(slot_bytes + 0xFFFF) & 0xFFFF'0000u};
  const u64 used = t.used(), budget = t.budget();
  const u64 ceiling = g_burst_ceiling.load(std::memory_order_relaxed);
  const u64 allowance = ceiling > budget && total <= g_max_map ? available_burst() : 0;
  const bool burst = allowance != 0;
  const u64 native = g_native_budget.load(std::memory_order_relaxed);
  u64 limit = burst ? burst_ceiling(budget, ceiling, allowance) : budget_limit_for(total, budget, native);
  // A mixed CPU/GPU map may actually need more pages than its estimate.
  // Limit its real charge too, without restricting space in the normal pool.
  if (burst && used < limit && limit - used > g_max_map)
    limit = std::max(budget, used + g_max_map);
  if (!allows_handout(used, total, total, limit, 0)) {
    // A single small chunk can fit in a page already charged to this
    // pool. Never commit a page on this path. Keep class and run checks.
    if (g_reuse_slots && count == 1 && size(0) < kBig) {
      const bool gpu = virtuals == 0;
      const std::lock_guard guard(g_state_mu);
      if (g_state) {
        if (const auto at = g_state->existing_slots(slots_for(size(0)), gpu)) {
          set_field(map, 0, 1, *at);
          std::memcpy(map + 8, map + 24, 8);
          add(gpu ? kSlotsGpu : kSlotsCpu, 1);
          g_reuse_hits.fetch_add(1, std::memory_order_relaxed);
          return true;
        }
      }
    }
    if (ceiling > budget) {
      auto& reason = total > g_max_map ? g_too_large : !burst ? g_no_spare : g_cap_hit;
      reason.fetch_add(1, std::memory_order_relaxed);
    }
    t.starve();
    refuse(kRefusedBudget, total, total, blocks_prefetch(true, total, g_max_map, ceiling > budget));
    refused = detail::RefusalKind{};
    return false;
  }
  const std::lock_guard guard(g_state_mu);
  if (!g_state) {
    breach("a resource map's hand-out before the arena was opened; it is refused");
    return false;
  }
  State& st = *g_state;
  // Blocks are charged only after all chunks succeed. Reserve their
  // charge now since separate CPU and GPU chunks can need distinct pages
  // even when the estimate counted only one. Keep legacy behavior off-mode.
  const u64 page_limit = ceiling ? limit - block_bytes : budget_limit_for(kPage, budget, native);
  usize done = 0;
  for (usize i = 0; i < count; ++i) {
    const u64 s = size(i);
    const bool gpu = i >= virtuals;
    const std::optional<usize> at =
        s < kBig ? st.slots(t, slots_for(s), gpu, page_limit, total) : st.block(round64k(s), gpu ? Kind::Gpu : Kind::Cpu);
    if (!at) break;
    set_field(map, i, 1, *at);
    done += 1;
  }
  if (done < count) {
    refused = detail::RefusalKind::for_failed_chunk(size(done), done >= virtuals);
    // What was handed out goes back, the last first; the title's count keeps
    // only what its small pages did.
    for (usize i = done; i-- > 0;) {
      const u64 s = size(i);
      const usize at = static_cast<usize>(field(map, i, 1));
      if (s < kBig)
        (void)st.unslot(t, at, slots_for(s), "a refused map's hand-out back");
      else
        (void)st.unblock(at, round64k(s), i >= virtuals ? Kind::Gpu : Kind::Cpu, "a refused map's hand-out back");
    }
    add(kRefusedMaps, 1);
    return false;
  }
  for (usize i = 0; i < count; ++i) {
    const u64 s = size(i);
    const bool gpu = i >= virtuals;
    if (s >= kBig) {
      t.set_used(t.used() + round64k(s));
      add(gpu ? kBlocksGpu : kBlocksCpu, 1);
    } else {
      add(gpu ? kSlotsGpu : kSlotsCpu, 1);
    }
  }
  t.peak();
  if (burst && t.used() > budget) {
    g_burst_bins[map_bin(total)].fetch_add(1, std::memory_order_relaxed);
    if (allowance < g_reserve.load(std::memory_order_relaxed))
      g_partial_hits.fetch_add(1, std::memory_order_relaxed);
  }
  // The title's map takes its first chunk's address as its base (whatever
  // +24 holds when the map is empty).
  std::memcpy(map + 8, map + 24, 8);
  return true;
}

// free_map under the title's lock: whether the title's count fell, and the slot runs it left.
std::pair<bool, detail::FreedSlots> free_map_in(u8* map) {
  const Locked t;
  const u64 used_before = t.used();
  detail::FreedSlots freed;
  usize virtuals = map[0];
  const usize physicals = map[1];
  u16 kept;
  std::memcpy(&kept, map + 2, 2);
  const std::lock_guard guard(g_state_mu);
  if (!g_state) {
    breach("a resource map's release before the arena was opened; nothing is given back");
    return {false, {}};
  }
  State& st = *g_state;
  // The first physical chunk, as the header says.
  const usize first_physical = virtuals;
  if (kept != 0 && virtuals != 0) {
    const usize i = virtuals - 1;
    freed.merge(trim(st, t, static_cast<usize>(field(map, i, 1)), field(map, i, 2), kept));
    virtuals -= 1;
  } else if (kept != 0) {
    breach("a map with a page count and no virtual chunk; the count is not read");
  }
  if (kept != 0 && physicals != 0)
    breach(std::format("a map with a page count and {} physical chunks: the title's release walks its chunks from the "
                       "first to one before the last, as here",
                       physicals));
  for (usize i = 0; i < virtuals + physicals; ++i) {
    const usize at = static_cast<usize>(field(map, i, 1));
    const u64 size = field(map, i, 2);
    const bool gpu = i >= first_physical;
    if (size < kBig) {
      freed.merge(st.unslot(t, at, slots_for(size), "a map's small chunk"));
      add(gpu ? kFreedSlotsGpu : kFreedSlotsCpu, 1);
      continue;
    }
    const u64 bytes = round64k(size);
    if (!st.unblock(at, bytes, gpu ? Kind::Gpu : Kind::Cpu, "a map's chunk")) continue;
    t.set_used(t.used() - bytes);
    add(gpu ? kFreedGpu : kFreedCpu, 1);
    if (gpu) texevents::unmapped(at, static_cast<usize>(bytes));
  }
  return {t.used() < used_before, freed};
}

}  // namespace

bool alloc_map(u8* map) {
  std::optional<detail::RefusalKind> refused;
  const bool ok = alloc_map_in(map, refused);
  // (After the title's lock and the state's: a park holds neither.)
  if (ok) {
    detail::reset_refusal_spin();
  } else if (refused && park()) {
    detail::backoff_refusal(*refused, detail::kRefusalBackoff);
  }
  return ok;
}

void free_map(u8* map) {
  const auto [freed_budget, slots] = free_map_in(map);
  detail::notify_freed(freed_budget, slots);
}

std::optional<std::array<u64, 3>> pressure_sample() {
  if (g_arena[1].load(std::memory_order_relaxed) == 0) return std::nullopt;
  const auto [used, budget] = title_use();
  return std::array<u64, 3>{g_refused_total.load(std::memory_order_relaxed), used, budget};
}

void band_sample(bool eligible, bool advanced, bool wider, u32 band) noexcept {
  g_band_samples.fetch_add(1, std::memory_order_relaxed);
  if (eligible) g_band_ready.fetch_add(1, std::memory_order_relaxed);
  if (advanced && band < g_advanced.size()) g_advanced[band].fetch_add(1, std::memory_order_relaxed);
  if (wider) g_wider.fetch_add(1, std::memory_order_relaxed);
}

uint32_t prefetch_step() noexcept { return g_prefetch.load(std::memory_order_relaxed); }

void present_probe(u64 compiling, u64 draws) {
  static const bool ahead = requested("LARP_MIP_PREFETCH");
  static const bool filter = requested("LARP_MIP_FILTER_SIZE");
  static const bool hysteresis = requested("LARP_MIP_HYSTERESIS");
  static const bool independent = requested("LARP_MIP_BASE_POOL");
  static const bool trace = requested("LARP_STREAM_HITCH");
  if (!ahead && !trace) return;
  thread_local NearPrefetch selector;
  // Called once by the presentation meter. Never take the allocator lock.
  const auto sample = pressure_sample();
  if (!sample) {
    selector = {};
    g_prefetch.store(0, std::memory_order_relaxed);
    return;
  }
  const auto [total, used, budget] = *sample;
  const auto now = SteadyClock::now();
  const u64 ceiling = g_burst_ceiling.load(std::memory_order_relaxed);
  const u64 allowance = ceiling > budget ? std::min(available_burst(), ceiling - budget) : 0;
  struct Previous {
    SteadyClock::time_point at;
    u64 refused, pressure, used, draws, compiling;
    u32 quiet;
  };
  const auto pressure = g_pressure_total.load(std::memory_order_relaxed);
  thread_local Previous prev{now, total, pressure, used, draws, compiling, 0};
  const u64 delta = total >= prev.refused ? total - prev.refused : 0;
  const u64 blocked = pressure >= prev.pressure ? pressure - prev.pressure : 0;
  const u32 quiet = prefetch_frames(prev.quiet, used, budget, allowance, filter ? blocked : delta, hysteresis);
  const bool full = ahead && quiet == 8;
  const u32 step = independent && ahead
                       ? selector.update(full, used, budget, g_spare.load(std::memory_order_relaxed),
                                         filter ? blocked : delta)
                       : (full ? 7u : 0u);
  const bool was_ready = prefetch_step() != 0;
  g_prefetch.store(step, std::memory_order_relaxed);
  if (step) g_ready_frames.fetch_add(1, std::memory_order_relaxed);
  if (step && step < 7) g_near_frames.fetch_add(1, std::memory_order_relaxed);
  if (step && step < 6) g_taper_frames.fetch_add(1, std::memory_order_relaxed);
  const auto elapsed = std::chrono::duration<double, std::milli>(now - prev.at).count();
  if (trace && elapsed >= 120.0)
    log_text(Level::Info, kModule,
             std::format("stream hitch: ms={:.2f} refused={} used_before_kib={} used_kib={} budget_kib={} "
                         "allowance_kib={} compiling_before={} compiling={} draws={} prefetch_before={} pressure_refusals={}",
                         elapsed, delta, prev.used >> 10, used >> 10, budget >> 10, allowance >> 10,
                         prev.compiling, compiling, draws >= prev.draws ? draws - prev.draws : 0, was_ready, blocked));
  prev = {now, total, pressure, used, draws, compiling, quiet};
}

void line(f64 frames) {
  if (g_arena[1].load(std::memory_order_relaxed) == 0) return;
  MapSizes sizes;
  const std::array<u64, kCounts> n = take_counts(&sizes);
  std::array<f64, kCounts> c{};
  for (usize i = 0; i < kCounts; ++i) c[i] = static_cast<f64>(n[i]) / frames;
  const auto mb = [](u64 b) { return static_cast<f64>(b) / static_cast<f64>(1 << 20); };
  const Refused refused{n[kRefusedBudget], n[kRefusedBudgetBytes], n[kRefusedRoom], n[kRefusedRoomBytes]};
  if (submit_profile::enabled() && frames > 0) {
    if (requested("LARP_MIP_PREFETCH")) {
      log_text(Level::Info, kModule,
               std::format("mip bands: samples={} eligible={} to1={} to2={} to3={} wider={}",
                           g_band_samples.exchange(0), g_band_ready.exchange(0), g_advanced[1].exchange(0),
                           g_advanced[2].exchange(0), g_advanced[3].exchange(0), g_wider.exchange(0)));
      log_text(Level::Info, kModule,
               std::format("mip prefetch: ready_frames={} frames={:.0f} near_only={} taper={}",
                           g_ready_frames.exchange(0, std::memory_order_relaxed), frames,
                           g_near_frames.exchange(0), g_taper_frames.exchange(0)));
    }
    const auto parks = g_parks.exchange(0, std::memory_order_relaxed);
    const auto wakes = g_park_wakes.exchange(0, std::memory_order_relaxed);
    const auto ns = g_park_ns.exchange(0, std::memory_order_relaxed);
    const auto& r = sizes.refused;
    const auto& b = sizes.burst;
    const auto partial = g_partial_hits.exchange(0, std::memory_order_relaxed);
    const auto large = g_too_large.exchange(0, std::memory_order_relaxed);
    const auto spare = g_no_spare.exchange(0, std::memory_order_relaxed);
    const auto cap = g_cap_hit.exchange(0, std::memory_order_relaxed);
    if (partial || large || spare || cap || sizes.burst_total)
      log_text(Level::Info, kModule,
               std::format("pager admission: partial_admitted={} over_map={} guard_blocked={} cap_blocked={} spare_kib={} allowance_kib={} adjusted_kib={}",
                           partial, large, spare, cap, g_spare.load(std::memory_order_relaxed) >> 10,
                           available_burst() >> 10, g_burst_room.load(std::memory_order_relaxed) >> 10));
    if (n[kRefusedBudget] || sizes.burst_total)
      log_text(Level::Info, kModule,
               std::format("pager map sizes KiB (<=256,<=512,<=1024,<=2048,<=4096,<=8192,>8192): "
                           "budget_refused=[{} {} {} {} {} {} {}] burst_admitted=[{} {} {} {} {} {} {}]",
                           r[0], r[1], r[2], r[3], r[4], r[5], r[6], b[0], b[1], b[2], b[3], b[4], b[5], b[6]));
    log_text(Level::Info, kModule,
             std::format("pager over {:.0f} frames: budget_refusals={} room_refusals={} parks={} free_wakes={} "
                         "park_thread_ms={:.3f} reused_maps={} burst_maps={} burst_room={}",
                         frames, n[kRefusedBudget], n[kRefusedRoom], parks, wakes, static_cast<f64>(ns) / 1e6,
                         g_reuse_hits.exchange(0, std::memory_order_relaxed),
                         sizes.burst_total,
                         g_burst_ceiling.load(std::memory_order_relaxed) != 0 && available_burst() != 0));
  }
  std::optional<std::pair<Refused, std::optional<SteadyClock::duration>>> said;
  if (must_note(refused, g_refusals_held.load(std::memory_order_relaxed))) {
    const std::lock_guard guard(g_refusals_mu);
    said = g_refusals.note(SteadyClock::now(), refused);
    g_refusals_held.store(g_refusals.held(), std::memory_order_relaxed);
  }
  if (said) {
    const auto [used, budget] = title_use();
    log_text(Level::Info, kModule,
             refusals_line(said->first, said->second, used, budget,
                           budget_from(g_budget_from.load(std::memory_order_relaxed))));
  }
  // The registry walk and the allocator's lock below are only for the debug
  // line: a hidden line stops no thread.
  if (log_cap() < Level::Debug) return;
  const auto [counted, resting] = counted_resting();
  const auto [used, budget] = title_use();
  u64 textures = 0, texture_bytes = 0, texture_pages = 0;
  if (g_hooks.texevents_placed_in != nullptr)
    g_hooks.texevents_placed_in(g_arena[0].load(std::memory_order_relaxed), g_arena[1].load(std::memory_order_relaxed),
                                &textures, &texture_bytes, &texture_pages);
  log_text(
      Level::Debug, kModule,
      std::format(
          "streamed memory per frame (the layer's allocator): handed out {:.1f} CPU blocks, {:.1f} GPU blocks, {:.1f} "
          "CPU slot runs, {:.1f} GPU slot runs ({:.1f} new small pages); given back {:.1f} CPU blocks, {:.1f} GPU "
          "blocks, {:.1f} CPU slot runs, {:.1f} GPU slot runs ({:.1f} small pages emptied, {:.2f} trims, {:.2f} blocks "
          "made small pages); refused {:.2f} for the budget, {:.2f} maps undone, {:.2f} for room in the arena; blocks "
          "given back under a read {:.2f} (resting now {}); now in use {:.1f} MB by its count, {:.1f} MB by the "
          "title's (g_mem_stream_pool_used, budget {:.1f} MB), arena committed {:.1f} MB ({:.1f} commits and {:.1f} "
          "decommits a frame, {:.3f} ms in them); {:.1f} asks whether a storage read writes a block, {:.3f} ms in "
          "them; textures placed in it now {} of {:.1f} MB, {:.1f} MB of that on pages that hold nothing else; loaded "
          "textures' pages given up to the system since the start {:.1f} MB; broken invariants since the start {}",
          c[kBlocksCpu], c[kBlocksGpu], c[kSlotsCpu], c[kSlotsGpu], c[kSmallPages], c[kFreedCpu], c[kFreedGpu],
          c[kFreedSlotsCpu], c[kFreedSlotsGpu], c[kSmallEmptied], c[kTrims], c[kMadeSmall], c[kRefusedBudget],
          c[kRefusedMaps], c[kRefusedRoom], c[kRested], resting, mb(counted), mb(used), mb(budget),
          mb(g_committed.load(std::memory_order_relaxed)), c[kCommits], c[kDecommits], c[kSystemNs] / 1e6,
          c[kInFlightAsks], c[kInFlightNs] / 1e6, textures, mb(texture_bytes), mb(texture_pages),
          mb(mips::given_up_bytes()), g_breaches.load(std::memory_order_relaxed)));
}

void install_hooks() {
  resource::ResourceHooks r = resource::resource_hooks();
  r.pager_in_arena = [](usize at, usize len) { return in_arena(at, len); };
  resource::set_resource_hooks(r);
  mips::MipsHooks m = mips::mips_hooks();
  m.pager_in_arena = [](usize at, usize len) { return in_arena(at, len); };
  mips::set_mips_hooks(m);
}

namespace detail {

u64 free_epoch(RefusalKind kind) noexcept {
  switch (kind.of) {
    case RefusalKind::Of::Budget: return g_budget_free.epoch(0);
    case RefusalKind::Of::CpuSlots: return g_cpu_slot_free.epoch(slot_index(kind.slots));
    case RefusalKind::Of::GpuSlots: return g_gpu_slot_free.epoch(slot_index(kind.slots));
  }
  return 0;
}

void notify_freed(bool freed_budget, FreedSlots slots) {
  if (freed_budget) {
    g_budget_free.notify_up_to(1);
    g_cpu_slot_free.notify_up_to(kMaxReusableSlots);
    g_gpu_slot_free.notify_up_to(kMaxReusableSlots);
  } else {
    g_cpu_slot_free.notify_up_to(slots.cpu_run);
    g_gpu_slot_free.notify_up_to(slots.gpu_run);
  }
}

void reset_refusal_spin() noexcept {
  if (!t_spin_active) return;
  t_spin_active = false;
  for (RefusalSpin& s : t_spin) s.streak = 0;
}

void backoff_refusal(RefusalKind kind, std::chrono::nanoseconds backoff, void (*on_enter_wait)(void*), void* context) {
  if (backoff <= std::chrono::nanoseconds::zero()) return;
  const u64 epoch = free_epoch(kind);
  RefusalSpin& spin = t_spin[spin_index(kind)];
  bool wait = false;
  if (spin.streak == 0 || spin.epoch != epoch) {
    spin.epoch = epoch;
    spin.streak = 1;
  } else {
    spin.streak = spin.streak == UINT32_MAX ? spin.streak : spin.streak + 1;
    wait = spin.streak > kRefusalSpinThreshold;
  }
  t_spin_active = true;
  if (!wait) return;
  switch (kind.of) {
    case RefusalKind::Of::Budget: g_budget_free.wait(0, epoch, backoff, on_enter_wait, context); break;
    case RefusalKind::Of::CpuSlots:
      g_cpu_slot_free.wait(slot_index(kind.slots), epoch, backoff, on_enter_wait, context);
      break;
    case RefusalKind::Of::GpuSlots:
      g_gpu_slot_free.wait(slot_index(kind.slots), epoch, backoff, on_enter_wait, context);
      break;
  }
}

usize free_waiters(RefusalKind kind) {
  switch (kind.of) {
    case RefusalKind::Of::Budget: return g_budget_free.waiting(0);
    case RefusalKind::Of::CpuSlots: return g_cpu_slot_free.waiting(slot_index(kind.slots));
    case RefusalKind::Of::GpuSlots: return g_gpu_slot_free.waiting(slot_index(kind.slots));
  }
  return 0;
}

void set_park_for_tests(std::optional<bool> park) noexcept {
  g_park_for_tests.store(park ? (*park ? 1 : 0) : -1, std::memory_order_relaxed);
}

}  // namespace detail

}  // namespace larp::gpu::pager
