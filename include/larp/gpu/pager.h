// The layer's allocator of streamed memory, in place of the title's pager
// (pager.rs).
//
// The title's pager hands streamed resources address ranges in two windows
// (A for the CPU, B for the GPU) and maps pool pages under them. Here the
// windows are one arena of ordinary title memory, and nothing is mapped or
// unmapped in it: the front end replaces the pager's entry points whole and
// they call this module. The pager's init publishes the arena as both
// windows.
//
// The arena: a reservation of the window's size, made by the runtime. Its
// pages are committed where the title's pager mapped pool pages and
// decommitted where it unmapped them: a block's first pages, as many as its
// chunk's size rounded to 64 KiB, and a small page, at the hand-out; all of
// them when the block or the emptied small page goes back to the free ones
// (one a storage read still writes: when it leaves its rest).
//
// The shapes, as the title's pager hands them out:
// - A chunk of over 61441 bytes gets a block of its own: 64 KiB pages, a
//   power of two of them, aligned to the block's size, from a buddy
//   allocator over the arena's pages; the lowest free address that fits.
// - A smaller chunk gets 4 KiB slots in a small page (one 64 KiB page of 16
//   slots); a chunk of the CPU and one of the GPU never share a page. The
//   first run of free slots that fits is taken, in the lowest page that has
//   one.
// - A map with a page count gives back all of its last virtual chunk but its
//   first slots.
//
// The budget: the title's counter of the pool's use is kept as the title's
// pager keeps it, under the title's own lock. A map whose estimate does not
// fit under the title's budget is refused and sets the title's starved flag;
// a new small page is refused when the counter stands at the budget.
//
// Reads in flight: a block or an emptied small page that a storage read the
// layer serves still writes rests until it does not.
//
// Checks: every hand-out is taken from free space only; every release is
// checked against what is live there, and one that does not match is refused
// and said loudly.
#pragma once

#include <array>
#include <chrono>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::pager {

// The pager's page.
inline constexpr usize kPage = usize{64} << 10;

// Where the title keeps what the allocator works with: addresses in its
// image.
struct Title {
  // The pager's lock and the title's functions that take and give it
  // (`fn(&lock)`).
  usize lock = 0;
  usize lock_fn = 0;
  usize unlock_fn = 0;
  // The pool's use and budget (eight bytes each), the starved flag (a byte)
  // and the peak of the use (eight bytes).
  usize used = 0;
  usize budget = 0;
  usize starved = 0;
  usize peak = 0;
  // The category budgets: kCategories of eight bytes each.
  usize categories = 0;
};

// Whether any of [at, at + len) lies in the address range of streamed
// memory: the reservation published as the pager's windows (false before
// open).
[[nodiscard]] bool meets_window(u64 at, u64 len) noexcept;
// Whether [at, at + len) lies in the arena (none before open).
[[nodiscard]] bool in_arena(usize at, usize len) noexcept;

// The front end replaced the pager's entry points; `title` is where the
// title keeps its lock and counters, `in_flight` whether a storage read
// still writes a range, `budget` the pool budget the launch asked for in
// place of the title's. Call before the title runs.
void install(const Title& title, bool (*in_flight)(usize at, usize len), std::optional<u64> budget);

// The arena [base, base + len) was reserved (in place of the pager's init):
// hand-outs come from it from now on.
void open(usize base, usize len);
// The arena of `len` bytes could not be reserved: the pager's windows stay
// unset (said).
void not_reserved(usize len);

// In place of the pager's hand-out for a resource map: every chunk of the
// map gets its memory (the destination of each written in the map, the map's
// base the first chunk's), or none does. True if they did. `map` is the
// title's resource map (the count of virtual chunks at +0, of physical ones
// at +1, the base at +8, the chunks of 24 bytes {source, destination, size}
// from +16), alive and the caller's for the call.
[[nodiscard]] bool alloc_map(u8* map);
// In place of the pager's release of a resource map: the map's chunks go
// back, but with a page count at +2 the last virtual chunk keeps its first
// slots of that count (as a small page).
void free_map(u8* map);

// The allocator's frame line, in every build.
void line(f64 frames);
void present_probe(u64 compiling, u64 draws);
[[nodiscard]] uint32_t prefetch_step() noexcept;
void band_sample(bool eligible, bool advanced, bool wider, u32 band) noexcept;

// The streamed pool as cardmem's streaming pressure reads it: hand-outs
// refused since the start, and the title's pool use and budget in bytes. None
// before the arena is open (upstream larp #5690).
[[nodiscard]] std::optional<std::array<u64, 3>> pressure_sample();

// Pass the latest card-memory headroom after the renderer's margin and
// cache reserve. No driver query or card-memory lock on a title allocation.
void stream_headroom(u64 bytes, u64 heap_credit = 0) noexcept;

struct PagerHooks {
  // host::host()'s adapter_memory() (null, or no host: 0).
  u64 (*host_adapter_memory)() = nullptr;
  // pieces::released(address, len) and rt::released(address, len).
  void (*pieces_released)(usize address, usize len) = nullptr;
  void (*rt_released)(usize address, usize len) = nullptr;
  // rt::window_opened(base, len).
  void (*rt_window_opened)(u64 base, u64 len) = nullptr;
  // texevents::placed_in(base, len): the textures placed there, their bytes
  // and the bytes of them on pages that hold nothing else (the frame line).
  void (*texevents_placed_in)(u64 base, u64 len, u64* textures, u64* bytes, u64* pages) = nullptr;
};
void set_pager_hooks(const PagerHooks& hooks) noexcept;
[[nodiscard]] const PagerHooks& pager_hooks() noexcept;

// Fills the hooks of the modules that call into this one: ResourceHooks' and
// MipsHooks' pager_in_arena. (The module's own install(title, ...) is the
// front end's.)
void install_hooks();

namespace detail {
// Only the initial size exclusion is policy. Real charge failures, lack of
// arena room and every ordinary budget failure still stop prefetch.
constexpr bool blocks_prefetch(bool initial, u64 bytes, u64 max_map, bool burst_configured) noexcept {
  return !initial || !burst_configured || bytes <= max_map;
}
// Leave room for normal demand inside the pool and its guarded allowance.
// Wait for eight quiet frames before resuming the earlier distance bands.
constexpr u32 prefetch_frames(u32 quiet, u64 used, u64 budget, u64 allowance, u64 refused,
                              bool hysteresis = false) noexcept {
  // Resume only above the high watermark. Never go below the old stop threshold.
  const u64 margin = (hysteresis && quiet < 8 ? u64{48} : u64{32}) << 20;
  if (!budget || allowance < margin || refused || (used > budget && used - budget > allowance - margin)) return 0;
  return quiet < 8 ? quiet + 1 : 8;
}


// Only the selector reads this state. No allocation, budget, or mapping
// decision uses it. Step 7 includes the outer band, steps 1..6 are near only.
struct NearPrefetch {
  u32 quiet = 0, step = 0;
  constexpr u32 update(bool full, u64 used, u64 budget, u64 spare, u64 refusals) noexcept {
    constexpr u64 mib = u64{1} << 20;
    if (full) {
      quiet = 0;
      return step = 7;
    }
    const u64 pool = budget > used ? budget - used : 0;
    // Never smooth over an allocation failure, missing budget or exhausted pool.
    if (refusals || pool < 8 * mib || spare < 64 * mib) {
      quiet = 0;
      return step = 0;
    }
    if (pool >= 32 * mib && spare >= 96 * mib) {
      if (quiet < 4) ++quiet;
      if (step || quiet == 4) return step = 6;
    } else {
      quiet = 0;
    }
    // A soft loss of headroom tapers the near extension over six frames.
    if (step) --step;
    return step;
  }
};

inline constexpr usize kSlot = usize{4} << 10;
// The smallest chunk that gets a block of its own.
inline constexpr u64 kBig = 61442;
// Orders of the buddy allocator: blocks of 1 to 2^kMaxOrder pages.
inline constexpr usize kMaxOrder = 20;
// The title's streaming categories, each with a budget of its own.
inline constexpr usize kCategories = 10;

// The least automatic pool budget (upstream larp #5690): a third of a 6 GB
// card's budget is too little for the title's streamed pool.
inline constexpr u64 kAutoFloor = u64{2400} << 20;

// The pool budget to lower the title's to: the launch's own where it asked
// for one, else, on a card whose dedicated memory is under 10 GiB, a third
// of the smaller of that and the process's current card budget, at least
// kAutoFloor, else none.
[[nodiscard]] constexpr u64 auto_stream_budget(u64 asked, u64 process_budget, u64 physical) noexcept {
  if (asked != 0) return asked;
  if (physical == 0 || physical >= (u64{10} << 30)) return 0;
  const u64 third = ((process_budget < physical ? process_budget : physical) / 3) & ~u64{0xFFFF};
  if (third == 0) return 0;
  return third > kAutoFloor ? third : kAutoFloor;
}

inline constexpr u8 kBudgetTitles = 0, kBudgetAsked = 1, kBudgetAuto = 2;
// Where the budget came from, in words, for the refusal line.
[[nodiscard]] std::string_view budget_from(u8 from) noexcept;

// ---- A small reserve past a lowered budget (upstream #4097, behind LARP_NEO_STREAM_SMALL_RESERVE=1, off) ----

// The largest hand-out the reserve is for: 64 KiB small pages, UI and map tiles, the phone gallery's 213 KiB
// thumbnails; large world textures and geometry stay strictly under the lowered budget.
inline constexpr u64 kSmallReserveMaxAlloc = u64{256} << 10;
// The headroom above a lowered budget kept for those, never past the title's own budget.
inline constexpr u64 kSmallReserveBytes = u64{128} << 20;
// Only the auto-budget experiment uses the larger per-map allowance.
inline constexpr u64 kBurstMaxMap = u64{2} << 20;
inline constexpr u64 kBurstBytes = u64{64} << 20;
inline constexpr u64 kBurstGuard = u64{256} << 20;

[[nodiscard]] constexpr u64 burst_ceiling(u64 budget, u64 own, u64 allowance = kBurstBytes) noexcept {
  if (own <= budget) return 0;
  return own - budget < allowance ? own : budget + allowance;
}
// Spare already excludes the card margin and the texture heap reserve.
// Cap the total burst (not each request) at the remaining whole pages.
constexpr u64 burst_allowance(u64 spare, u64 reserve, bool adaptive) noexcept {
  if (spare <= kBurstGuard) return 0;
  const u64 safe = (spare - kBurstGuard) & ~u64{0xffff};
  return safe >= reserve ? reserve : (adaptive ? safe : 0);
}
struct StreamOptions {
  bool wide = false, large = false, raised = false, adaptive = false;
  u64 pool_mb = 0;
  u64 max_map_mb = 0;
};
[[nodiscard]] constexpr u64 raised_pool(u64 base, u64 own, u64 process, u64 physical, u64 spare, u64 reserve,
                                        u64 target_mb = 2800) noexcept {
  const u64 clamped_mb = target_mb > 3600 ? 3600 : (target_mb ? target_mb : 2800);
  const u64 target = clamped_mb << 20;
  if (!base || base >= target || own <= target || physical < (u64{7680} << 20) || process < (u64{6400} << 20))
    return base;
  return spare >= target - base + reserve + kBurstGuard ? target : base;
}
void set_stream_options_for_tests(std::optional<bool> reuse, std::optional<bool> burst, StreamOptions options = {}) noexcept;

// The ceiling the reserve may reach (the title's own budget, `own`): only for a budget asked for at launch
// (--stream-budget) with the process's card budget known; an automatic budget or an unknown card budget has none.
[[nodiscard]] constexpr u64 small_reserve_native_ceiling(u8 from, u64 own, u64 process_budget) noexcept {
  return from == kBudgetAsked && process_budget > 0 ? own : 0;
}
// The budget a hand-out of `bytes` goes by: a small one's may reach kSmallReserveBytes past a lowered `budget`
// (never past `native`, 0: no reserve), a large one's is `budget`.
[[nodiscard]] constexpr u64 budget_limit_for(u64 bytes, u64 budget, u64 native) noexcept {
  if (bytes <= kSmallReserveMaxAlloc && native > budget) {
    const u64 raised = budget + kSmallReserveBytes < budget ? ~u64{0} : budget + kSmallReserveBytes;
    return raised < native ? raised : native;
  }
  return budget;
}
// Whether a hand-out of `alloc_bytes` charging `charge_bytes` fits over `used`.
[[nodiscard]] constexpr bool allows_handout(u64 used, u64 alloc_bytes, u64 charge_bytes, u64 budget,
                                            u64 native) noexcept {
  const u64 after = used + charge_bytes < used ? ~u64{0} : used + charge_bytes;
  return after <= budget_limit_for(alloc_bytes, budget, native);
}

// The longest run of free slots in a small page's bitmap: its start and
// length.
[[nodiscard]] constexpr std::pair<u32, u32> longest_free(u16 used) noexcept {
  std::pair<u32, u32> best{0, 0};
  u32 at = 0, run = 0;
  for (u32 slot = 0; slot < 16; ++slot) {
    if (((used >> slot) & 1) == 0) {
      if (run == 0) at = slot;
      run += 1;
      if (run > best.second) best = {at, run};
    } else {
      run = 0;
    }
  }
  return best;
}

// The first run of `n` free slots (1 to 16) in a small page's bitmap.
[[nodiscard]] constexpr std::optional<u32> first_fit(u16 used, u32 n) noexcept {
  const u16 mask = static_cast<u16>((u32{1} << n) - 1);
  for (u32 slot = 0; slot <= 16 - n; ++slot)
    if ((used & static_cast<u16>(mask << slot)) == 0) return slot;
  return std::nullopt;
}

// The buddy allocator over the arena's pages: free blocks by order, each at
// a page aligned to its size.
struct Buddy {
  std::vector<std::set<u32>> free;

  explicit Buddy(u32 pages);
  // A block of 2^`order` pages: the lowest free one that fits.
  [[nodiscard]] std::optional<u32> take(usize order);
  void give(u32 at, usize order);
};

// The order of the block for `bytes`: the power of two of pages that holds
// them.
[[nodiscard]] constexpr usize order_for(u64 bytes) noexcept {
  u64 pages = bytes / kPage + (bytes % kPage != 0 ? 1 : 0);
  if (pages < 1) pages = 1;
  usize order = 0;
  while ((u64{1} << order) < pages) ++order;
  return order;
}

[[nodiscard]] constexpr u64 round64k(u64 bytes) noexcept { return (bytes + 0xFFFF) & ~u64{0xFFFF}; }

// The slots of a small chunk of `size` bytes; a chunk of no bytes takes one,
// so that its address is its own.
[[nodiscard]] constexpr u32 slots_for(u64 size) noexcept {
  const u64 n = (size + 4095) >> 12;
  return static_cast<u32>(n < 1 ? 1 : n > 16 ? 16 : n);
}

// A resting block: first page, order and committed pages.
using Resting = std::tuple<u32, usize, u32>;
// Settles resting blocks in place, keeping the vector's allocation:
// `written(page, order)` says whether a read still writes one, and
// `release(page, order, committed)` takes each that none does.
template <class Written, class Give>
void settle_resting(std::vector<Resting>& resting, Written&& written, Give&& release) {
  usize i = 0;
  while (i < resting.size()) {
    const auto [page, order, committed] = resting[i];
    if (written(page, order)) {
      i += 1;
    } else {
      // Resting ranges are independent; their order does not matter.
      resting[i] = resting.back();
      resting.pop_back();
      release(page, order, committed);
    }
  }
}

// The shortest time between two INFO lines of refused hand-outs.
inline constexpr std::chrono::seconds kRefusalsEvery{60};

// Hand-outs refused for the title's budget and for room in the arena: how
// many, and the bytes they asked for.
struct Refused {
  u64 budget = 0;
  u64 budget_bytes = 0;
  u64 room = 0;
  u64 room_bytes = 0;
  friend constexpr bool operator==(const Refused&, const Refused&) = default;
};

// Hand-outs refused since the last INFO line about them.
struct Refusals {
  using Clock = std::chrono::steady_clock;
  // When the last line was said; none before the first.
  std::optional<Clock::time_point> said;
  Refused sum;

  // Adds the refusals of one report. Returns the refusals to say now and the
  // time since the last line (none for the first), at most once a
  // kRefusalsEvery; the sums start again from zero once said.
  [[nodiscard]] std::optional<std::pair<Refused, std::optional<Clock::duration>>> note(Clock::time_point now, Refused r);
  // Whether refusals are summed but not said yet.
  [[nodiscard]] bool held() const noexcept { return sum != Refused{}; }
};

// Whether a report must take the refusals' lock: it has refusals (or their
// bytes) to add, or some are held for a later line.
[[nodiscard]] constexpr bool must_note(Refused r, bool held) noexcept { return held || r != Refused{}; }

// The INFO line of the refusals `r` said `since` the last (none: since the
// start), with the title's pool's use and budget in bytes and where the
// budget came from.
[[nodiscard]] std::string refusals_line(Refused r, std::optional<std::chrono::steady_clock::duration> since, u64 used,
                                        u64 budget, std::string_view from);

// Per-frame counts.
inline constexpr usize kBlocksCpu = 0, kBlocksGpu = 1, kSlotsCpu = 2, kSlotsGpu = 3, kFreedCpu = 5, kFreedGpu = 6,
                       kFreedSlotsCpu = 7, kFreedSlotsGpu = 8, kSmallPages = 10, kSmallEmptied = 11, kMadeSmall = 12,
                       kTrims = 13, kRefusedBudget = 14, kRefusedMaps = 15, kRefusedRoom = 16, kRested = 21,
                       kCommits = 22, kDecommits = 23, kSystemNs = 24, kInFlightAsks = 25, kInFlightNs = 26,
                       kRefusedBudgetBytes = 27, kRefusedRoomBytes = 28, kCounts = 29;

// The frame's counts, taken (they start again from zero).
struct MapSizes {
  static constexpr usize bins = 7;
  std::array<u64, bins> refused{}, burst{};
  u64 burst_total = 0;
};
[[nodiscard]] constexpr usize map_bin(u64 bytes) noexcept {
  if (bytes <= kSmallReserveMaxAlloc) return 0;
  if (bytes <= (u64{512} << 10)) return 1;
  if (bytes <= (u64{1} << 20)) return 2;
  if (bytes <= kBurstMaxMap) return 3;
  if (bytes <= (u64{4} << 20)) return 4;
  return bytes <= (u64{8} << 20) ? 5 : 6;
}
[[nodiscard]] std::array<u64, kCounts> take_counts(MapSizes* sizes = nullptr) noexcept;
// What is handed out by the allocator's own count, and the blocks resting.
[[nodiscard]] std::pair<u64, usize> counted_resting();
// The invariants broken since the start, and the arena's bytes committed.
[[nodiscard]] u64 breaches() noexcept;
[[nodiscard]] u64 committed_bytes() noexcept;
// As before install and open (tests).
void reset();
// LARP_NEO_STREAM_SMALL_RESERVE as tests want it (none: the switch).
void set_small_reserve_for_tests(std::optional<bool> on) noexcept;
// The ceiling the small reserve goes by now (0: none).
[[nodiscard]] u64 small_reserve_ceiling() noexcept;

// ---- A refused streaming thread parks (upstream #3746, behind LARP_NEO_PAGER_PARK=1, off by default) ----

// The longest run of slots an already-charged small page can give: a 16-slot request (61441 bytes) always needs a
// fresh 64 KiB page, and so waits on the budget rather than on slots.
inline constexpr u32 kMaxReusableSlots = 15;
// Refusals of one kind in a row on one thread, with no matching free, before the thread parks: short bursts (a title
// probing sizes) return at once.
inline constexpr u32 kRefusalSpinThreshold = 16;
// The longest one park lasts, when no matching free comes sooner.
inline constexpr std::chrono::milliseconds kRefusalBackoff{1};

// The longest run of free slots a free left in the small pages it touched, of the CPU's and of the GPU's.
struct FreedSlots {
  u32 cpu_run = 0;
  u32 gpu_run = 0;
  [[nodiscard]] static constexpr FreedSlots single(bool gpu, u32 run) noexcept {
    return gpu ? FreedSlots{0, run} : FreedSlots{run, 0};
  }
  constexpr void merge(FreedSlots other) noexcept {
    cpu_run = cpu_run > other.cpu_run ? cpu_run : other.cpu_run;
    gpu_run = gpu_run > other.gpu_run ? gpu_run : other.gpu_run;
  }
};

// What a refused request waits for: budget (a whole block, or a fresh small page), or a run of `slots` free slots
// (1 to 15) in a CPU or GPU small page.
struct RefusalKind {
  enum class Of : u8 { Budget, CpuSlots, GpuSlots };
  Of of = Of::Budget;
  u32 slots = 0;
  [[nodiscard]] static constexpr RefusalKind for_failed_chunk(u64 size, bool gpu) noexcept {
    if (size >= kBig) return {};
    const u32 n = slots_for(size);
    if (n > kMaxReusableSlots) return {};
    return {gpu ? Of::GpuSlots : Of::CpuSlots, n};
  }
  friend constexpr bool operator==(const RefusalKind&, const RefusalKind&) = default;
};

// The generation of the free signal `kind` waits on.
[[nodiscard]] u64 free_epoch(RefusalKind kind) noexcept;
// What a free gives: budget (every signal: a new small page can be made too), else the slot runs it left.
void notify_freed(bool freed_budget, FreedSlots slots);
// A hand-out succeeded: this thread's refusal streaks start again.
void reset_refusal_spin() noexcept;
// A refusal of `kind` on this thread: past kRefusalSpinThreshold of them in a row with no matching free since, the
// thread waits up to `backoff` for one (`on_enter_wait` runs as it is about to wait, under the signal's lock).
void backoff_refusal(RefusalKind kind, std::chrono::nanoseconds backoff, void (*on_enter_wait)(void*) = nullptr,
                     void* context = nullptr);
// Threads waiting on `kind`'s signal now (read under the signal's lock: a thread that ran its `on_enter_wait` is
// counted until it has stopped waiting).
[[nodiscard]] usize free_waiters(RefusalKind kind);
// LARP_NEO_PAGER_PARK as tests want it (none: the switch).
void set_park_for_tests(std::optional<bool> park) noexcept;

}  // namespace detail

}  // namespace larp::gpu::pager
