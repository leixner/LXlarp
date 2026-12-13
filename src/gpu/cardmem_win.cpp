#include "larp/gpu/cardmem.h"

#include <atomic>
#include <chrono>
#include <format>
#include <mutex>

#include "env_win.h"
#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/mips.h"
#include "larp/gpu/pager.h"
#include "larp/gpu/neo_advisor.h"
#include "larp/gpu/neo_card.h"
#include "larp/gpu/texheap.h"

namespace larp::gpu::cardmem {
namespace {

constexpr std::string_view kModule = "larp_gpu::cardmem";

CardmemHooks g_hooks;

// The budget the launch asked for, in bytes; 0: the system's.
std::atomic<u64> g_asked{0};

// How long figures are held when no frame begins (a load).
constexpr std::chrono::milliseconds kHeld{50};

// The last look at the system: the frame and the time of it, what it gave,
// and the bytes of the streamed textures' heaps then.
struct Look {
  u64 frame = 0;
  std::optional<std::chrono::steady_clock::time_point> at;
  std::optional<Figures> figures;
  u64 heaps = 0;
};
std::mutex g_look_lock;
Look g_look;

// The bytes may_place allowed since the last look at the system.
std::atomic<u64> g_placed_since{0};

std::atomic<u64> g_count[kCounts];

// The texture detail the player asked for, and whether the title's band
// choice is the layer's.
std::atomic<u64> g_texture_drop{0};
std::atomic<bool> g_texture_drop_placed{false};
// The most levels ask_texture_drop takes: the bands are four, and the
// coarsest stays.
constexpr u32 kMostTextureDrop = 2;

// The alias pool's sharing by the first figures there are, then for the run:
// 0 not chosen, 1 no, 2 yes.
std::atomic<u8> g_by_budget{0};

// The figures of this frame and the streamed textures' heaps' bytes at the
// look that gave them; the system is asked at the first call of a frame (and
// after kHeld where none begins).
std::pair<std::optional<Figures>, u64> look() {
  // Before the look is kept: a later caller with a host gets its own.
  if (g_hooks.host_initialized == nullptr || !g_hooks.host_initialized()) {
    pager::stream_headroom(0);
    return {std::nullopt, 0};
  }
  const u64 frame = frame::current();
  const std::lock_guard lock(g_look_lock);
  Look& l = g_look;
  if (l.at && l.frame == frame && std::chrono::steady_clock::now() - *l.at < kHeld) return {l.figures, l.heaps};
  const u64 asked = g_asked.load(std::memory_order_relaxed);
  l.figures.reset();
  if (std::array<u64, 4> v{}; g_hooks.host_video_memory != nullptr && g_hooks.host_video_memory(&v))
    l.figures = detail::figures_of(v[0], v[1], asked);
  static const bool account_free = env::var(L"LARP_STREAM_HEAP_CREDIT") == "1";
  const auto heaps = texheap::bytes();
  l.heaps = heaps ? (*heaps)[0] : 0;
  u64 spare = 0, credit = 0;
  if (l.figures && l.figures->used < l.figures->target()) {
    const u64 room = l.figures->target() - l.figures->used;
    const u64 reserve = l.figures->reserve();
    if (room > reserve) {
      spare = room - reserve;
      if (account_free && heaps) credit = detail::heap_credit(reserve, l.heaps, (*heaps)[1]);
    }
  }
  pager::stream_headroom(spare, credit);
  if (l.figures) {
    // LarpCity Neo: the reservation (LARP_NEO_CARD_RESERVE, common/0002) and the advisor's line (common/0003).
    neo::card::looked(l.figures->system, l.figures->target());
    neo::advisor::looked(l.figures->system, l.figures->used);
  }
  g_placed_since.store(0, std::memory_order_relaxed);
  l.frame = frame;
  l.at = std::chrono::steady_clock::now();
  add(kLooks, 1);
  if (l.figures && l.figures->used > l.figures->target()) add(kLooksOver, 1);
  return {l.figures, l.heaps};
}

constexpr u64 mb(u64 b) noexcept { return b >> 20; }

}  // namespace

void set_cardmem_hooks(const CardmemHooks& hooks) noexcept { g_hooks = hooks; }
const CardmemHooks& cardmem_hooks() noexcept { return g_hooks; }

void ask(std::optional<u64> budget) {
  g_asked.store(budget.value_or(0), std::memory_order_relaxed);
  if (budget)
    log_text(Level::Info, kModule,
             std::format("card memory: budget {} MB (--card-budget); the lower of it and the system's holds",
                         *budget >> 20));
}

std::optional<Figures> figures() { return look().first; }

void ask_texture_drop(u32 levels) {
  levels = levels < kMostTextureDrop ? levels : kMostTextureDrop;
  if (g_texture_drop.exchange(levels, std::memory_order_relaxed) != levels)
    log_text(Level::Info, kModule,
             std::format("card memory: streamed textures {} levels below the title's choice", levels));
}

u32 texture_drop() noexcept { return static_cast<u32>(g_texture_drop.load(std::memory_order_relaxed)); }

namespace {

std::atomic<u64> g_band_calls{0};
std::atomic<u32> g_pressure_level{0};
std::atomic<u64> g_pressure_frame{~u64{0}};
// The controller and the refusals it has seen.
std::mutex g_pressure_lock;
Pressure g_pressure;
u64 g_refused_seen = 0;

}  // namespace

u32 band_drop(u32 band) noexcept {
  g_band_calls.fetch_add(1, std::memory_order_relaxed);
  const u32 asked = texture_drop();
  const u32 adaptive = adaptive_drop(g_pressure_level.load(std::memory_order_relaxed), band);
  return asked > adaptive ? asked : adaptive;
}

u32 pressure_level() noexcept { return g_pressure_level.load(std::memory_order_relaxed); }

void pressure_tick(u64 frame) {
  u64 last = g_pressure_frame.load(std::memory_order_relaxed);
  if (last == frame || !g_pressure_frame.compare_exchange_strong(last, frame, std::memory_order_relaxed)) return;
  const std::optional<std::array<u64, 3>> sample = pager::pressure_sample();
  if (!sample) return;
  const std::unique_lock hold(g_pressure_lock, std::try_to_lock);
  if (!hold.owns_lock()) return;
  const auto [refused_total, used, budget] = *sample;
  const u64 refused = refused_total > g_refused_seen ? refused_total - g_refused_seen : 0;
  g_refused_seen = refused_total;
  const std::optional<Figures> f = figures();
  const bool card_over = f && f->used > f->target();
  // (u128 in the Rust; a pool's bytes stay far below 2^64 / 1000.)
  const u64 pool_milli = budget == 0 ? 0 : used > ~u64{0} / 1000 ? ~u64{0} : used * 1000 / budget;
  if (frame % 600 == 0)
    log_text(Level::Debug, kModule,
             std::format("streaming pressure level={} pool_mb={} budget_mb={} refused={} card_over={} bands={}",
                         g_pressure.level, used >> 20, budget >> 20, refused, card_over,
                         g_band_calls.load(std::memory_order_relaxed)));
  if (const std::optional<u32> level = g_pressure.step(Sample{refused, pool_milli, card_over})) {
    g_pressure_level.store(*level, std::memory_order_relaxed);
    log_text(Level::Info, kModule,
             std::format("streaming pressure: far streamed textures thinned to level {} of {} (0: as the title "
                         "chooses); the nearest keep their detail longest level={} pool_mb={} budget_mb={} "
                         "refused={} card_over={}",
                         *level, kMostPressure, *level, used >> 20, budget >> 20, refused, card_over));
  }
}

void texture_drop_placed() noexcept { g_texture_drop_placed.store(true, std::memory_order_relaxed); }

std::string texture_drop_status() {
  if (g_texture_drop_placed.load(std::memory_order_relaxed)) return {};
  constexpr std::string_view kKey = "status.texture_drop_inactive";
  return std::string(g_hooks.i18n_text != nullptr ? g_hooks.i18n_text(kKey) : kKey);
}

bool may_grow(u64 bytes) {
  const auto [f, at_look] = look();
  if (!f) return true;
  u64 grown = 0;
  if (const auto b = texheap::bytes()) grown = (*b)[0] > at_look ? (*b)[0] - at_look : 0;
  return detail::may_grow_by(*f, grown, bytes);
}

bool may_place(u64 bytes) {
  const std::optional<Figures> f = figures();
  if (!f) return true;
  const bool may = detail::may_place_by(*f, g_placed_since.load(std::memory_order_relaxed), bytes);
  if (may) g_placed_since.fetch_add(bytes, std::memory_order_relaxed);
  return may;
}

bool share_pool() {
  static const std::optional<bool> asked = [] {
    const std::optional<std::string> v = env::var(L"LARP_ALIAS_SHARE");
    return detail::parse_alias_share(v ? std::optional<std::string_view>(*v) : std::nullopt);
  }();
  if (asked) return *asked;
  // By the first figures there are, and then for the run: the budget moves
  // while the title runs, and a pool laid out is not taken apart.
  if (const u8 chosen = g_by_budget.load(std::memory_order_acquire); chosen != 0) return chosen == 2;
  const std::optional<Figures> f = figures();
  if (!f) return false;
  u8 none = 0;
  const u8 mine = f->budget < detail::kShareUnder ? 2 : 1;
  if (g_by_budget.compare_exchange_strong(none, mine, std::memory_order_acq_rel)) return mine == 2;
  return none == 2;
}

void add(usize what, u64 n) noexcept { g_count[what].fetch_add(n, std::memory_order_relaxed); }

namespace detail {

std::optional<bool> parse_alias_share(std::optional<std::string_view> value) {
  static constexpr std::string_view kWords[] = {"1", "true", "on", "yes", "0", "false", "off", "no"};
  const std::optional<std::string_view> word = switches::word_in("LARP_ALIAS_SHARE", value, kWords);
  if (!word) return std::nullopt;
  return *word == "1" || *word == "true" || *word == "on" || *word == "yes";
}

std::string line_text(const std::optional<Figures>& figures, const hostmem::Account& a, u64 kept,
                      const std::optional<std::array<u64, 3>>& blocks, const std::array<u64, kCounts>& c) {
  using hostmem::Place;
  if (!figures) return "; the card's budget: the system reports no figures, so nothing is bounded";
  const Figures& f = *figures;
  std::array<u64, kClasses> by{};
  for (const auto& [pool, bytes] : a.largest(Place::Card)) by[static_cast<usize>(class_of(pool))] += bytes;
  // The kept textures are the streamed pool's cache; the heaps' free space
  // is nobody's.
  const usize demand = static_cast<usize>(Class::TitleDemand);
  kept = kept < by[demand] ? kept : by[demand];
  by[demand] -= kept;
  by[static_cast<usize>(Class::Cache)] += kept + a.free[static_cast<usize>(Place::Card)];
  u64 named = 0;
  for (const u64 b : by) named += b;
  by[static_cast<usize>(Class::Required)] += f.used > named ? f.used - named : 0;
  std::string classes;
  for (usize i = 0; i < kClasses; ++i) {
    if (i != 0) classes += ", ";
    classes += std::format("{} {}", kClassNames[i], mb(by[i]));
  }
  std::string heaps;
  if (blocks) {
    const auto& [count, pooled, all] = *blocks;
    if (pooled != count * texheap::block()) {
      heaps = std::format("; the streamed textures' heaps: {} totaling {} MB, {} MB in heaps of one texture", count,
                          mb(pooled), mb(all > pooled ? all - pooled : 0));
    } else {
      heaps = std::format("; the streamed textures' heaps: {} of {} MB, {} MB in heaps of one texture", count,
                          mb(texheap::block()), mb(all > pooled ? all - pooled : 0));
    }
  }
  const u64 target = f.target();
  return std::format(
      "; the card's budget: target {} of a budget of {}{}, the use {} it by {}; by class: {} (what no pool names is "
      "with the required){}; since the last line: {} of {} looks over the target, {} kept textures dropped for it "
      "({} MB), {} textures placed in a heap made past it, {} given a heap of their own; of {} streamed textures "
      "placed {} on 4 KiB, {} MB less than at 64 KiB",
      mb(target), mb(f.budget), f.budget < f.system ? " (--card-budget)" : "", f.used > target ? "over" : "under",
      mb(f.used > target ? f.used - target : target - f.used), classes, heaps, c[kLooksOver], c[kLooks],
      c[kKeptDropped], mb(c[kKeptDroppedBytes]), c[kPastTarget], c[kOwnHeap], c[kPlaced], c[kPlacedSmall],
      mb(c[kPlacedSmallSaved]));
}

void reset() {
  {
    const std::lock_guard lock(g_look_lock);
    g_look = Look{};
    // The sample survives pager resets for as long as look() may reuse it.
    pager::stream_headroom(0);
  }
  g_placed_since.store(0, std::memory_order_relaxed);
  g_by_budget.store(0, std::memory_order_release);
  {
    const std::lock_guard lock(g_pressure_lock);
    g_pressure = Pressure{};
    g_refused_seen = 0;
  }
  g_band_calls.store(0, std::memory_order_relaxed);
  g_pressure_level.store(0, std::memory_order_relaxed);
  g_pressure_frame.store(~u64{0}, std::memory_order_relaxed);
}

}  // namespace detail

std::string line(const hostmem::Account& a, u64 kept) {
  std::array<u64, kCounts> c{};
  for (usize i = 0; i < kCounts; ++i) c[i] = g_count[i].exchange(0, std::memory_order_relaxed);
  return detail::line_text(figures(), a, kept, texheap::blocks(), c);
}

void install() {
  mips::MipsHooks m = mips::mips_hooks();
  m.cardmem_figures = [](mips::CardFigures* out) {
    const std::optional<Figures> f = figures();
    if (!f) return false;
    *out = mips::CardFigures{f->used, f->target(), f->reserve()};
    return true;
  };
  m.cardmem_kept_dropped = [](u64 bytes) {
    add(kKeptDropped, 1);
    add(kKeptDroppedBytes, bytes);
  };
  mips::set_mips_hooks(m);
}

}  // namespace larp::gpu::cardmem
