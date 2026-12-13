// The card's memory as one budget for the whole layer: what the system
// allows, what the layer aims to stay under, and what each pool may be asked
// to give up for it (port of larp-gpu cardmem.rs).
//
// The system accounts a budget of the card's own memory to the process and
// does not refuse what goes past it: it moves the excess to the PC's memory,
// and frames take seconds until the device is removed. Nothing of the
// title's sizes itself by the host's card, so the bound is the layer's to
// keep. gpu/hostmem.h is the account of what each pool holds; this is what
// is done with it.
//
// The figures: the system's budget and use are asked once a frame and held,
// so every reader in a frame goes by the same figures. The launch may name a
// lower budget (ask).
//
// The target is the budget less a margin (Figures::target): the layer aims
// to keep the use at or under it.
//
// The classes: a pool is of one class (Class), which says what is done with
// it when the use nears the target, in this order: a cache is dropped (the
// kept mip textures; free space of the layer's heaps); what can be placed in
// the PC's memory instead is placed there (may_place); the title's own
// demand is left to the title (the player can ask for coarser streamed
// textures, ask_texture_drop); the rest is required and never refused.
//
// What was given up is counted and said with the account's line (line).
//
// The host's figures go through CardmemHooks.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <string_view>

#include "larp/core/base.h"
#include "larp/gpu/hostmem.h"

namespace larp::gpu::cardmem {

// What may be done with a pool's memory when the use nears the target, in
// the order it is done.
enum class Class : usize {
  Cache = 0,    // held to save work, made again from what the title or the layer still has: dropped first
  Placeable,    // on the card for speed, with a variant in the PC's memory
  TitleDemand,  // what the title streams, bounded by its own stream budget
  Required,     // what the title's frame cannot do without
};
inline constexpr usize kClasses = 4;
// Every class's name in the line, in Class's order.
inline constexpr std::array<std::string_view, kClasses> kClassNames = {"cache", "placeable", "the title's streaming",
                                                                       "required"};

// The class of `pool`'s memory on the card. The streamed textures are two
// classes in one pool: the kept ones are a cache, counted apart by the
// caller.
[[nodiscard]] constexpr Class class_of(hostmem::Pool pool) noexcept {
  using hostmem::Pool;
  switch (pool) {
    case Pool::Streamed:
    case Pool::Geometry: return Class::TitleDemand;
    case Pool::Copies:
    case Pool::Bind: return Class::Placeable;
    default: return Class::Required;
  }
}

// The launch names a budget of the card's memory, in bytes: it takes the
// place of the system's where it is lower. Call before the title runs.
void ask(std::optional<u64> budget);

// The least margin between the budget and the target, and the bounds of
// Figures::reserve.
inline constexpr u64 kMarginLeast = u64{160} << 20;
inline constexpr u64 kReserveLeast = u64{256} << 20;
inline constexpr u64 kReserveMost = u64{1} << 30;

// The card's memory as the layer goes by it, in bytes.
struct Figures {
  u64 budget = 0;  // the system's, or the launch's where that is lower
  u64 system = 0;  // the system's own budget
  u64 used = 0;    // the card's own memory in use, by the system's count

  // What the layer aims to stay under: the budget less a thirty-second of
  // it, at least kMarginLeast (upstream larp #5690: 163 MB instead of 327 MB
  // on a 6 GB card, whose budget does not move).
  [[nodiscard]] constexpr u64 target() const noexcept {
    const u64 margin = budget / 32 > kMarginLeast ? budget / 32 : kMarginLeast;
    return budget > margin ? budget - margin : 0;
  }
  // The free space the streamed textures' heaps are held at while the use is
  // near the target: a sixteenth of the budget, between kReserveLeast and
  // kReserveMost.
  [[nodiscard]] constexpr u64 reserve() const noexcept {
    const u64 r = budget / 16;
    return r < kReserveLeast ? kReserveLeast : r > kReserveMost ? kReserveMost : r;
  }
};

// The card's memory as the layer goes by it this frame; none: the system
// reports no figures, or no host is made yet.
[[nodiscard]] std::optional<Figures> figures();

// The player's texture detail: `levels` below the title's choice (0 to 2).
void ask_texture_drop(u32 levels);
// The levels below the title's choice; read at every band the title chooses.
[[nodiscard]] u32 texture_drop() noexcept;
// The title's band choice is the layer's: ask_texture_drop reaches it.
void texture_drop_placed() noexcept;
// The texture detail's line for the menu: empty when it takes effect.
[[nodiscard]] std::string texture_drop_status();

// Streaming pressure (upstream larp #5690, the first part of #4495): once a
// frame the layer reads the streamed pool's refusals and fill and whether the
// card is past its target, and thins the title's far streamed textures by a
// level of 0 (as the title chooses) to kMostPressure; the nearest keep their
// detail longest.
inline constexpr u32 kMostPressure = 4;
// The card past its target alone raises the level to at most this, so near
// bands keep their detail; refusals may still go higher.
inline constexpr u32 kCardOverMost = 2;
// Pressed frames in a row to raise a level; calm frames to lower one (doubled
// per bounce); a raise this soon after a lowering is a bounce; bounces kept.
inline constexpr u32 kRaiseFrames = 8;
inline constexpr u32 kLowerFrames = 450;
inline constexpr u32 kBounceFrames = 300;
inline constexpr u32 kMostBounces = 3;

// Levels below the title's choice for `band` (0 the farthest) at pressure
// `level`: far bands first, every band at the most.
[[nodiscard]] constexpr u32 adaptive_drop(u32 level, u32 band) noexcept {
  const u32 farthest = band <= 1 ? 1 : 0;
  switch (level) {
    case 0: return 0;
    case 1: return farthest;
    case 2: return band <= 2 ? 1 : 0;
    case 3: return 1 + farthest;
    default: return 2;  // the most the texture detail takes
  }
}

// One frame's reading of the streamed pool.
struct Sample {
  u64 refused = 0;     // hand-outs refused since the last frame
  u64 pool_milli = 0;  // the pool's use, in thousandths of its budget
  bool card_over = false;
};

// The controller: raises fast while pressed, lowers slowly while calm.
struct Pressure {
  u32 level = 0;
  u32 hot = 0;
  u32 calm = 0;
  u32 bounces = 0;
  u32 since_lower = ~u32{0};

  // A frame's sample: the new level when it changes.
  constexpr std::optional<u32> step(const Sample& s) noexcept {
    if (since_lower != ~u32{0}) ++since_lower;
    const bool card_pressed = s.card_over && level < kCardOverMost;
    if (s.refused > 0 || card_pressed) {
      calm = 0;
      ++hot;
      if (hot >= kRaiseFrames && level < kMostPressure) {
        hot = 0;
        if (since_lower <= kBounceFrames) bounces = bounces + 1 < kMostBounces ? bounces + 1 : kMostBounces;
        ++level;
        return level;
      }
      return std::nullopt;
    }
    hot = 0;
    if (s.pool_milli >= 900 || (s.card_over && level <= kCardOverMost)) {
      calm = 0;
      return std::nullopt;
    }
    ++calm;
    if (level > 0 && calm >= (kLowerFrames << bounces)) {
      calm = 0;
      --level;
      since_lower = 0;
      if (level == 0 && bounces > 0) --bounces;
      return level;
    }
    return std::nullopt;
  }
};

// The levels below the title's choice for `band`: the texture detail's, or
// the pressure's where that is more (the title's band hook reads it).
[[nodiscard]] u32 band_drop(u32 band) noexcept;
// Steps the pressure once for `frame` (frame.cpp's wait, at a frame's start;
// later calls for the same frame, or while another steps it, do nothing).
void pressure_tick(u64 frame);
// The pressure's level now.
[[nodiscard]] u32 pressure_level() noexcept;

// Whether the streamed textures' heaps may grow by `bytes`: the use, with
// what those heaps grew by since the frame's look, stays at or under the
// target. With no figures, they may.
[[nodiscard]] bool may_grow(u64 bytes);
// Whether a copy of title memory of `bytes` may be made in the card's memory
// instead of the PC's: with it the use stays under four fifths of the
// budget. What was allowed since the frame's look is counted with the use.
[[nodiscard]] bool may_place(u64 bytes);
// Whether the host copies of the title's alias pool share memory as the
// title's resources share pages: on a card whose budget is under 10 GiB;
// LARP_ALIAS_SHARE=1 or 0 (also true/on/yes or false/off/no) says it for the run.
[[nodiscard]] bool share_pool();

// What was given up and what went past the target, since the last line.
inline constexpr usize kLooks = 0, kLooksOver = 1;
// Kept textures dropped for the target, and their bytes.
inline constexpr usize kKeptDropped = 2, kKeptDroppedBytes = 3;
// Textures placed in a heap made past the target, and textures larger than a
// heap, given one of their own.
inline constexpr usize kPastTarget = 4, kOwnHeap = 5;
// Streamed textures placed; those of them placed on 4 KiB, and the bytes
// that took less than the default alignment would have.
inline constexpr usize kPlaced = 6, kPlacedSmall = 7, kPlacedSmallSaved = 8;
inline constexpr usize kCounts = 9;

// Counts `n` of `what` (one of the constants above).
void add(usize what, u64 n) noexcept;

// The budget's part of the account's line, with `kept` bytes of kept
// textures and the account `a`; the counts are since the last call.
[[nodiscard]] std::string line(const hostmem::Account& a, u64 kept);

struct CardmemHooks {
  // host::host_if_initialized().is_some().
  bool (*host_initialized)() = nullptr;
  // Host::video_memory: {budget, use, ..} of the card's own memory (null or
  // false: the system reports none).
  bool (*host_video_memory)(std::array<u64, 4>* out) = nullptr;
  // larp_core::i18n::text (null: the key).
  std::string_view (*i18n_text)(std::string_view key) = nullptr;
};
void set_cardmem_hooks(const CardmemHooks& hooks) noexcept;
[[nodiscard]] const CardmemHooks& cardmem_hooks() noexcept;

// Fills cardmem's entries of the mips hook table.
void install();

namespace detail {

// Part of the texture reserve can already be present in allocated heaps.
// This is an estimate, never a claim that a particular placement will fit.
// Discount fragmentation and keep at least half the reserve outside heaps.
constexpr u64 heap_credit(u64 reserve, u64 heaps, u64 taken) noexcept {
  if (!heaps || !taken || taken >= heaps) return 0;
  const u64 half = (heaps - taken) / 2;
  const u64 cap = reserve / 2 < (u64{192} << 20) ? reserve / 2 : (u64{192} << 20);
  return (half < cap ? half : cap) & ~u64{0xffff};
}
// The budget under which the alias pool's host copies share memory.
inline constexpr u64 kShareUnder = u64{10} << 30;
// The figures from what the system gave and the launch asked (0: nothing).
[[nodiscard]] constexpr Figures figures_of(u64 system, u64 used, u64 asked) noexcept {
  return Figures{asked == 0 ? system : (system < asked ? system : asked), system, used};
}
// may_grow's and may_place's rules on figures.
[[nodiscard]] constexpr bool may_grow_by(const Figures& f, u64 grown, u64 bytes) noexcept {
  return f.used + grown + bytes <= f.target();
}
[[nodiscard]] constexpr bool may_place_by(const Figures& f, u64 placed_since, u64 bytes) noexcept {
  return f.used + placed_since + bytes <= f.budget / 10 * 8;
}
// line()'s text: `blocks` is texheap::blocks(), `c` the counts taken.
[[nodiscard]] std::string line_text(const std::optional<Figures>& figures, const hostmem::Account& a, u64 kept,
                                    const std::optional<std::array<u64, 3>>& blocks, const std::array<u64, kCounts>& c);
// LARP_ALIAS_SHARE's value (none: unset): the switch words, any case, blanks around them ignored; none (the
// budget decides) for unset, blank and any other value, the last with a warning (upstream larp #5653).
[[nodiscard]] std::optional<bool> parse_alias_share(std::optional<std::string_view> value);
// Forgets the frame's look and the alias pool's choice (tests).
void reset();
}  // namespace detail

}  // namespace larp::gpu::cardmem
