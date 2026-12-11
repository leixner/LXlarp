// Skipping the title's Bink movies (`LARP_SKIP_BINK`, `LARP_SKIP_INTRO`):
// port of larp-hle modules/bink.rs (synced to the released source 06c7b857).
//
// The title's own Bink DLL stays loaded and opens every movie as before, but a
// movie that is skipped is put on its last frame before its first one is shown
// and no frame of it is decoded, so the title's own end-of-movie check ends it
// at once. Off unless asked for: `LARP_SKIP_BINK=1` skips movies that do not
// loop (logos, intros), `LARP_SKIP_BINK=all` skips looping ones too (menu
// backgrounds, which then stay dark). `LARP_SKIP_INTRO=1` skips only the
// intro, straight to the menu (the first movie, when its size and length match
// the intro's 3840x2160 / 450 frames; no later movie is skipped).
//
// Only the nine exports a player loop calls on an open movie are wrapped; they
// all take the movie first and at most three integer or pointer arguments.
// Imports bound by the loader are wrapped (`SkipMovies`): those of the
// executable and its DLLs at startup, and those of DLLs the title loads later.
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

#include "larp/core/base.h"
#include "larp/loader/resolve.h"

namespace larp::hle::bink {

// Which movies are skipped.
enum class Mode : u8 {
  Off = 0,
  // Movies that play once.
  NotLooping = 1,
  // Every movie, including looping ones.
  All = 2,
  // Only the intro (first movie, 3840x2160, 450 frames).
  Intro = 3,
};

// The start of the player's movie structure (`HBINK` points at it).
struct Movie {
  u32 width = 0;
  u32 height = 0;
  u32 frames = 0;
  // The frame shown now, from 1.
  u32 frame_num = 0;
  u32 last_frame_num = 0;
  u32 frame_rate = 0;
  u32 frame_rate_div = 0;
  u32 read_error = 0;
  u32 open_flags = 0;
};
static_assert(offsetof(Movie, open_flags) == 0x20);

// `open_flags`: the movie starts over after its last frame.
inline constexpr u32 kWillLoop = 0x80;

// The address an import of `dll!name` found at `address` is bound to:
// a wrapper when movies are skipped and it is a wrapped Bink export of the
// one Bink DLL the wrappers serve (the first one bound; every export of
// another passes through, so no wrapper calls into a second DLL).
[[nodiscard]] uptr wrap(std::string_view dll, std::string_view name, uptr address);

// Lets go of `dll` if it is the Bink DLL the wrappers serve, before it is
// unloaded (a late load that failed): its exports are dropped, wrapper calls
// already running are waited for, its movies forgotten, and the next Bink DLL
// bound is served instead. Any other name: nothing.
void forget(std::string_view dll);

// Resolves through `inner`, binding the title's Bink exports to the wrappers
// when `LARP_SKIP_BINK` / `LARP_SKIP_INTRO` ask for it.
class SkipMovies final : public ::larp::resolve::ImportResolver {
 public:
  explicit SkipMovies(const ::larp::resolve::ImportResolver& inner) noexcept : inner_(inner) {}
  // With `mode` in place of LARP_SKIP_BINK / LARP_SKIP_INTRO (tests).
  SkipMovies(const ::larp::resolve::ImportResolver& inner, Mode mode) noexcept : inner_(inner), mode_(mode) {}

  [[nodiscard]] ::larp::resolve::Resolution resolve(std::string_view dll,
                                                    const pe::ImportSymbol& symbol) const override;

 private:
  const ::larp::resolve::ImportResolver& inner_;
  std::optional<Mode> mode_;
};

namespace detail {

using Export = uptr (*)(Movie*, uptr, uptr, uptr);

// Parses `LARP_SKIP_BINK` (`0`, `1`, or `all`, trimmed and ASCII case-insensitive).
[[nodiscard]] Mode parse_mode(std::optional<std::string_view> value);
// Parses `LARP_SKIP_BINK` and `LARP_SKIP_INTRO` together.
[[nodiscard]] Mode parse_env(std::optional<std::string_view> skip_bink,
                             std::optional<std::string_view> skip_intro);
// Like `wrap`, with an explicit `mode` (for unit tests).
[[nodiscard]] uptr wrap_with(Mode mode, std::string_view dll, std::string_view name, uptr address);
// The Bink DLL the wrappers serve, as imported ("" if none).
[[nodiscard]] std::string owner();
// Wrapper calls running now.
[[nodiscard]] usize in_flight() noexcept;
// Test helpers for inspecting/resetting global wrapper state.
void reset_first_seen() noexcept;
[[nodiscard]] usize active_movie_count();
void reset_for_test();

}  // namespace detail

}  // namespace larp::hle::bink
