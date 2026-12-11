// The R2 throttle notch in vehicles, ported from the title's PS5 build (port of larp-loader vehicle_notch.rs).
//
// Both builds keep a per-frame vehicle trigger producer (Xbox 0x140d1b510) that drives the trigger-effect sources
// by name. On the PS5 (sub_5B32C20, 0x5b34543..0x5b35a0e) the source 1937662562 gives R2 the "notch" profile the
// chooser picks for cars: one bump at 70% of the pull. The Xbox build has the same source and data but its producer
// only turns the source off. install() wraps the producer's call and, after it, does what the PS5 does:
//
// - only for vehicle classes other than 8 (class 8 is left as the title leaves it), with the producer's gate
//   (0x140d1bab0) and the vehicle's component-12 byte +0x14d (a script-set flag; no component counts as set). The
//   PS5 also asks a user setting (+0x27c of its settings object), which the Xbox build has no counterpart of;
//   DualSense mode stands for it;
// - classes 9 to 11 take the profile as it is;
// - otherwise the profile holds while the vehicle's component 17 has both words at +0x5d0/+0x5d8 set, recording the
//   throttle each frame; without them it holds only while the throttle stays within 0.1 of the recorded value, and
//   is dropped (the record reset to -1) once it moves further.
//
// The PS5 reads the throttle as the control value of the vehicle's accelerate action; here it is the pad's right
// trigger after its dead zone (pad +0x4c), the trigger the notch is shown on.
//
// The callers are gameinput/playstation's (the Rust's playstation.rs: install at its start, set_active as a
// PlayStation pad comes and goes, set_pad from the effect hook).
#pragma once

#include <array>

#include "larp/core/base.h"

namespace larp::vehicle_notch {

// The producer's call in its caller 0x140d1ab40, and the producer.
inline constexpr usize kCallSite = 0xd1'ab6a;
inline constexpr usize kProducer = 0xd1'b510;

// The five bytes of `call kProducer` at kCallSite.
inline constexpr std::array<u8, 5> kExpectedCall = [] {
  const auto rel = static_cast<u32>(static_cast<i32>(static_cast<i64>(kProducer) - static_cast<i64>(kCallSite + 5)));
  return std::array<u8, 5>{0xE8, static_cast<u8>(rel), static_cast<u8>(rel >> 8), static_cast<u8>(rel >> 16),
                           static_cast<u8>(rel >> 24)};
}();

// Enables or disables the notch at run time (a PlayStation pad connects or disconnects after the start).
void set_active(bool on) noexcept;
// The pad object the title hands its effect handler, for its right trigger.
void set_pad(uptr pad) noexcept;

// Wraps the vehicle producer's call so the PS5 notch block runs after it. The image of `size` bytes at `base` stays
// mapped and nothing of it runs yet.
void install(uptr base, usize size, bool log, bool active) noexcept;

namespace detail {
// What the PS5 block decides for one frame: whether the notch profile is applied. `recorded` is its stored throttle.
[[nodiscard]] bool decide(u8 vehicle_class, bool gated, bool geared, f32 throttle, f32& recorded) noexcept;
}  // namespace detail

}  // namespace larp::vehicle_notch
