// The title's `Sleep` (port of larp-hle modules/waits.rs), passed to the
// host with the call's place in the title noted for the frame's waits (the
// GPU layer's framewaits): its polls sleep where its render thread ends a
// frame and where one of its pools has run out, and only the place tells
// those apart.
//
// The optional `LARP_WAIT_SPIN_US` setting lets every non-alertable
// single-object wait the title imports poll briefly before blocking; it has
// no filter by caller. It is off by default.
#pragma once

#include <optional>
#include <string_view>

#include "larp/core/base.h"
#include "larp/hle/registry.h"

namespace larp::hle::waits {

// `Sleep(ms)`: the caller's return address is the place.
void Sleep(u32 ms);

// The longest spin window taken from the environment: longer ones have
// shown diminishing returns and can take time from workers.
inline constexpr u32 kMaxWaitSpinUs = 200;

// The opt-in spin window of a `LARP_WAIT_SPIN_US` value: unset and malformed
// values are off, larger ones are capped.
[[nodiscard]] u32 parse_wait_spin_us(std::optional<std::string_view> raw) noexcept;

// Polls a waitable object briefly before making the blocking wait asked for.
// `wait(timeout_ms)` is the host's wait. A wait of zero is not a peek: if
// the object is signaled it is acquired (or reset), and that result is the
// caller's; only WAIT_TIMEOUT is retried. A signal after the last poll is
// still there for the final blocking wait. A finite timeout can grow by the
// spin window and one poll; an infinite one stays infinite.
template <class Wait>
u32 wait_with_spin(u32 timeout_ms, u32 spin_us, Wait&& wait);

// As wait_with_spin(); alertable waits go straight through, so that the
// delivery of APCs stays the host's. `wait(timeout_ms, alertable)`.
template <class Wait>
u32 wait_ex_with_spin(u32 timeout_ms, u32 spin_us, i32 alertable, Wait&& wait);

// The title's waits, with the optional poll before blocking. Exported only
// for a spin window or explicit render wait timing.
u32 WaitForSingleObject(void* handle, u32 timeout_ms);
u32 WaitForSingleObjectEx(void* handle, u32 timeout_ms, i32 alertable);

// The module for a spin window (module() reads `LARP_WAIT_SPIN_US` once).
[[nodiscard]] HleModule module_with(u32 spin_us, bool trace = false);
[[nodiscard]] HleModule module();

namespace detail {
// WAIT_TIMEOUT.
inline constexpr u32 kWaitTimeout = 258;
// A steady clock in nanoseconds.
[[nodiscard]] u64 now_ns() noexcept;
void spin_pause() noexcept;
}  // namespace detail

template <class Wait>
u32 wait_with_spin(u32 timeout_ms, u32 spin_us, Wait&& wait) {
  if (timeout_ms == 0 || spin_us == 0) return wait(timeout_ms);

  // Polls come a microsecond apart while the window lasts.
  constexpr u64 kPollIntervalNs = 1000;
  const u64 deadline = detail::now_ns() + u64{spin_us} * 1000;
  bool first_poll = true;
  for (;;) {
    if (!first_poll && detail::now_ns() >= deadline) break;
    first_poll = false;

    const u32 result = wait(u32{0});
    if (result != detail::kWaitTimeout) return result;

    const u64 now = detail::now_ns();
    if (now >= deadline) break;

    const u64 next_poll = now + kPollIntervalNs;
    for (;;) {
      const u64 t = detail::now_ns();
      if (!(t < next_poll && t < deadline)) break;
      detail::spin_pause();
    }
  }
  return wait(timeout_ms);
}

template <class Wait>
u32 wait_ex_with_spin(u32 timeout_ms, u32 spin_us, i32 alertable, Wait&& wait) {
  if (alertable != 0) return wait(timeout_ms, alertable);
  return wait_with_spin(timeout_ms, spin_us, [&](u32 timeout) { return wait(timeout, alertable); });
}

}  // namespace larp::hle::waits
