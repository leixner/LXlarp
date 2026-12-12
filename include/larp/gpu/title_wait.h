#pragma once
#include "larp/gpu/object.h"

namespace larp::gpu::fence {
// The default title comparison uses the sign of a wrapping 56-bit difference.
[[nodiscard]] constexpr bool title_reached(u64 seen, u64 target) noexcept {
  return seen != ~u64{0} && ((seen - target) & (u64{1} << 55)) == 0;
}
enum class WaitResult { Fallback, Ready, Spun, Woken };
// Only the layer's own fence, for the duration of a caller-held reference.
[[nodiscard]] WaitResult try_title_wait(object::This self, u64 target) noexcept;
}  // namespace larp::gpu::fence
