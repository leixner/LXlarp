#pragma once
#include <atomic>
#include <cstdlib>
#include <string_view>
#include "larp/core/base.h"

namespace larp::render_wait {
// Last graphics role on this thread. A draw thread may later do other work.
// Peaks describe completed waits, not necessarily stalls on the critical path.
enum class Role { Other, Record, Submit };
inline thread_local Role role = Role::Other;
inline std::atomic<u64> record_us{0}, submit_us{0}, sleep_us{0};
inline bool enabled() noexcept {
  static const bool on = [] {
    const auto* v = std::getenv("LARP_RENDER_WAITS");
    return v && std::string_view(v) == "1";
  }();
  return on;
}
inline void peak(std::atomic<u64>& counter, u64 value) noexcept {
  auto old = counter.load(std::memory_order_relaxed);
  while (old < value && !counter.compare_exchange_weak(old, value, std::memory_order_relaxed)) {}
}
}  // namespace larp::render_wait
