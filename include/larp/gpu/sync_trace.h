#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <string_view>

#include "larp/core/base.h"

namespace larp::gpu::sync_trace {

// Inclusive maxima across threads, attributed to the Present interval in
// which the scope ends. Intervals overlap and must not be added together.
enum class Phase : usize { Capacity, Drain, Worker, Fence, Landing, PipelineMake, PipelineWait, Count };
inline std::array<std::atomic<u64>, static_cast<usize>(Phase::Count)> peaks{};

inline bool enabled() noexcept {
  static const bool on = [] {
    const auto* v = std::getenv("LARP_SYNC_TRACE");
    return v && std::string_view(v) == "1";
  }();
  return on;
}

inline void add(Phase phase, u64 us) noexcept {
  auto& value = peaks[static_cast<usize>(phase)];
  auto old = value.load(std::memory_order_relaxed);
  while (us > old && !value.compare_exchange_weak(old, us, std::memory_order_relaxed)) {}
}

inline u64 take(Phase phase) noexcept {
  return peaks[static_cast<usize>(phase)].exchange(0, std::memory_order_relaxed);
}

class Scope {
  using Clock = std::chrono::steady_clock;
  Phase phase_;
  Clock::time_point start_{};
 public:
  explicit Scope(Phase phase) noexcept : phase_(phase) {
    if (enabled()) start_ = Clock::now();
  }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
  ~Scope() {
    if (start_ != Clock::time_point{})
      add(phase_, static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start_).count()));
  }
};
}  // namespace larp::gpu::sync_trace
