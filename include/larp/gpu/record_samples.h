#pragma once

#include <chrono>

#include "larp/core/base.h"

namespace larp::gpu::record_samples {

// Inclusive elapsed time across recording threads. Phases overlap and
// nest, so these numbers must not be added together as frame time.
enum class Phase : usize { Draw, Bind, Tables, Drain, Count };
bool enabled() noexcept;
bool pick() noexcept;
void add(Phase phase, u64 ns) noexcept;
void report();

class Scope {
 public:
  explicit Scope(Phase phase) noexcept : phase_(phase), active_(enabled() && (phase == Phase::Drain || pick())) {
    if (active_) start_ = Clock::now();
  }
  ~Scope() {
    if (active_) {
      const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start_);
      add(phase_, static_cast<u64>(elapsed.count()));
    }
  }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;

 private:
  using Clock = std::chrono::steady_clock;
  Phase phase_;
  bool active_;
  Clock::time_point start_;
};

}  // namespace larp::gpu::record_samples
