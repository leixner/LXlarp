#pragma once

#include <array>
#include <chrono>

#include "larp/gpu/submitzones.h"

namespace larp::gpu::submit_profile {

using submitzones::Place;
inline constexpr usize kStages = static_cast<usize>(Place::Sync) + 1;
using Times = std::array<u64, kStages>;

// Durations are elapsed thread time, including waits. Multiple callers may
// overlap. Each completed submission publishes once, even on an early return.
struct Sample {
  Times ns{};
  Place stage = Place::Sweep;
  u64 last = 0;

  void advance(Place next, u64 now) noexcept {
    ns[static_cast<usize>(stage)] += now - last;
    stage = next;
    last = now;
  }
};

bool enabled() noexcept;
void publish(const Times& ns) noexcept;
void report(f64 frames);

class Timer {
 public:
  Timer() noexcept : active_(enabled()) {
    if (active_) sample_.last = now();
  }
  Timer(const Timer&) = delete;
  Timer& operator=(const Timer&) = delete;
  ~Timer() {
    if (active_) {
      sample_.advance(Place::Sweep, now());
      publish(sample_.ns);
    }
  }
  void to(Place stage) noexcept {
    if (active_) sample_.advance(stage, now());
    submitzones::to(stage);
  }

 private:
  static u64 now() noexcept {
    using namespace std::chrono;
    return static_cast<u64>(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
  }
  bool active_;
  Sample sample_;
};

}  // namespace larp::gpu::submit_profile
