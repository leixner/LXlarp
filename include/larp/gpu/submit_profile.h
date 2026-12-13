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
// Separate descriptor drains from mip slot remakes. One update per nonempty batch.
void mirror_batch(bool drain, usize handles, usize workers, u64 elapsed_ns, u64 join_ns) noexcept;

// These detail the existing TextureSend total, including the open writes before SmallSend.
enum class TexturePhase : usize { Mips, Take, Upload, Mirrors, Due, Linger, OpenWrites, Count };
void add_texture_time(TexturePhase phase, u64 ns) noexcept;

class TextureTimer {
 public:
  TextureTimer() noexcept : active_(enabled()) { reset(); }
  void reset() noexcept {
    if (active_) last_ = Clock::now();
  }
  void finish(TexturePhase phase) noexcept {
    if (!active_) return;
    const auto now = Clock::now();
    add_texture_time(phase, static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - last_).count()));
    last_ = now;
  }
 private:
  using Clock = std::chrono::steady_clock;
  bool active_;
  Clock::time_point last_;
};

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
