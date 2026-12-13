#pragma once

#include <chrono>
#include "larp/core/base.h"

namespace larp::mip_io {
// DirectStorage runs read, decode and the final buffer's detile on its worker.
// Keep this independent of the GPU backend and never retain the destination.
using Clock = std::chrono::steady_clock;
struct Sample {
  double read = 0, decode = 0, detile = 0;
  bool cached = false;
};
inline thread_local Sample* current = nullptr;

struct Timer {
  double Sample::*field;
  Clock::time_point start;
  explicit Timer(double Sample::*part) : field(part), start(current ? Clock::now() : Clock::time_point{}) {}
  ~Timer() {
    if (current && start != Clock::time_point{})
      current->*field += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  }
};
}  // namespace larp::mip_io
