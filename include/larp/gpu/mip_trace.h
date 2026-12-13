#pragma once

#include <chrono>

namespace larp::gpu::mips {

using MipClock = std::chrono::steady_clock;
// The app knows when a hand-out replaces a coarser handle. Carry that
// information through the synchronous layer call without changing its ABI.
inline thread_local bool replacing = false;
struct ReplacementScope {
  bool previous = replacing;
  ReplacementScope() { replacing = true; }
  ~ReplacementScope() { replacing = previous; }
  ReplacementScope(const ReplacementScope&) = delete;
  ReplacementScope& operator=(const ReplacementScope&) = delete;
};

struct Promotion {
  MipClock::time_point start{};
  bool replacement = false;
};

}  // namespace larp::gpu::mips
