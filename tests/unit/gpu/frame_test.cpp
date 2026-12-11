// Frame pacing: the tick arithmetic exactly, and waits on a 2 ms clock.
#include <atomic>
#include <chrono>

#include "check.h"
#include "larp/gpu/frame.h"

using namespace larp;
namespace fr = larp::gpu::frame;
using std::chrono::nanoseconds;

TEST(gpu_frame_next_tick_arithmetic) {
  const nanoseconds i(1000);
  // 2.5 intervals in: the next tick is 3, half an interval away.
  auto n = fr::detail::next_tick(0, i, nanoseconds(2500), 0);
  CHECK(n.tick == 3 && n.wait == nanoseconds(500));
  // Exactly on a tick: the next one, a whole interval away.
  n = fr::detail::next_tick(0, i, nanoseconds(2000), 0);
  CHECK(n.tick == 3 && n.wait == nanoseconds(1000));
  // A wait for this kind already ended on tick 7: never the same tick again.
  n = fr::detail::next_tick(0, i, nanoseconds(2500), 7);
  CHECK(n.tick == 8 && n.wait == nanoseconds(5500));
  // Ticks go on across interval changes (`first`).
  n = fr::detail::next_tick(40, i, nanoseconds(100), 0);
  CHECK(n.tick == 41 && n.wait == nanoseconds(900));
  // A zero interval counts as 1 ns.
  n = fr::detail::next_tick(0, nanoseconds(0), nanoseconds(5), 0);
  CHECK(n.tick == 6 && n.wait == nanoseconds(1));
}

namespace {
std::atomic<int> g_ticks{0};
void on_tick() { g_ticks.fetch_add(1); }
std::atomic<u64> g_pressure_frames{0};
void on_pressure(u64 frame) { g_pressure_frames.fetch_add(frame); }
}  // namespace

TEST(gpu_frame_waits_hand_out_consecutive_tokens) {
  fr::detail::reset();
  fr::FrameHooks hooks;
  hooks.host_tick = on_tick;
  hooks.pressure_tick = on_pressure;
  fr::set_frame_hooks(hooks);
  CHECK(fr::set_interval(nullptr, nullptr, 2000, 1, 0) == fr::kOk);
  u64 token = 0;
  const auto t0 = std::chrono::steady_clock::now();
  for (u64 k = 1; k <= 5; ++k) {
    CHECK(fr::wait(nullptr, fr::kOrigin, 1000, nullptr, 0, &token) == fr::kOk);
    CHECK(token == k);
  }
  // Five ticks of 2 ms: paced, and lateness does not accumulate.
  const auto took = std::chrono::steady_clock::now() - t0;
  CHECK(took >= std::chrono::milliseconds(7));
  CHECK(took < std::chrono::milliseconds(500));
  CHECK(fr::current() == 5 && g_ticks.load() == 5);
  // The streaming pressure steps once per frame begun, with its number.
  CHECK(g_pressure_frames.load() == 1 + 2 + 3 + 4 + 5);
  // A flip wait keeps the title's token and counts no frame.
  token = 99;
  CHECK(fr::wait(nullptr, 2, 1000, nullptr, 0, &token) == fr::kOk);
  CHECK(token == 99 && fr::current() == 5);
  // A poll (time-out 0) times out; with "token on time-out" it still begins a frame.
  CHECK(fr::wait(nullptr, fr::kOrigin, 0, nullptr, 0, &token) == fr::kTimeout);
  CHECK(token == 99 && fr::current() == 5);
  CHECK(fr::wait(nullptr, fr::kOrigin, 0, nullptr, fr::kTokenOnTimeout, &token) == fr::kTimeout);
  CHECK(token == 6 && fr::current() == 6);
  u32 count = 7;
  CHECK(fr::statistics(nullptr, 0, 0, &count, nullptr) == fr::kOk && count == 0);
  CHECK(fr::schedule(nullptr, 0, 0, nullptr, 0) == fr::kOk);
  fr::set_frame_hooks({});
  fr::detail::reset();
}
