// Where the title's frame stands in the layer, with the card's time summed
// (LARP_CARD_TIMES; nothing otherwise): port of larp-gpu framewaits.rs.
//
// The title's frame is a chain of its own threads: its update thread waits
// for its render thread, which waits for its submit thread's present and for
// the card's fence to reach the frame before's value, while the submit
// thread runs the calls it is posted and waits for the flip event before
// each present. The layer answers three of those: how long each call of the
// title's takes (call), how long the wait for a frame event sleeps (slept),
// and how long after the title's signal of a fence the fence has its value
// (signalled, reached).
//
// The title's own Sleep calls are counted by the place in the title that
// made them (title_sleep), with the time of the loop around each. When in
// the frame its threads work is told by what they call: the draws they
// record and the submissions they make, by the millisecond since the present
// before (happened).
//
// cardzones::times goes through FramewaitsHooks until cardzones.rs is
// ported; install() fills the entries of QueueHooks, FenceHooks, FrameHooks
// and ListHooks that wait for this module.
#pragma once

#include <array>
#include <chrono>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::framewaits {

// A call of the title's that is timed.
enum class Call : u8 {
  Execute,    // ExecuteCommandLists
  Signal,     // a queue's Signal
  Wait,       // a queue's Wait
  Present,    // the present
  EventPoll,  // a poll of a frame event (a wait of no time)
  EventWait,  // a blocking wait for a frame event
};
inline constexpr usize kCalls = 6;

// What a title thread did.
enum class Then : u8 {
  Draw,     // recorded a draw or a dispatch
  Execute,  // began an ExecuteCommandLists
};

// The milliseconds after a present that are told apart; the last has all
// that came later.
inline constexpr usize kSlices = 48;

// A title thread did `what` now: counted under the millisecond since the
// title's last present.
void happened(Then what);

// The title's call `what` begins on this thread: whether it is timed (not
// with LARP_CARD_TIMES off, not inside another timed call, since Present
// makes a Signal of its own); `end` then when it returns.
[[nodiscard]] bool begin(Call what);
void end(Call what);

// begin and end around a scope.
class Timed {
 public:
  explicit Timed(Call what) : what_(what), on_(begin(what)) {}
  ~Timed() {
    if (on_) end(what_);
  }
  Timed(const Timed&) = delete;
  Timed& operator=(const Timed&) = delete;

 private:
  Call what_;
  bool on_;
};

// A wait for a frame event slept `us` microseconds.
void slept(u64 us);

// The title signalled `fence` (its address) with `value`.
void signalled(uptr fence, u64 value);
// `fence` has `value` now: every pending signal of it up to there is timed.
void reached(uptr fence, u64 value);

// A Sleep(ms) of the title's from the return address `at` (an offset in its
// image; 0: below the image), which `sleep` performs.
void title_sleep(uptr at, u32 ms, void (*sleep)(u32 ms));

// The lines of what was summed since the last, per frame over `frames`.
void report(f64 frames);

struct FramewaitsHooks {
  // cardzones::times (null: false).
  bool (*cardzones_times)() = nullptr;
};
void set_framewaits_hooks(const FramewaitsHooks& hooks) noexcept;

// Fills QueueHooks' framewaits_call, framewaits_called and
// framewaits_signalled, FenceHooks' reached, FrameHooks' slept and
// ListHooks' framewaits_happened_draw.
void install() noexcept;

namespace detail {
// Bit zero covers the first 16 ms. The top bit includes everything past 1008 ms.
constexpr u64 activity_bit(u64 ms) noexcept {
  return u64{1} << (ms >= 1008 ? 63 : ms / 16);
}
// Submit threads can overlap. Clamp samples that arrived out of order.
constexpr u64 submit_gap_us(u64 before, u64 at) noexcept {
  return before && at > before ? (at - before) / 1000 : 0;
}

// A place's sums: the calls, the nanoseconds asleep, the nanoseconds between
// the calls of a loop, the longest time asked for in ms.
using PlaceSums = std::array<u64, 4>;
// The line about the title's Sleep calls (none: no place has a call).
// `places`: the key of each (0: further places; else the address plus one)
// and its sums.
[[nodiscard]] std::optional<std::string> sleeps_line(std::vector<std::pair<uptr, PlaceSums>> places, f64 frames);

// `counts` by the millisecond as text, as far as the last that has one.
[[nodiscard]] std::string by_ms(std::span<const u64> counts, int decimals, f64 frames);
// The line about the frame by the millisecond (none: no draw counted).
[[nodiscard]] std::optional<std::string> slices_line(std::span<const u64> draws, std::span<const u64> executes,
                                                     f64 frames);

// The line about the calls, the waits and the fences (none: nothing).
// `calls`: count, microseconds and longest of each Call; `fences`: the same
// of each fence.
[[nodiscard]] std::optional<std::string> frame_line(const std::array<std::array<u64, 3>, kCalls>& calls, u64 slept,
                                                    u64 slept_us, std::vector<std::pair<uptr, std::array<u64, 3>>> fences,
                                                    f64 frames);

// For tests: everything summed is forgotten.
void reset();
// For tests: the sums as they stand (not taken).
[[nodiscard]] std::array<std::array<u64, 3>, kCalls> calls() noexcept;
[[nodiscard]] std::array<u64, 2> slept_sums() noexcept;
[[nodiscard]] std::vector<std::pair<uptr, std::array<u64, 3>>> fence_sums();
[[nodiscard]] usize fences_pending();
[[nodiscard]] std::vector<std::pair<uptr, PlaceSums>> place_sums();
[[nodiscard]] u64 happened_total(Then what) noexcept;

}  // namespace detail

}  // namespace larp::gpu::framewaits
