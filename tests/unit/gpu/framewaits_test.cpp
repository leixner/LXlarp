// Where the title's frame stands in the layer (framewaits.rs): nothing
// summed with the card's times off, the calls and their nesting, the fences,
// the title's Sleep calls by place, and the lines.
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/gpu/framewaits.h"

using namespace larp;
namespace fw = larp::gpu::framewaits;

namespace {
bool g_times = false;
u32 g_slept_ms = 0;
void use_hooks(bool on) {
  g_times = on;
  fw::FramewaitsHooks hooks;
  hooks.cardzones_times = [] { return g_times; };
  fw::set_framewaits_hooks(hooks);
  fw::detail::reset();
}
void sleep_stub(u32 ms) { g_slept_ms += ms; }
}  // namespace

TEST(gpu_framewaits_activity_bins) {
  CHECK(fw::detail::activity_bit(15) == 1);
  CHECK(fw::detail::activity_bit(16) == 2);
  CHECK(fw::detail::activity_bit(1007) == (u64{1} << 62));
  CHECK(fw::detail::activity_bit(1008) == (u64{1} << 63));
  CHECK(fw::detail::activity_bit(100000) == (u64{1} << 63));
}

TEST(gpu_framewaits_submit_gaps) {
  CHECK(fw::detail::submit_gap_us(0, 1000000000) == 0);
  CHECK(fw::detail::submit_gap_us(3000, 2000) == 0);
  CHECK(fw::detail::submit_gap_us(2000, 120002999) == 120000);
}

TEST(gpu_framewaits_concurrent_recording_keeps_counts_after_thread_exit) {
  use_hooks(true);
  std::vector<std::thread> threads;
  for (int i = 0; i < 40; ++i) {
    threads.emplace_back([] {
      for (int j = 0; j < 256; ++j) fw::happened(fw::Then::Draw);
      fw::happened(fw::Then::Execute);
    });
  }
  for (auto& t : threads) t.join();
  CHECK(fw::detail::happened_total(fw::Then::Draw) == 40 * 256);
  CHECK(fw::detail::happened_total(fw::Then::Execute) == 40);
  fw::report(1);
  CHECK(fw::detail::happened_total(fw::Then::Draw) == 0);
  CHECK(fw::detail::happened_total(fw::Then::Execute) == 0);
  use_hooks(false);
}

TEST(gpu_framewaits_off_sums_nothing) {
  use_hooks(false);
  CHECK(!fw::begin(fw::Call::Present));
  {
    const fw::Timed timed(fw::Call::Execute);
  }
  fw::happened(fw::Then::Draw);
  fw::slept(100);
  fw::signalled(0x10, 1);
  fw::reached(0x10, 1);
  g_slept_ms = 0;
  fw::title_sleep(0x1234, 3, &sleep_stub);
  CHECK(g_slept_ms == 3);  // the sleep itself is always made
  CHECK(fw::detail::calls() == (std::array<std::array<u64, 3>, fw::kCalls>{}));
  CHECK(fw::detail::slept_sums() == (std::array<u64, 2>{}));
  CHECK(fw::detail::fences_pending() == 0 && fw::detail::fence_sums().empty());
  CHECK(fw::detail::place_sums().empty());
  CHECK(fw::detail::happened_total(fw::Then::Draw) == 0);
}

TEST(gpu_framewaits_calls_do_not_nest) {
  use_hooks(true);
  REQUIRE(fw::begin(fw::Call::Present));
  // The present's own Signal is not a call of the title's.
  CHECK(!fw::begin(fw::Call::Signal));
  fw::end(fw::Call::Present);
  {
    const fw::Timed timed(fw::Call::Execute);
    const fw::Timed inner(fw::Call::Wait);
  }
  const auto calls = fw::detail::calls();
  CHECK(calls[static_cast<usize>(fw::Call::Present)][0] == 1);
  CHECK(calls[static_cast<usize>(fw::Call::Execute)][0] == 1);
  CHECK(calls[static_cast<usize>(fw::Call::Signal)][0] == 0);
  CHECK(calls[static_cast<usize>(fw::Call::Wait)][0] == 0);
  // An ExecuteCommandLists begun is counted in the frame's milliseconds.
  CHECK(fw::detail::happened_total(fw::Then::Execute) == 1);
  fw::happened(fw::Then::Draw);
  fw::happened(fw::Then::Draw);
  CHECK(fw::detail::happened_total(fw::Then::Draw) == 2);
  fw::slept(0);
  fw::slept(250);
  CHECK(fw::detail::slept_sums() == (std::array<u64, 2>{1, 250}));
  use_hooks(false);
}

TEST(gpu_framewaits_fences_reach_their_values) {
  use_hooks(true);
  fw::signalled(0xA0, 5);
  fw::signalled(0xA0, 6);
  fw::signalled(0xB0, 2);
  fw::reached(0xA0, 5);
  CHECK(fw::detail::fences_pending() == 2);
  fw::reached(0xA0, 9);
  fw::reached(0xC0, 100);
  CHECK(fw::detail::fences_pending() == 1);
  const auto sums = fw::detail::fence_sums();
  REQUIRE(sums.size() == 1);
  CHECK(sums[0].first == 0xA0 && sums[0].second[0] == 2);
  // A signal that never reaches its value is not kept for ever.
  fw::reached(0xB0, 2);
  CHECK(fw::detail::fences_pending() == 0);
  for (u64 i = 0; i < 4096; ++i) fw::signalled(0xD0, i);
  CHECK(fw::detail::fences_pending() == 4096);
  fw::signalled(0xD0, 5000);
  CHECK(fw::detail::fences_pending() == 1);
  use_hooks(false);
}

TEST(gpu_framewaits_title_sleeps_by_place) {
  use_hooks(true);
  g_slept_ms = 0;
  for (int i = 0; i < 3; ++i) fw::title_sleep(0x4000, 1, &sleep_stub);
  fw::title_sleep(0, 16, &sleep_stub);
  CHECK(g_slept_ms == 19);
  const auto places = fw::detail::place_sums();
  REQUIRE(places.size() == 2);
  CHECK(places[0].first == 0x4001 && places[0].second[0] == 3 && places[0].second[3] == 1);
  CHECK(places[1].first == 1 && places[1].second[0] == 1 && places[1].second[3] == 16);
  // More places than are told apart go under the last entry.
  for (uptr at = 0; at < 300; ++at) fw::title_sleep(0x10000 + at, 0, &sleep_stub);
  const auto all = fw::detail::place_sums();
  REQUIRE(all.size() == 257);
  CHECK(all.back().first == 0 && all.back().second[0] == 300 - 254);
  use_hooks(false);
}

TEST(gpu_framewaits_lines) {
  CHECK(!fw::detail::sleeps_line({}, 60.0));
  const auto sleeps = fw::detail::sleeps_line(
      {{0x4001, {120, 60'000'000, 6'000'000, 1}}, {1, {60, 960'000'000, 0, 16}}, {0, {6, 0, 0, 0}}}, 60.0);
  REQUIRE(sleeps.has_value());
  CHECK(*sleeps ==
        "the title's own Sleep calls (LARP_CARD_TIMES), per frame over 60 frames, by the place in the title's image that "
        "called (the return address; the heaviest of 3 places, 17.10 ms in all of them, threads added up): below the "
        "title's image Sleep(16) 1.0 calls, 16.000 ms asleep, 0.000 ms between the calls of a loop; +0x4000 Sleep(1) 2.0 "
        "calls, 1.000 ms asleep, 0.100 ms between the calls of a loop; further places Sleep(0) 0.1 calls, 0.000 ms "
        "asleep, 0.000 ms between the calls of a loop");

  const std::vector<u64> draws = {600, 1200, 0, 60, 0, 0};
  const std::vector<u64> executes = {60, 0, 30};
  CHECK(fw::detail::by_ms(draws, 0, 60.0) == "10 20 0 1");
  CHECK(fw::detail::by_ms(executes, 1, 60.0) == "1.0 0.0 0.5");
  CHECK(!fw::detail::slices_line(std::vector<u64>{0, 0}, executes, 60.0));
  const auto slices = fw::detail::slices_line(draws, executes, 60.0);
  REQUIRE(slices.has_value());
  CHECK(slices->ends_with("(the 48th has all that came later): draws and dispatches recorded: 10 20 0 1; "
                          "ExecuteCommandLists begun: 1.0 0.0 0.5"));

  std::array<std::array<u64, 3>, fw::kCalls> calls{};
  CHECK(!fw::detail::frame_line(calls, 0, 0, {}, 60.0));
  calls[0] = {120, 30'000, 900};
  calls[3] = {60, 120'000, 4'500};
  const auto frame = fw::detail::frame_line(calls, 30, 240'000, {{0xA0, {60, 300'000, 9'000}}, {0xB0, {120, 60'000, 700}}},
                                            60.0);
  REQUIRE(frame.has_value());
  CHECK(*frame ==
        "the title's frame in the layer (LARP_CARD_TIMES), per frame over 60 frames: its calls as ms inside (calls a "
        "frame, the longest in ms): ExecuteCommandLists 0.50 (2.0, 0.90); the present 2.00 (1.0, 4.50); of the waits for "
        "a frame event 0.5 a frame slept, 4.00 ms; from the title's signal of a fence to the fence's value: 0xb0 2.0 a "
        "frame, 0.50 ms on average, 0.70 at most; 0xa0 1.0 a frame, 5.00 ms on average, 9.00 at most");
  const auto none = fw::detail::frame_line(calls, 0, 0, {}, 60.0);
  CHECK(none && none->ends_with("to the fence's value: none signalled"));
}
