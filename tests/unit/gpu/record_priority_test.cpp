// The title's recording threads at HIGHEST priority (upstream #3751, LARP_OPT_RECORD_PRIORITY): the setting's words
// (perf_flags.rs) and the raise and set-back of a real thread (list.rs recording_priority).
#include <windows.h>

#include <optional>
#include <string_view>
#include <thread>
#include <utility>

#include "check.h"
#include "larp/gpu/list.h"
#include "larp/gpu/perf_flags.h"

using namespace larp;

TEST(gpu_perf_flags_record_priority_is_opt_in) {
  namespace pf = larp::gpu::perf_flags;
  const std::pair<std::optional<std::string_view>, u8> cases[] = {
      {" above ", 3}, {"ABOVE", 3},
      {std::nullopt, 0}, {"", 0},     {"0", 0},    {"off", 0},  {"yes", 0},
      {"1", 1},          {" on ", 1}, {"ON", 1},   {"ab", 2},   {"AB\r\n", 2},
  };
  for (const auto& [v, mode] : cases) CHECK(pf::record_priority_mode(v) == mode);
}

TEST(gpu_record_priority_above_preserves_higher_priority) {
  namespace pf = larp::gpu::perf_flags;
  pf::detail::force_record_priority(3);
  for (const int initial : {THREAD_PRIORITY_NORMAL, THREAD_PRIORITY_HIGHEST}) {
    int result = 0;
    std::thread([&] {
      SetThreadPriority(GetCurrentThread(), initial);
      larp::gpu::list::recording_priority();
      result = GetThreadPriority(GetCurrentThread());
    }).join();
    CHECK(result == (initial == THREAD_PRIORITY_NORMAL ? THREAD_PRIORITY_ABOVE_NORMAL : initial));
  }
  pf::detail::force_record_priority(std::nullopt);
}

TEST(gpu_list_recording_threads_are_raised_and_set_back_as_the_setting_asks) {
  namespace pf = larp::gpu::perf_flags;
  int before = 0, raised = 0, after = 0, untouched = 0, lowered_kept = 0;
  std::thread([&] {
    // Off: nothing is touched.
    pf::detail::force_record_priority(0);
    before = GetThreadPriority(GetCurrentThread());
    larp::gpu::list::recording_priority();
    untouched = GetThreadPriority(GetCurrentThread());
    // On: raised to HIGHEST. A frame-rate line under it switches nothing (only A/B does): were it to, the A/B
    // half below would start raised and `after` would read HIGHEST.
    pf::detail::force_record_priority(1);
    larp::gpu::list::record_priority_line();
    larp::gpu::list::recording_priority();
    raised = GetThreadPriority(GetCurrentThread());
    // A/B in its second half: set back to what it had.
    pf::detail::force_record_priority(2);
    larp::gpu::list::record_priority_line();
    larp::gpu::list::recording_priority();
    after = GetThreadPriority(GetCurrentThread());
    // Back in its first half: raised again.
    larp::gpu::list::record_priority_line();
    larp::gpu::list::recording_priority();
    lowered_kept = GetThreadPriority(GetCurrentThread());
  }).join();
  int highest_first = 0, highest_after = 0;
  std::thread([&] {
    // A thread at HIGHEST already (the render thread) is left as it is, never lowered.
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
    pf::detail::force_record_priority(1);
    larp::gpu::list::recording_priority();
    highest_first = GetThreadPriority(GetCurrentThread());
    pf::detail::force_record_priority(2);
    larp::gpu::list::record_priority_line();
    larp::gpu::list::recording_priority();
    highest_after = GetThreadPriority(GetCurrentThread());
    larp::gpu::list::record_priority_line();
  }).join();
  int below_raised = 0, below_back = 0;
  std::thread([&] {
    // Set back to the priority it had, not to NORMAL.
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    pf::detail::force_record_priority(1);
    larp::gpu::list::recording_priority();
    below_raised = GetThreadPriority(GetCurrentThread());
    pf::detail::force_record_priority(2);
    larp::gpu::list::record_priority_line();
    larp::gpu::list::recording_priority();
    below_back = GetThreadPriority(GetCurrentThread());
    larp::gpu::list::record_priority_line();
  }).join();
  pf::detail::force_record_priority(std::nullopt);
  CHECK(below_raised == THREAD_PRIORITY_HIGHEST && below_back == THREAD_PRIORITY_BELOW_NORMAL);
  CHECK(before == THREAD_PRIORITY_NORMAL && untouched == THREAD_PRIORITY_NORMAL);
  CHECK(raised == THREAD_PRIORITY_HIGHEST);
  CHECK(after == THREAD_PRIORITY_NORMAL);
  CHECK(lowered_kept == THREAD_PRIORITY_HIGHEST);
  CHECK(highest_first == THREAD_PRIORITY_TIME_CRITICAL && highest_after == THREAD_PRIORITY_TIME_CRITICAL);
}
