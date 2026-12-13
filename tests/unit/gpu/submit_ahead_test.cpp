// The bounded FIFO used for detached ordinary queue submissions.
#include <future>
#include <atomic>
#include "larp/gpu/sync_trace.h"
#include <mutex>
#include <vector>

#include "check.h"
#include "larp/gpu/submit_ahead.h"

using namespace larp;
namespace sa = larp::gpu::submit_ahead;

TEST(submit_ahead_split_wakeups_multiple_producers_and_drainers) {
  sa::detail::Line line(1);
  std::atomic<int> completed{0};
  std::vector<std::future<void>> tasks;
  for (int producer = 0; producer < 4; ++producer) {
    tasks.push_back(std::async(std::launch::async, [&] {
      for (int i = 0; i < 40; ++i) {
        line.push([&] { ++completed; });
        if (i % 5 == 0) line.drain();
      }
    }));
  }
  for (auto& t : tasks) t.get();
  line.drain();
  CHECK(completed == 160);
  CHECK(!line.busy());
}

TEST(submit_sync_peaks_are_independent_and_reset) {
  namespace trace = larp::gpu::sync_trace;
  (void)trace::take(trace::Phase::Drain);
  trace::add(trace::Phase::Drain, 400);
  trace::add(trace::Phase::Drain, 300);
  CHECK(trace::take(trace::Phase::Drain) == 400);
  CHECK(trace::take(trace::Phase::Drain) == 0);
}

TEST(submit_ahead_only_detaches_ordered_wait_free_graphics_batches) {
  CHECK(sa::detail::eligible(0, true, true, true, true));
  CHECK(!sa::detail::eligible(2, true, true, true, true));
  CHECK(!sa::detail::eligible(0, false, true, true, true));
  CHECK(!sa::detail::eligible(0, true, false, true, true));
  CHECK(!sa::detail::eligible(0, true, true, false, true));
  CHECK(!sa::detail::eligible(0, true, true, true, false));
}

TEST(submit_ahead_async_signal_only_accepts_direct_empty_late_queues) {
  CHECK(sa::detail::signal_eligible(0, true, true, true));
  CHECK(!sa::detail::signal_eligible(2, true, true, true));
  CHECK(!sa::detail::signal_eligible(0, false, true, true));
  CHECK(!sa::detail::signal_eligible(0, true, false, true));
  CHECK(!sa::detail::signal_eligible(0, true, true, false));
}

TEST(submit_ahead_full_fifo_rejects_signal_without_losing_earlier_work) {
  sa::detail::Line line(1);
  std::promise<void> started, release;
  auto gate = release.get_future();
  int ran = 0;
  line.push([&] {
    started.set_value();
    gate.wait();
    ran = 1;
  });
  started.get_future().wait();
  const bool accepted = line.try_push([&] { ran = ran * 10 + 2; });
  const bool overflow = line.try_push([&] { ran = 3; });
  release.set_value();
  line.drain();
  CHECK(accepted && !overflow && ran == 12);
}

TEST(submit_ahead_fifo_drains_all_work_queued_before_the_boundary) {
  sa::detail::Line line(3);
  std::mutex mutex;
  std::vector<int> ran;
  for (int i = 0; i < 32; ++i) {
    line.push([&mutex, &ran, i] {
      std::lock_guard lock(mutex);
      ran.push_back(i);
    });
  }
  // The worker may already have consumed every item.
  line.drain();
  CHECK(!line.busy());
  CHECK(ran.size() == 32);
  for (int i = 0; i < static_cast<int>(ran.size()); ++i) CHECK(ran[static_cast<usize>(i)] == i);
}
