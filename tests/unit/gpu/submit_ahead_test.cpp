// The bounded FIFO used for detached ordinary queue submissions.
#include <future>
#include <mutex>
#include <vector>

#include "check.h"
#include "larp/gpu/submit_ahead.h"

using namespace larp;
namespace sa = larp::gpu::submit_ahead;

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
