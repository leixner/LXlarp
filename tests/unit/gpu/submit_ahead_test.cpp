// The bounded FIFO used for detached ordinary queue submissions.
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
