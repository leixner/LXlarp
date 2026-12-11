// A pipeline not made at its draw in play (upstream #2673, make.rs world_load_tests): when the world counts as
// loaded, and which draws go without their pipeline meanwhile.
#include <atomic>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/gpu/pipeline_parts.h"

using namespace larp;
namespace mk = larp::gpu::pipeline::make;

TEST(gpu_pipeline_the_world_counts_as_loaded_again_after_a_menu) {
  mk::detail::set_world_for_tests(0, 0, false);
  // 120 gameplay frames and more before the render phases are built: not loaded.
  mk::note_gameplay_frames(150);
  CHECK(!mk::world_loaded());
  mk::detail::set_world_for_tests(150, 0, true);
  CHECK(mk::world_loaded());
  // Two windows with fewer draws: still loaded; a third (a menu, a loading screen): not.
  mk::note_non_gameplay_window();
  mk::note_non_gameplay_window();
  CHECK(mk::world_loaded());
  mk::note_non_gameplay_window();
  CHECK(!mk::world_loaded());
  // 120 gameplay frames again.
  mk::note_gameplay_frames(60);
  CHECK(!mk::world_loaded());
  mk::note_gameplay_frames(60);
  CHECK(mk::world_loaded());
  mk::detail::set_world_for_tests(0, 0, false);
}

TEST(gpu_pipeline_a_draw_in_play_goes_without_its_pipeline_once_unless_asked_for_more) {
  namespace d = mk::detail;
  std::atomic<bool> flag{false};
  // Before the world is loaded, and for a lasting one: waited for, nothing claimed.
  CHECK(!d::claim_async_skip(false, false, flag, false));
  CHECK(!flag.load());
  CHECK(!d::claim_async_skip(true, true, flag, true));
  CHECK(!flag.load());
  // In play: the first miss goes without, the second waits.
  CHECK(d::claim_async_skip(false, true, flag, false));
  CHECK(!d::claim_async_skip(false, true, flag, false));
  // LARP_ASYNC_PIPELINES=1: every miss goes without while it is made.
  CHECK(d::claim_async_skip(false, true, flag, true));
}

// Of draws on several threads that miss the same pipeline at once, one goes without; the others wait (make.rs
// concurrent_claim_async_skip_allows_exactly_one_skip_by_default).
TEST(gpu_pipeline_of_concurrent_misses_one_goes_without) {
  constexpr int kThreads = 8;
  std::atomic<bool> flag{false};
  std::atomic<int> ready{0};
  std::atomic<int> winners{0};
  std::vector<std::thread> threads;
  for (int i = 0; i < kThreads; ++i) {
    threads.emplace_back([&] {
      ready.fetch_add(1);
      while (ready.load() < kThreads) std::this_thread::yield();
      if (mk::detail::claim_async_skip(false, true, flag, false)) winners.fetch_add(1);
    });
  }
  for (std::thread& t : threads) t.join();
  CHECK(winners.load() == 1);
  CHECK(flag.load());
}
