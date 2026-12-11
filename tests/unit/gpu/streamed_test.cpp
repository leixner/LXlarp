// streamed.rs's WindowSlot (upstream larp #5538): the pager's windows are read without a lock and never torn.
#include <atomic>
#include <barrier>
#include <chrono>
#include <optional>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/gpu/streamed.h"

using namespace larp;
namespace sm = larp::gpu::streamed;
using sm::Windows;

#define CK(...) CHECK((__VA_ARGS__))

TEST(gpu_streamed_window_slot_publishes_once_aliases_and_clears) {
  sm::detail::WindowSlot slot;
  CK(!slot.windows().has_value() && !slot.alias(0x1000'0000).has_value());
  CK(!slot.note(Windows{0, 0, 0}) && slot.seq.load() == 0);
  const Windows w{0x1000'0000, 0x10'0000, 0x8000'0000};
  CK(slot.note(w) && !slot.note(w) && slot.seq.load() == 2);
  CK(slot.windows() == std::optional<Windows>(w));
  CK(slot.alias(0x1000'0000) == std::optional<usize>(0x8000'0000));
  CK(slot.alias(0x100f'ffff) == std::optional<usize>(0x800f'ffff));
  CK(!slot.alias(0x1010'0000).has_value() && !slot.alias(0x0fff'ffff).has_value());
  // Windows A and B the same: nothing moves.
  const Windows same{0x2000'0000, 0x1000, 0x2000'0000};
  CK(slot.note(same) && slot.windows() == std::optional<Windows>(same) && !slot.alias(0x2000'0100).has_value());
  // A size of 0 withdraws them.
  CK(slot.note(Windows{0x2000'0000, 0, 0x3000'0000}) && !slot.windows().has_value());
  CK(!slot.alias(0x2000'0100).has_value());
}

TEST(gpu_streamed_window_slot_waits_out_an_update_in_flight) {
  sm::detail::WindowSlot slot;
  const Windows w1{0x1000, 0x100, 0x2000};
  const Windows w2{0x3000, 0x200, 0x4000};
  CK(slot.note(w1));
  // A writer half way: the sequence odd and only the base stored.
  slot.seq.store(3, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_release);
  slot.cpu.store(w2.cpu, std::memory_order_relaxed);
  std::atomic<bool> started{false}, done{false};
  std::optional<Windows> got;
  std::thread reader([&] {
    started.store(true, std::memory_order_release);
    got = slot.windows();
    done.store(true, std::memory_order_release);
  });
  while (!started.load(std::memory_order_acquire)) std::this_thread::yield();
  std::this_thread::sleep_for(std::chrono::milliseconds(2));
  CK(!done.load(std::memory_order_acquire));
  slot.size.store(w2.size, std::memory_order_relaxed);
  slot.gpu.store(w2.gpu, std::memory_order_relaxed);
  slot.seq.store(4, std::memory_order_release);
  reader.join();
  CK(got == std::optional<Windows>(w2));
}

TEST(gpu_streamed_window_slot_concurrent_updates_never_tear) {
  const Windows valid[4] = {{0x1'0000'0000, 0x1000'0000, 0x2'0000'0000},
                            {0x3'0000'0000, 0x2000'0000, 0x4'0000'0000},
                            {0x5'0000'0000, 0x3000'0000, 0x6'0000'0000},
                            {0x7'0000'0000, 0, 0x8'0000'0000}};
  sm::detail::WindowSlot slot;
  std::atomic<bool> stop{false};
  std::atomic<int> torn{0};
  std::barrier start(4);
  std::vector<std::thread> threads;
  for (int r = 0; r < 2; ++r) {
    threads.emplace_back([&] {
      start.arrive_and_wait();
      while (!stop.load(std::memory_order_relaxed)) {
        if (const auto got = slot.windows()) {
          if (got->size == 0 || (*got != valid[0] && *got != valid[1] && *got != valid[2])) torn.fetch_add(1);
        }
      }
    });
  }
  for (int t = 0; t < 2; ++t) {
    threads.emplace_back([&, t] {
      start.arrive_and_wait();
      for (int i = 0; i < 20'000; ++i) (void)slot.note(valid[(i + t) % 4]);
    });
  }
  threads[2].join();
  threads[3].join();
  stop.store(true);
  threads[0].join();
  threads[1].join();
  CK(torn.load() == 0);
  CK(slot.seq.load() % 2 == 0);
}
