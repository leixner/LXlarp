#ifdef _WIN32

#include "larp/hle/sound_class.h"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include "check.h"

using namespace larp;
using namespace larp::hle::sound_class;

namespace {

// A class that counts who entered and left it, in place of Pro Audio.
std::atomic<u32> g_entered{0};
std::atomic<u32> g_left{0};
std::atomic<bool> g_refuse{false};

HANDLE fake_enter() noexcept {
  if (g_refuse.load()) return nullptr;
  g_entered.fetch_add(1);
  return reinterpret_cast<HANDLE>(uptr{0x50});
}
void fake_leave(HANDLE) noexcept { g_left.fetch_add(1); }
constexpr ClassCalls kFake{&fake_enter, &fake_leave};

// Runs `f` on a thread of its own, to its exit; its result.
template <class F>
bool on_a_thread(F f) {
  bool got = false;
  std::thread([&] { got = f(); }).join();
  return got;
}

}  // namespace

TEST(sound_class_only_1_and_2_ms_sleeps_count_as_pacing) {
  CHECK(!paces_sound(0));
  CHECK(paces_sound(1));
  CHECK(paces_sound(2));
  CHECK(!paces_sound(3));
  CHECK(!paces_sound(~u32{0}));
}

TEST(sound_class_pacer_counts_starts_at_100_decides_at_600_then_stops) {
  CHECK(pacer_step(1) == PacerStep::Count);
  CHECK(pacer_step(99) == PacerStep::Count);
  CHECK(pacer_step(100) == PacerStep::Start);
  CHECK(pacer_step(101) == PacerStep::Count);
  CHECK(pacer_step(599) == PacerStep::Count);
  CHECK(pacer_step(600) == PacerStep::Check);
  CHECK(pacer_step(601) == PacerStep::Done);
  CHECK(pacer_step(~u32{0}) == PacerStep::Done);
}

TEST(sound_class_pacer_busy_share_is_in_percent_and_never_divides_by_zero) {
  CHECK(busy_percent(29, 100) == 29);
  CHECK(busy_percent(29, 100) < kPacerBusyBelow);
  CHECK(busy_percent(30, 100) >= kPacerBusyBelow);
  CHECK(busy_percent(5, 0) == 500);
  // Saturates rather than overflowing.
  CHECK(busy_percent(~u64{0}, 1) == ~u64{0});
}

TEST(sound_class_pacer_places_stop_at_three_and_a_refused_thread_gives_its_place_back) {
  static std::atomic<u32> places{0};
  g_entered = 0;
  g_left = 0;
  // Refused: no place is used up.
  g_refuse = true;
  CHECK(!on_a_thread([] { return join_pacer(places, kFake); }));
  CHECK(!on_a_thread([] { return join_pacer(places, kFake); }));
  CHECK(places.load() == 0);
  g_refuse = false;

  // Three threads that stay: the fourth matching one is not put in the class.
  std::mutex mu;
  std::condition_variable cv;
  bool go = false;
  std::vector<std::thread> holders;
  std::atomic<u32> held{0};
  for (u32 i = 0; i < kPacerPlaces; ++i) {
    holders.emplace_back([&] {
      if (join_pacer(places, kFake)) held.fetch_add(1);
      std::unique_lock lock(mu);
      cv.wait(lock, [&] { return go; });
    });
  }
  while (held.load() < kPacerPlaces) std::this_thread::yield();
  CHECK(held.load() == kPacerPlaces);
  CHECK(!on_a_thread([] { return join_pacer(places, kFake); }));
  CHECK(g_entered.load() == kPacerPlaces);
  CHECK(places.load() == kPacerPlaces);

  // They exit: each leaves the class and gives its place back.
  {
    std::lock_guard lock(mu);
    go = true;
  }
  cv.notify_all();
  for (std::thread& t : holders) t.join();
  CHECK(places.load() == 0);
  CHECK(g_left.load() == kPacerPlaces);

  // Many short-lived threads one after another: each gets a place.
  for (u32 i = 0; i < 4 * kPacerPlaces; ++i) CHECK(on_a_thread([] { return join_pacer(places, kFake); }));
  CHECK(places.load() == 0);
  CHECK(g_left.load() == 5 * kPacerPlaces);
}

TEST(sound_class_a_thread_already_in_the_class_takes_no_pacer_place) {
  static std::atomic<u32> places{0};
  g_entered = 0;
  g_left = 0;
  CHECK(on_a_thread([] {
    // The mixer path put the thread in the class first ...
    hle::sound_class::detail::state = 2;
    // ... so the pacer check neither registers it again nor takes a place.
    const bool in = join_pacer(places, kFake);
    return in && places.load() == 0 && g_entered.load() == 0;
  }));
  // A pacer joined first is in the class for `join` too.
  CHECK(on_a_thread([] {
    const bool in = join_pacer(places, kFake);
    return in && join("test") && places.load() == 1 && g_entered.load() == 1;
  }));
  CHECK(places.load() == 0);
  CHECK(g_left.load() == 1);
}

#endif
