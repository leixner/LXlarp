// The sound threads in Windows' multimedia class for them ("Pro Audio",
// MMCSS), behind LARP_SOUND_THREADS (larp/hle/perf_switch.h; off by
// default). After upstream larp #2022, for the threads this runtime can
// name: its XMA decoder, the title's mixer thread (where it first advances
// an XMA read) and the thread that queues APU commands.
//
// Why: on a CPU whose cores are all busy the title's mixer, a few ordinary
// threads among dozens (the title puts a dozen of its own at
// THREAD_PRIORITY_HIGHEST), waits its turn for a core and hands the host its
// sound late: upstream counted 130 to 190 output gaps of 10 ms or more in
// 10 s on a 6-core PC. The class schedules its threads ahead of ordinary
// ones for the short runs a mixer makes.
//
// Pacing threads (#2022's `pacer` in waits.rs): the title paces its sound with
// threads that sleep 1 and 2 ms over and over and signal the mixer between.
// A thread whose 600th such sleep comes after it worked under 30 % of the
// time (its processor time, GetThreadTimes) since its 100th is taken for one:
// up to three at once join the class, each giving its place back when it
// exits. Decided once a thread. Note that a thread whose priority the title
// sets after joining keeps the class but takes that priority.
#pragma once

#include <windows.h>

#include <atomic>
#include <chrono>
#include <format>

#include "larp/core/base.h"
#include "larp/core/log.h"
#include "larp/hle/perf_switch.h"

namespace larp::hle::sound_class {

namespace detail {

// 0 not asked, 1 not in the class, 2 in it (the calling thread).
inline thread_local u8 state = 0;

using Enter = HANDLE(WINAPI*)(const wchar_t*, DWORD*);
using Leave = BOOL(WINAPI*)(HANDLE);

inline HMODULE avrt() noexcept {
  static const HMODULE module = ::LoadLibraryExW(L"avrt.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  return module;
}

inline Enter enter_fn() noexcept {
  static const Enter f = avrt() == nullptr ? Enter{nullptr}
                                           : reinterpret_cast<Enter>(::GetProcAddress(avrt(), "AvSetMmThreadCharacteristicsW"));
  return f;
}

inline Leave leave_fn() noexcept {
  static const Leave f = avrt() == nullptr ? Leave{nullptr}
                                           : reinterpret_cast<Leave>(::GetProcAddress(avrt(), "AvRevertMmThreadCharacteristics"));
  return f;
}

}  // namespace detail

// Puts the calling thread in the class, once a thread; a no-op with the
// switch off. `who` is for the log. Returns whether the thread is in it.
inline bool join(const char* who) noexcept {
  u8& state = detail::state;
  if (state != 0) return state == 2;
  state = 1;
  if (!perfsw::sound_threads.on()) return false;
  const detail::Enter set = detail::enter_fn();
  DWORD task = 0;
  const HANDLE joined = set != nullptr ? set(L"Pro Audio", &task) : nullptr;
  if (joined != nullptr) state = 2;
  // The handle is the thread's for its life (the class ends with the thread).
  log_text(joined != nullptr ? Level::Info : Level::Warn, "larp_hle::sound",
           joined != nullptr
               ? std::format("sound threads: {} (thread {}) is in the Pro Audio class, at priority {} "
                             "(LARP_SOUND_THREADS)",
                             who, ::GetCurrentThreadId(), ::GetThreadPriority(::GetCurrentThread()))
               : std::format("sound threads: {} (thread {}) could not join the Pro Audio class (error {}); it runs "
                             "as before",
                             who, ::GetCurrentThreadId(), ::GetLastError()));
  return joined != nullptr;
}

// ---- pacing threads (#2022: waits.rs's `pacer`) ----

// The short sleep at which a thread's work starts being measured.
inline constexpr u32 kPacerStart = 100;
// The short sleep at which it is decided.
inline constexpr u32 kPacerCheck = 600;
// A pacer works under this share of the time, in percent.
inline constexpr u64 kPacerBusyBelow = 30;
// At most this many threads at once are put in the class as pacers.
inline constexpr u32 kPacerPlaces = 3;

// What `pacer` does at a thread's `n`th sleep of 1 or 2 ms.
enum class PacerStep : u8 {
  Count,  // count it
  Start,  // count it and note the thread's processor time and the clock
  Check,  // count it and decide
  Done,   // decided already: nothing more
};

[[nodiscard]] constexpr PacerStep pacer_step(u32 n) noexcept {
  if (n == kPacerStart) return PacerStep::Start;
  if (n == kPacerCheck) return PacerStep::Check;
  if (n > kPacerCheck) return PacerStep::Done;
  return PacerStep::Count;
}

// The share of `wall` a thread worked, in percent (both in one unit); the
// product saturates, a zero wall counts as one.
[[nodiscard]] constexpr u64 busy_percent(u64 cpu, u64 wall) noexcept {
  const u64 scaled = cpu > ~u64{0} / 100 ? ~u64{0} : cpu * 100;
  return scaled / (wall == 0 ? 1 : wall);
}

// Whether a `Sleep(ms)` is one the sound pacers make: 1 or 2 ms (`Sleep(0)`
// only yields, so loops of it are not counted).
[[nodiscard]] constexpr bool paces_sound(u32 ms) noexcept { return ms >= 1 && ms <= 2; }

// What puts the calling thread in the class (nullptr: refused) and takes it
// out; the real ones are avrt.dll's, tests give their own.
struct ClassCalls {
  HANDLE (*enter)() noexcept;
  void (*leave)(HANDLE) noexcept;
};

namespace detail {

inline HANDLE enter_pro_audio() noexcept {
  const Enter set = enter_fn();
  DWORD task = 0;
  return set != nullptr ? set(L"Pro Audio", &task) : nullptr;
}

inline void leave_pro_audio(HANDLE handle) noexcept {
  if (const Leave revert = leave_fn(); revert != nullptr) revert(handle);
}

inline constexpr ClassCalls kProAudio{&enter_pro_audio, &leave_pro_audio};

// The live threads `pacer` has put in the class.
inline std::atomic<u32> g_pacers{0};

// What a pacer holds: its place in the class and its pacer place, both given
// back when the thread exits.
struct Held {
  void (*leave)(HANDLE) noexcept = nullptr;
  HANDLE handle = nullptr;
  std::atomic<u32>* place = nullptr;
  Held() = default;
  Held(const Held&) = delete;
  Held& operator=(const Held&) = delete;
  ~Held() {
    if (leave != nullptr) leave(handle);
    if (place != nullptr) place->fetch_sub(1, std::memory_order_relaxed);
  }
};
inline thread_local Held held;

// This thread's sleeps of 1 or 2 ms so far, and its processor time and the
// clock (both in 100 ns) at the 100th.
struct Short {
  u32 n = 0;
  u64 cpu = 0;
  u64 at = 0;
};
inline thread_local Short short_sleeps;

// The calling thread's processor time, in 100 ns.
inline u64 thread_cpu() noexcept {
  FILETIME made{}, ended{}, kernel{}, user{};
  ::GetThreadTimes(::GetCurrentThread(), &made, &ended, &kernel, &user);
  const auto ticks = [](FILETIME t) { return (u64{t.dwHighDateTime} << 32) | u64{t.dwLowDateTime}; };
  return ticks(kernel) + ticks(user);
}

// The clock, in 100 ns.
inline u64 clock_100ns() noexcept {
  return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now().time_since_epoch())
                              .count()) /
         100;
}

}  // namespace detail

// Takes one of the `kPacerPlaces` places of `places` and puts the calling
// thread in the class with `calls`, unless it is in already (as the mixer,
// `join`), which takes no place. The place is given back at once if the class
// refuses, else when the thread exits, with its place in the class: the cap
// counts live threads. Whether the thread is in the class.
inline bool join_pacer(std::atomic<u32>& places, const ClassCalls& calls) noexcept {
  u8& state = detail::state;
  if (state == 2) return true;
  u32 n = places.load(std::memory_order_relaxed);
  do {
    if (n >= kPacerPlaces) return false;
  } while (!places.compare_exchange_weak(n, n + 1, std::memory_order_relaxed));
  const HANDLE handle = calls.enter();
  if (handle == nullptr) {
    places.fetch_sub(1, std::memory_order_relaxed);
    return false;
  }
  detail::Held& held = detail::held;
  held.leave = calls.leave;
  held.handle = handle;
  held.place = &places;
  state = 2;
  return true;
}

// Called by a title `Sleep(ms)` of 1 or 2 ms (`paces_sound`) before it sleeps:
// counts it, notes the thread's processor time at the 100th, and at the 600th
// puts the thread in the class if it worked under 30 % of the time between
// (with LARP_SOUND_THREADS on).
inline void pacer() noexcept {
  detail::Short& s = detail::short_sleeps;
  const u32 n = s.n == ~u32{0} ? s.n : s.n + 1;
  switch (pacer_step(n)) {
    case PacerStep::Done:
      return;
    case PacerStep::Start:
      s = {n, detail::thread_cpu(), detail::clock_100ns()};
      return;
    case PacerStep::Count:
      s.n = n;
      return;
    case PacerStep::Check:
      s.n = n;
      break;
  }
  if (!perfsw::sound_threads.on() || s.at == 0) return;
  const u64 wall = detail::clock_100ns() - s.at;
  const u64 cpu = detail::thread_cpu();
  const u64 busy = busy_percent(cpu > s.cpu ? cpu - s.cpu : 0, wall);
  const bool in_class = busy < kPacerBusyBelow && join_pacer(detail::g_pacers, detail::kProAudio);
  log_text(Level::Info, "larp_hle::sound",
           std::format("sound threads: thread {} sleeps 1 and 2 ms over and over, busy {} %: {} (LARP_SOUND_THREADS)",
                       ::GetCurrentThreadId(), busy,
                       in_class ? "in the Pro Audio class" : "left as it is"));
}

}  // namespace larp::hle::sound_class
