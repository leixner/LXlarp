#include "larp/gpu/sync_trace.h"
#include "larp/gpu/framewaits.h"

#include <windows.h>
#include <algorithm>
#include <atomic>
#include <format>
#include <mutex>

#include "larp/core/log.h"
#include "larp/core/render_wait.h"
#include "larp/gpu/fence.h"
#include "larp/gpu/list.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/record_samples.h"
#include "larp/gpu/submit_profile.h"

namespace larp::gpu::record_samples {
namespace {
struct alignas(64) Summary {
  std::atomic<u64> count{0}, ns{0}, over100us{0};
};
std::array<Summary, static_cast<usize>(Phase::Count)> stats{};
}  // namespace

bool enabled() noexcept {
  static const bool on = [] {
    char value[2]{};
    return submit_profile::enabled() && GetEnvironmentVariableA("LARP_RECORD_SAMPLES", value, 2) == 1 && value[0] == '1';
  }();
  return on;
}

bool pick() noexcept {
  // Avoid aliasing repeated draw sequences by sampling at irregular intervals.
  thread_local u32 state = GetCurrentThreadId() | 1u;
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return (state & 63u) == 0;
}

void add(Phase phase, u64 ns) noexcept {
  auto& s = stats[static_cast<usize>(phase)];
  s.ns.fetch_add(ns, std::memory_order_relaxed);
  if (ns >= 100000) s.over100us.fetch_add(1, std::memory_order_relaxed);
  s.count.fetch_add(1, std::memory_order_relaxed);
}

void report() {
  if (!enabled()) return;
  constexpr std::array names{"direct_draw", "bind", "table_lists", "blocked_drain"};
  static_assert(names.size() == stats.size());
  for (usize i = 0; i < stats.size(); ++i) {
    auto& s = stats[i];
    const u64 n = s.count.exchange(0, std::memory_order_relaxed);
    if (!n) continue;
    const u64 ns = s.ns.exchange(0, std::memory_order_relaxed);
    const u64 slow = s.over100us.exchange(0, std::memory_order_relaxed);
    log_text(Level::Info, "larp_gpu::record_samples",
             std::format("{} samples={} inclusive_us={:.2f} mean_us={:.3f} ge100us={} rate=1/{}", names[i], n,
                         static_cast<double>(ns) / 1000, static_cast<double>(ns) / (1000.0 * n), slow,
                         i == static_cast<usize>(Phase::Drain) ? 1 : 64));
  }
}
}  // namespace larp::gpu::record_samples

namespace larp::gpu::framewaits {

namespace {

constexpr std::string_view kModule = "larp_gpu::framewaits";

constexpr std::array<std::string_view, kCalls> kNames = {
    "ExecuteCommandLists",
    "a queue's Signal",
    "a queue's Wait",
    "the present",
    "polls of a frame event",
    "blocking waits for a frame event",
};

using Clock = std::chrono::steady_clock;
constexpr auto kRelaxed = std::memory_order_relaxed;

std::atomic<bool (*)()> g_times{nullptr};

bool times() {
  const auto f = g_times.load(kRelaxed);
  return f != nullptr && f();
}

// Draws and dispatches recorded, and ExecuteCommandLists begun, in each
// millisecond after the title's present.
// Keep the legacy report at 48 bins. Slow frames need a longer window
// to distinguish recording and submission in the second half of a frame.
constexpr usize kSubmitSlices = 128;
// Bounded stripes avoid bouncing the current millisecond between cores.
// Counters remain atomic for concurrent drains, thread churn and collisions.
struct alignas(64) Timeline {
  std::array<std::array<std::atomic<u64>, kSubmitSlices>, 2> rows{};
};
std::array<Timeline, 32> g_after_present{};
bool striped_timeline() {
  static const bool striped = [] {
    char value[2]{};
    return GetEnvironmentVariableA("LARP_OPT_TIMELINE_STRIPES", value, 2) == 1 && value[0] == '1';
  }();
  return striped;
}
Timeline& timeline() {
  if (!striped_timeline()) return g_after_present.front();
  static std::atomic<usize> next{0};
  thread_local const usize slot = next.fetch_add(1, kRelaxed) % g_after_present.size();
  return g_after_present[slot];
}

// When the title's last present began, in nanoseconds since `now`'s first
// call.
std::atomic<u64> g_present_at{0};

u64 now() {
  static const Clock::time_point first = Clock::now();
  return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - first).count());
}

// The calls, the microseconds inside them and the longest, by Call.
std::array<std::array<std::atomic<u64>, 3>, kCalls> g_in{};

// The waits for a frame event that slept, and the microseconds they slept.
std::array<std::atomic<u64>, 2> g_slept{};

// Whether this thread is inside a timed call, and since when.
thread_local bool t_inside = false;
thread_local Clock::time_point t_since{};

void fetch_max(std::atomic<u64>& at, u64 v) {
  u64 seen = at.load(kRelaxed);
  while (seen < v && !at.compare_exchange_weak(seen, v, kRelaxed, kRelaxed)) {
  }
}

// Timing only. Samples belong to the interval in which the operation
// completed. A gap between submit starts can include time inside a call.
bool hitch_trace() {
  static const bool enabled = [] {
    char value[2]{};
    return GetEnvironmentVariableA("LARP_STREAM_HITCH", value, 2) == 1 && value[0] == '1';
  }();
  return enabled;
}
std::atomic<u64> g_submit_at{0}, g_gap_us{0}, g_fence_us{0}, g_sleep_us{0};
std::array<std::atomic<u64>, kCalls> g_call_us{};

std::atomic<u64> g_draw_mask{0}, g_execute_mask{0};
u64 thread_cpu_us() {
  FILETIME start{}, exit_time{}, kernel{}, user{};
  if (!GetThreadTimes(GetCurrentThread(), &start, &exit_time, &kernel, &user)) return 0;
  const auto ticks = [](FILETIME t) { return (u64{t.dwHighDateTime} << 32) | t.dwLowDateTime; };
  return (ticks(kernel) + ticks(user)) / 10;
}

void present_interval(u64 before, u64 at) {
  const auto draw_mask = g_draw_mask.exchange(0, kRelaxed);
  const auto execute_mask = g_execute_mask.exchange(0, kRelaxed);
  // CPU accounting is coarse on Windows. Do not mix samples across threads.
  thread_local u64 previous_at = 0, previous_cpu = 0;
  const u64 cpu = thread_cpu_us();
  const bool valid = previous_at == before && previous_cpu && cpu >= previous_cpu;
  const u64 busy = valid ? cpu - previous_cpu : 0;
  previous_cpu = cpu;
  previous_at = at;
  const u64 last = g_submit_at.exchange(at, kRelaxed);
  const u64 tail = detail::submit_gap_us(last, at);
  const u64 gap = std::max(tail, g_gap_us.exchange(0, kRelaxed));
  const u64 fence = g_fence_us.exchange(0, kRelaxed);
  const u64 sleep = g_sleep_us.exchange(0, kRelaxed);
  std::array<u64, kCalls> calls{};
  for (usize i = 0; i < kCalls; ++i) calls[i] = g_call_us[i].exchange(0, kRelaxed);
  const auto duration = detail::submit_gap_us(before, at);
  if (sync_trace::enabled()) {
    using enum sync_trace::Phase;
    const auto capacity = sync_trace::take(Capacity);
    const auto drain = sync_trace::take(Drain);
    const auto worker = sync_trace::take(Worker);
    const auto fence_wait = sync_trace::take(Fence);
    const auto landing = sync_trace::take(Landing);
    const auto make = sync_trace::take(PipelineMake);
    const auto pipeline_wait = sync_trace::take(PipelineWait);
    if (duration >= 120000)
      log_text(Level::Info, kModule,
               std::format("submit sync: interval_us={} capacity_us={} drain_us={} worker_us={} fence_wait_us={} "
                           "landing_us={} pipeline_make_us={} pipeline_wait_us={}",
                           duration, capacity, drain, worker, fence_wait, landing, make, pipeline_wait));
  }
  if (render_wait::enabled()) {
    const auto recording = render_wait::record_us.exchange(0, kRelaxed);
    const auto submitting = render_wait::submit_us.exchange(0, kRelaxed);
    const auto sleeping = render_wait::sleep_us.exchange(0, kRelaxed);
    if (duration >= 120000)
      log_text(Level::Info, kModule,
               std::format("render waits: interval_us={} recording_us={} submitting_us={} sleep_us={}",
                           duration, recording, submitting, sleeping));
  }
  if (duration < 120000) return;
  log_text(Level::Info, kModule,
           std::format("submit activity: interval_us={} thread_cpu_us={} valid={} draw_mask={:x} execute_mask={:x}",
                       duration, busy, valid, draw_mask, execute_mask));
  const auto peak = [&](Call call) { return calls[static_cast<usize>(call)]; };
  log_text(Level::Info, kModule,
           std::format("submit hitch: interval_us={} max_gap_us={} tail_us={} execute_us={} present_us={} "
                       "signal_us={} wait_us={} event_us={} slept_us={} fence_us={}",
                       duration, gap, tail, peak(Call::Execute), peak(Call::Present), peak(Call::Signal),
                       peak(Call::Wait), std::max(peak(Call::EventPoll), peak(Call::EventWait)), sleep, fence));
}

struct Pending {
  uptr fence;
  u64 value;
  Clock::time_point since;
};
struct Fences {
  std::mutex lock;
  // The title's signals whose fence has not reached their value.
  std::vector<Pending> pending;
  // By fence: the signals that reached their value, the microseconds they
  // took and the longest.
  std::vector<std::pair<uptr, std::array<u64, 3>>> sums;
};
Fences& fences() {
  static Fences f;
  return f;
}

// The signals kept: one that never reaches its value (a fence the title
// lets go of) is not kept for ever.
constexpr usize kPendingMost = 4096;

// The places told apart; the last entry has the calls of all further ones.
constexpr usize kPlaces = 256;

struct Place {
  std::atomic<uptr> at{0};
  std::array<std::atomic<u64>, 4> sums{};
};
std::array<Place, kPlaces + 1> g_sleeps{};

std::array<std::atomic<u64>, 4>& place(uptr key) {
  for (usize i = 0; i < kPlaces; ++i) {
    Place& p = g_sleeps[i];
    uptr at = p.at.load(kRelaxed);
    if (at == 0) {
      uptr none = 0;
      at = p.at.compare_exchange_strong(none, key, kRelaxed, kRelaxed) ? key : none;
    }
    if (at == key) return p.sums;
  }
  return g_sleeps[kPlaces].sums;
}

// Two Sleep calls of a thread from one place are one loop's when the second
// begins within this of the first's return.
constexpr std::chrono::microseconds kLoopGap{100};

struct LastSleep {
  uptr key = 0;  // 0: none
  Clock::time_point returned{};
};
thread_local LastSleep t_last_sleep;

u64 nanos(Clock::duration d) { return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(d).count()); }
u64 micros(Clock::duration d) {
  return static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(d).count());
}

void log_wait(std::string& line) {
  constexpr std::string_view tag = "LARP_CARD_TIMES";
  if (submit_profile::enabled()) {
    if (const auto pos = line.find(tag); pos != std::string::npos) line.replace(pos, tag.size(), "LARP_SUBMIT_TIMES");
  }
  log_text(Level::Info, kModule, line);
}

void sleeps(f64 frames) {
  std::vector<std::pair<uptr, detail::PlaceSums>> places;
  for (Place& p : g_sleeps) {
    detail::PlaceSums sums{};
    for (usize i = 0; i < 4; ++i) sums[i] = p.sums[i].exchange(0, kRelaxed);
    if (sums[0] > 0) places.emplace_back(p.at.load(kRelaxed), sums);
  }
  if (auto line = detail::sleeps_line(std::move(places), frames)) log_wait(*line);
}

bool queue_begin(queue::Call what) { return begin(static_cast<Call>(static_cast<u32>(what))); }
void queue_end(queue::Call what) { end(static_cast<Call>(static_cast<u32>(what))); }
void happened_draw() { happened(Then::Draw); }

}  // namespace

void happened(Then what) {
  if (!times()) return;
  const u64 at = now();
  if (what == Then::Execute && hitch_trace()) {
    const u64 last = g_submit_at.load(kRelaxed);
    fetch_max(g_submit_at, at);
    fetch_max(g_gap_us, detail::submit_gap_us(last, at));
  }
  const u64 present = g_present_at.load(kRelaxed);
  const u64 ms = (at > present ? at - present : 0) / 1'000'000;
  if (hitch_trace()) {
    // At most one shared update per thread per occupied draw/dispatch bin.
    thread_local u64 last_present = 0, last_bit = 0;
    const auto bit = detail::activity_bit(ms);
    if (what == Then::Execute) {
      render_wait::role = render_wait::Role::Submit;
      g_execute_mask.fetch_or(bit, kRelaxed);
    } else {
      render_wait::role = render_wait::Role::Record;
      if (last_present != present || last_bit != bit) {
        last_present = present;
        last_bit = bit;
        g_draw_mask.fetch_or(bit, kRelaxed);
      }
    }
  }
  timeline().rows[static_cast<usize>(what)][static_cast<usize>(std::min<u64>(ms, kSubmitSlices - 1))].fetch_add(1, kRelaxed);
}

bool begin(Call what) {
  if (!times() || std::exchange(t_inside, true)) return false;
  switch (what) {
    case Call::Present: {
      const auto at = now();
      const auto before = g_present_at.exchange(at, kRelaxed);
      if (hitch_trace()) {
        render_wait::role = render_wait::Role::Submit;
        present_interval(before, at);
      }
      break;
    }
    case Call::Execute:
      happened(Then::Execute);
      break;
    default:
      break;
  }
  t_since = Clock::now();
  return true;
}

void end(Call what) {
  t_inside = false;
  const u64 us = micros(Clock::now() - t_since);
  auto& sum = g_in[static_cast<usize>(what)];
  sum[0].fetch_add(1, kRelaxed);
  sum[1].fetch_add(us, kRelaxed);
  fetch_max(sum[2], us);
  if (hitch_trace()) fetch_max(g_call_us[static_cast<usize>(what)], us);
}

void slept(u64 us) {
  if (us > 0 && times()) {
    if (hitch_trace()) fetch_max(g_sleep_us, us);
    g_slept[0].fetch_add(1, kRelaxed);
    g_slept[1].fetch_add(us, kRelaxed);
  }
}

void signalled(uptr fence, u64 value) {
  if (!times()) return;
  Fences& f = fences();
  const std::lock_guard guard(f.lock);
  if (f.pending.size() >= kPendingMost) f.pending.clear();
  f.pending.push_back({fence, value, Clock::now()});
}

void reached(uptr fence, u64 value) {
  if (!times()) return;
  Fences& f = fences();
  const std::lock_guard guard(f.lock);
  std::erase_if(f.pending, [&](const Pending& p) {
    if (p.fence != fence || p.value > value) return false;
    const u64 us = micros(Clock::now() - p.since);
    if (hitch_trace()) fetch_max(g_fence_us, us);
    auto at = std::ranges::find_if(f.sums, [&](const auto& s) { return s.first == fence; });
    if (at == f.sums.end()) {
      f.sums.emplace_back(fence, std::array<u64, 3>{});
      at = f.sums.end() - 1;
    }
    auto& sum = at->second;
    sum[0] += 1;
    sum[1] += us;
    sum[2] = std::max(sum[2], us);
    return true;
  });
}

void title_sleep(uptr at, u32 ms, void (*sleep)(u32 ms)) {
  if (!times()) {
    sleep(ms);
    return;
  }
  const uptr key = at + 1;
  auto& sums = place(key);
  const Clock::time_point began = Clock::now();
  if (t_last_sleep.key == key) {
    const Clock::duration gap = began - t_last_sleep.returned;
    if (gap < kLoopGap) sums[2].fetch_add(nanos(gap), kRelaxed);
  }
  sleep(ms);
  const Clock::time_point returned = Clock::now();
  if (render_wait::role != render_wait::Role::Other && render_wait::enabled())
    render_wait::peak(render_wait::sleep_us, micros(returned - began));
  sums[0].fetch_add(1, kRelaxed);
  sums[1].fetch_add(nanos(returned - began), kRelaxed);
  fetch_max(sums[3], ms);
  t_last_sleep = {key, returned};
}

void report(f64 frames) {
  record_samples::report();
  sleeps(frames);
  std::array<u64, kSubmitSlices> draws{};
  std::array<u64, kSubmitSlices> executes{};
  const bool extended = submit_profile::enabled();
  const usize stripes = striped_timeline() ? g_after_present.size() : 1;
  for (usize j = 0; j < stripes; ++j) {
    auto& stripe = g_after_present[j];
    for (usize i = 0; i < kSubmitSlices; ++i) {
      const usize bin = extended ? i : std::min(i, kSlices - 1);
      draws[bin] += stripe.rows[0][i].exchange(0, kRelaxed);
      executes[bin] += stripe.rows[1][i].exchange(0, kRelaxed);
    }
  }
  if (extended) {
    log_text(Level::Info, kModule,
             std::format("submit timeline per frame over {:.0f} frames, ms since Present began (127+ folded), "
                         "draws and dispatches [{}], executes [{}]", frames, detail::by_ms(draws, 1, frames),
                         detail::by_ms(executes, 2, frames)));
  } else if (const auto line = detail::slices_line(draws, executes, frames)) {
    log_text(Level::Info, kModule, *line);
  }

  std::array<std::array<u64, 3>, kCalls> calls{};
  for (usize c = 0; c < kCalls; ++c)
    for (usize i = 0; i < 3; ++i) calls[c][i] = g_in[c][i].exchange(0, kRelaxed);
  const u64 slept_count = g_slept[0].exchange(0, kRelaxed);
  const u64 slept_us = g_slept[1].exchange(0, kRelaxed);
  std::vector<std::pair<uptr, std::array<u64, 3>>> sums;
  {
    Fences& f = fences();
    const std::lock_guard guard(f.lock);
    sums = std::exchange(f.sums, {});
  }
  if (auto line = detail::frame_line(calls, slept_count, slept_us, std::move(sums), frames)) log_wait(*line);
}

void set_framewaits_hooks(const FramewaitsHooks& hooks) noexcept { g_times.store(hooks.cardzones_times, kRelaxed); }

void install() noexcept {
  queue::QueueHooks q = queue::queue_hooks();
  q.framewaits_call = &queue_begin;
  q.framewaits_called = &queue_end;
  q.framewaits_signalled = &signalled;
  queue::set_queue_hooks(q);
  fence::FenceHooks f = fence::fence_hooks();
  f.reached = &reached;
  fence::set_fence_hooks(f);
  list::ListHooks l = list::list_hooks();
  l.framewaits_happened_draw = &happened_draw;
  list::set_list_hooks(l);
}

namespace detail {

std::optional<std::string> sleeps_line(std::vector<std::pair<uptr, PlaceSums>> places, f64 frames) {
  if (places.empty()) return std::nullopt;
  std::ranges::stable_sort(places, [](const auto& a, const auto& b) {
    return a.second[1] + a.second[2] > b.second[1] + b.second[2];
  });
  const auto ms = [&](u64 ns) { return static_cast<f64>(ns) / 1e6 / frames; };
  u64 all = 0;
  for (const auto& p : places) all += p.second[1] + p.second[2];
  std::string named;
  for (usize i = 0; i < places.size() && i < 12; ++i) {
    const auto& [at, sums] = places[i];
    const std::string where = at == 0   ? std::string("further places")
                              : at == 1 ? std::string("below the title's image")
                                        : std::format("+{:#x}", at - 1);
    if (i > 0) named += "; ";
    named += std::format("{} Sleep({}) {:.1f} calls, {:.3f} ms asleep, {:.3f} ms between the calls of a loop", where,
                         sums[3], static_cast<f64>(sums[0]) / frames, ms(sums[1]), ms(sums[2]));
  }
  return std::format(
      "the title's own Sleep calls (LARP_CARD_TIMES), per frame over {:.0f} frames, by the place in the title's image "
      "that called (the return address; the heaviest of {} places, {:.2f} ms in all of them, threads added up): {}",
      frames, places.size(), ms(all), named);
}

std::string by_ms(std::span<const u64> counts, int decimals, f64 frames) {
  usize len = counts.size();
  while (len > 0 && counts[len - 1] == 0) --len;
  std::string out;
  for (usize i = 0; i < len; ++i) {
    if (i > 0) out += ' ';
    out += std::format("{:.{}f}", static_cast<f64>(counts[i]) / frames, decimals);
  }
  return out;
}

std::optional<std::string> slices_line(std::span<const u64> draws, std::span<const u64> executes, f64 frames) {
  const std::string d = by_ms(draws, 0, frames);
  const std::string e = by_ms(executes, 1, frames);
  if (d.empty()) return std::nullopt;
  return std::format(
      "the title's frame by the millisecond after its present (LARP_CARD_TIMES), per frame over {:.0f} frames, from the "
      "first millisecond on (the {}th has all that came later): draws and dispatches recorded: {}; ExecuteCommandLists "
      "begun: {}",
      frames, kSlices, d, e);
}

std::optional<std::string> frame_line(const std::array<std::array<u64, 3>, kCalls>& calls, u64 slept_count, u64 slept_us,
                                      std::vector<std::pair<uptr, std::array<u64, 3>>> sums, f64 frames) {
  std::string called;
  for (usize c = 0; c < kCalls; ++c) {
    const auto [n, us, longest] = calls[c];
    if (n == 0) continue;
    if (!called.empty()) called += "; ";
    called += std::format("{} {:.2f} ({:.1f}, {:.2f})", kNames[c], static_cast<f64>(us) / 1e3 / frames,
                          static_cast<f64>(n) / frames, static_cast<f64>(longest) / 1e3);
  }
  std::ranges::stable_sort(sums, [](const auto& a, const auto& b) { return a.second[0] > b.second[0]; });
  std::string fenced;
  for (const auto& [fence, sum] : sums) {
    const auto [n, us, longest] = sum;
    if (!fenced.empty()) fenced += "; ";
    fenced += std::format("{:#x} {:.1f} a frame, {:.2f} ms on average, {:.2f} at most", fence, static_cast<f64>(n) / frames,
                          static_cast<f64>(us) / 1e3 / static_cast<f64>(std::max<u64>(n, 1)),
                          static_cast<f64>(longest) / 1e3);
  }
  if (called.empty() && sums.empty()) return std::nullopt;
  return std::format(
      "the title's frame in the layer (LARP_CARD_TIMES), per frame over {:.0f} frames: its calls as ms inside (calls a "
      "frame, the longest in ms): {}; of the waits for a frame event {:.1f} a frame slept, {:.2f} ms; from the title's "
      "signal of a fence to the fence's value: {}",
      frames, called, static_cast<f64>(slept_count) / frames, static_cast<f64>(slept_us) / 1e3 / frames,
      sums.empty() ? std::string("none signalled") : fenced);
}

void reset() {
  for (auto& stripe : g_after_present)
    for (auto& row : stripe.rows)
      for (auto& c : row) c.store(0, kRelaxed);
  g_present_at.store(0, kRelaxed);
  for (auto& row : g_in)
    for (auto& c : row) c.store(0, kRelaxed);
  for (auto& c : g_slept) c.store(0, kRelaxed);
  {
    Fences& f = fences();
    const std::lock_guard guard(f.lock);
    f.pending.clear();
    f.sums.clear();
  }
  for (Place& p : g_sleeps) {
    p.at.store(0, kRelaxed);
    for (auto& c : p.sums) c.store(0, kRelaxed);
  }
  t_inside = false;
  t_last_sleep = {};
}

std::array<std::array<u64, 3>, kCalls> calls() noexcept {
  std::array<std::array<u64, 3>, kCalls> out{};
  for (usize c = 0; c < kCalls; ++c)
    for (usize i = 0; i < 3; ++i) out[c][i] = g_in[c][i].load(kRelaxed);
  return out;
}

std::array<u64, 2> slept_sums() noexcept { return {g_slept[0].load(kRelaxed), g_slept[1].load(kRelaxed)}; }

std::vector<std::pair<uptr, std::array<u64, 3>>> fence_sums() {
  Fences& f = fences();
  const std::lock_guard guard(f.lock);
  return f.sums;
}

usize fences_pending() {
  Fences& f = fences();
  const std::lock_guard guard(f.lock);
  return f.pending.size();
}

std::vector<std::pair<uptr, PlaceSums>> place_sums() {
  std::vector<std::pair<uptr, PlaceSums>> out;
  for (Place& p : g_sleeps) {
    PlaceSums sums{};
    for (usize i = 0; i < 4; ++i) sums[i] = p.sums[i].load(kRelaxed);
    if (sums[0] > 0) out.emplace_back(p.at.load(kRelaxed), sums);
  }
  return out;
}

u64 happened_total(Then what) noexcept {
  u64 total = 0;
  for (const auto& stripe : g_after_present)
    for (const auto& c : stripe.rows[static_cast<usize>(what)]) total += c.load(kRelaxed);
  return total;
}

}  // namespace detail

}  // namespace larp::gpu::framewaits
