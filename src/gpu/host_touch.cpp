// host.rs's touch algebra (gpu-host-11a; see host_touch.h).
#include "larp/gpu/shadow_copy.h"

#include "larp/gpu/host_touch.h"

#include <algorithm>

#include "larp/gpu/queues.h"
#include "larp/gpu/shadow.h"

namespace larp::gpu::host {

namespace {

TouchCalls g_calls = real_touch_calls();

const TouchCalls& c() noexcept { return g_calls; }

void add(RangesOf& to, usize shadow, usize from, usize end) { to[shadow].emplace_back(from, end); }

usize key(const std::shared_ptr<shadow::Shadow>& s) { return reinterpret_cast<usize>(s.get()); }

TexUse& use_of(std::unordered_map<usize, TexUse>& textures, usize k) {
  return textures.try_emplace(k, TexUse{false, false}).first->second;
}

bool ranges_in(const RangesOf& m, usize k, std::span<const std::pair<usize, usize>> w) {
  const auto it = m.find(k);
  return it != m.end() && ranges_meet(it->second, w);
}

}  // namespace

const TouchCalls& touch_calls() noexcept { return g_calls; }

void set_touch_calls(const TouchCalls& calls) noexcept {
  const TouchCalls real = real_touch_calls();
  g_calls = calls;
  if (g_calls.joined == nullptr) g_calls.joined = real.joined;
  if (g_calls.unordered == nullptr) g_calls.unordered = real.unordered;
}

TouchCalls real_touch_calls() noexcept {
  TouchCalls r;
  r.joined = [](std::vector<std::pair<usize, usize>> ranges) { return shadow::joined(std::move(ranges)); };
  r.unordered = queues::unordered;
  return r;
}

// ---- Touch ----

Touch Touch::of(std::span<const list::HostList* const> runs, std::span<const usize> card,
                const list::PreludeNotes& noted, u64 from) {
  Touch t;
  t.from = from;
  for (const list::HostList* list : runs) {
    t.rt_read |= list->rt_read.load(std::memory_order_relaxed);
    t.rt_write |= list->rt_write.load(std::memory_order_relaxed);
    {
      const std::lock_guard lock(list->named_mu);
      if (t.textures.empty() && !list->named.empty()) t.textures.reserve(list->named.size());
      list->named.for_each([&](const usize& k, const list::Named& n) { use_of(t.textures, k).write |= n.write; });
    }
    {
      const std::lock_guard lock(list->deferred_mu);
      const usize held = list->deferred.copies_held.size();
      if (t.held.empty() && held != 0) t.held.reserve(held);
      for (const Step& step : list->deferred.copies) {
        switch (step.kind) {
          case Step::Kind::Refresh:
          case Step::Kind::Exact:
            add(t.reads, key(step.copy), step.src, step.src + step.len);
            break;
          case Step::Kind::GpuWrite:
            add(t.writes, key(step.copy), step.src, step.src + step.len);
            break;
          default:
            break;
        }
      }
      list->deferred.copies_held.for_each([&](const usize& k, const std::shared_ptr<shadow::Shadow>&) { t.held.insert(k); });
    }
    {
      const std::lock_guard lock(list->card_declared_mu);
      for (const auto& [shadow, address, len] : list->card_declared) add(t.writes, key(shadow), address, address + len);
    }
    {
      const std::lock_guard lock(list->card_closed_mu);
      for (const auto& [shadow, address, len, source] : list->card_closed) {
        add(t.writes, key(shadow), address, address + len);
        add(t.steps, key(source), address, address + len);
      }
    }
    {
      const std::lock_guard lock(list->card_reads_mu);
      for (const auto& [shadow, a, b] : list->card_reads) add(t.steps, shadow, a, b);
    }
  }
  // The layer's own: a texture taken to a copy layout and back.
  for (const usize k : noted.moves) use_of(t.textures, k).bracket = true;
  t.fills.insert(noted.read.begin(), noted.read.end());
  t.card.insert(card.begin(), card.end());
  for (RangesOf* m : {&t.reads, &t.writes, &t.steps}) {
    for (auto& [k, ranges] : *m) ranges = c().joined(std::exchange(ranges, {}));
  }
  return t;
}

bool Touch::names(usize shadow) const {
  return held.contains(shadow) || reads.contains(shadow) || writes.contains(shadow) || steps.contains(shadow) ||
         card.contains(shadow) || fills.contains(shadow);
}

// ---- FlightTouch ----

FlightTouch FlightTouch::ready(std::unique_ptr<Touch> touch) {
  FlightTouch f;
  f.ready_ = std::move(touch);
  return f;
}

FlightTouch FlightTouch::pending(list::PreludeNotes noted, u64 from) {
  FlightTouch f;
  f.pending_ = std::make_unique<Pending>();
  f.pending_->noted = std::move(noted);
  f.pending_->from = from;
  return f;
}

// ---- the order between the host queues ----

namespace {

// With no diagnostic consumer, the first ordering hazard suffices. Looking
// up the smaller texture set in the larger is symmetric even for brackets.
template <bool count_pairs>
Shared compare_touches(const Touch& a, const Touch& b) {
  if (a.textures.size() > b.textures.size()) return compare_touches<count_pairs>(b, a);
  Shared s;
  for (const auto& [k, u] : a.textures) {
    const auto it = b.textures.find(k);
    if (it == b.textures.end()) continue;
    const TexUse& v = it->second;
    if (u.write || v.write) {
      s.order = true;
      s.textures = true;
    } else if (u.bracket || v.bracket) {
      s.order = true;
    }
    if constexpr (!count_pairs) {
      if (s.order) return s;
    }
  }
  const std::array<std::pair<const Touch*, const Touch*>, 2> ways{{{&a, &b}, {&b, &a}}};
  for (const auto& [x, y] : ways) {
    for (const auto& [k, w] : x->writes) {
      if (ranges_in(y->reads, k, w) || ranges_in(y->writes, k, w)) {
        s.order = true;
        s.ranges = true;
        if constexpr (!count_pairs) return s;
      }
      if (ranges_in(y->steps, k, w) || y->card.contains(k) || y->fills.contains(k)) s.order = true;
      if constexpr (!count_pairs) {
        if (s.order) return s;
      }
    }
    if (std::ranges::any_of(x->fills, [&](usize k) { return y->card.contains(k); })) s.order = true;
  }
  if (!a.card.empty() && !b.card.empty()) s.order = true;
  // A ray-tracing structure or positions write on one queue is ordered against any ray-tracing read or write on
  // the other (upstream #5507: built or copied structures traversed meanwhile on the other queue hung the card);
  // reads together, and other compute, still overlap.
  if ((a.rt_write && (b.rt_read || b.rt_write)) || (b.rt_write && a.rt_read)) s.order = true;
  if constexpr (count_pairs) {
    s.held = std::ranges::any_of(a.held, [&](usize k) { return b.names(k); }) ||
             std::ranges::any_of(b.held, [&](usize k) { return a.names(k); });
  }
  return s;
}

}  // namespace

Shared meet(const Touch& a, const Touch& b) { return compare_touches<true>(a, b); }

u32 untold(const Touch& t, const Touch& newest) {
  u32 n = 0;
  for (const auto& [k, u] : t.textures) {
    if (u.bracket && !u.write && !newest.textures.contains(k)) ++n;
  }
  return n;
}

u32 bracketed(const Touch& t, const Touch& f, u64 floor) {
  const bool into = floor > f.from;
  u32 n = 0;
  for (const auto& [k, u] : f.textures) {
    if (u.bracket && (into || !u.write) && !t.textures.contains(k)) ++n;
  }
  return n;
}

std::pair<u64, std::optional<Untold>> across(usize queue, const Touch& t, std::span<const FlightAt> flights,
                                             u64 waited, u64 floor) {
  u64 shared = 0;
  std::array<u64, 3> pairs{};
  u64 latest = 0;
  std::array<u32, 2> found{};
  // Fences are in submission order. The newest conflict subsumes earlier
  // waits. Still total every bracket and preserve full diagnostic callbacks.
  const bool count_pairs = c().unordered != queues::unordered;
  bool ordered = false;
  for (usize i = flights.size(); i > 0; --i) {
    const FlightAt& f = flights[i - 1];
    if (f.touch == nullptr) {
      if (!ordered) shared = f.fence;
      ordered = true;
      continue;
    }
    if (count_pairs || !ordered) {
      const Shared s = count_pairs ? meet(t, *f.touch) : compare_touches<false>(t, *f.touch);
      if (s.order && !ordered) {
        shared = f.fence;
        ordered = true;
      }
      pairs[0] += s.textures ? 1 : 0;
      pairs[1] += s.ranges ? 1 : 0;
      pairs[2] += s.held ? 1 : 0;
    }
    if (f.fence > waited) {
      const u32 n = bracketed(t, *f.touch, floor);
      if (n > 0) {
        if (latest == 0) latest = f.fence;
        found[1] += n;
      }
    }
  }
  c().unordered(queue, pairs);
  if (!flights.empty() && flights.back().touch != nullptr && flights.back().fence > waited) {
    const u32 n = untold(t, *flights.back().touch);
    if (n > 0) {
      latest = flights.back().fence;
      found[0] = n;
    }
  }
  if (latest > 0) return {shared, Untold{latest, found}};
  return {shared, std::nullopt};
}

bool ranges_meet(std::span<const std::pair<usize, usize>> ranges, std::span<const std::pair<usize, usize>> other) {
  return std::ranges::any_of(other, [&](const std::pair<usize, usize>& r) { return touches(ranges, r.first, r.second); });
}

bool touches(std::span<const std::pair<usize, usize>> ranges, usize from, usize to) {
  if (from >= to) return false;
  const auto at = std::ranges::partition_point(ranges, [&](const std::pair<usize, usize>& r) { return r.second <= from; });
  return at != ranges.end() && at->first < to;
}

}  // namespace larp::gpu::host
