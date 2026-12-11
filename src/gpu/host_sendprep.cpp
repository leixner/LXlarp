// host/sendprep.rs (upstream larp #3326), the plan: see host_sendprep.h.
#include "larp/gpu/host_sendprep.h"

#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <string>
#include <string_view>

#include "larp/core/log.h"
#include "larp/gpu/host_defer.h"
#include "larp/gpu/host_plan.h"
#include "larp/gpu/host_settle.h"
#include "larp/gpu/host_touch.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/watch.h"

namespace larp::gpu::host::sendprep {

std::pair<usize, usize> page_align(usize from, usize to) noexcept {
  constexpr usize mask = watch::kPage - 1;
  const usize a = from & ~mask;
  const usize b = (to > ~usize{0} - mask ? ~usize{0} : to + mask) & ~mask;
  return {a, std::max(a, b)};
}

namespace {
usize add_sat(usize a, usize b) noexcept { return a > ~usize{0} - b ? ~usize{0} : a + b; }
usize mul_sat(usize a, usize b) noexcept { return b != 0 && a > ~usize{0} / b ? ~usize{0} : a * b; }
}  // namespace

Summary summary(std::span<const Deferred* const> hosts, const LineWrites* line) {
  Summary s;
  for (const Deferred* d : hosts) {
    s.weight += 1;
    for (const Step& step : d->copies) {
      s.weight += 1;
      switch (step.kind) {
        case Step::Kind::Copy: {
          s.weight += static_cast<u64>(step.len >> 16);
          const usize src_end = add_sat(step.src, step.len), dst_end = add_sat(step.dst, step.len);
          const auto [sa, sb] = page_align(step.src, src_end);
          const auto [da, db] = page_align(step.dst, dst_end);
          s.reads.push_back({0, sa, sb, ReadKind::Copy});
          s.reads.push_back({0, da, db, ReadKind::Copy});
          s.title_writes.emplace_back(da, db);
          if (line != nullptr && (touches(line->written, step.src, src_end) || touches(line->written, step.dst, dst_end)))
            s.writes.emplace_back(0, da, db);
          break;
        }
        case Step::Kind::Fill: {
          s.weight += static_cast<u64>(step.len >> 16);
          const auto [sa, sb] = page_align(step.src, add_sat(step.src, step.len));
          s.reads.push_back({0, sa, sb, ReadKind::Fill});
          break;
        }
        case Step::Kind::HostRead: {
          const auto [sa, sb] = page_align(step.src, add_sat(step.src, step.len));
          s.reads.push_back({0, sa, sb, ReadKind::Host});
          break;
        }
        case Step::Kind::Refresh:
        case Step::Kind::Exact: {
          const usize from = step.src, to = add_sat(step.src, step.len);
          const auto [pa, pb] = page_align(from, to);
          const usize mine = reinterpret_cast<usize>(step.copy.get());
          s.reads.push_back({mine, pa, pb, ReadKind::Refresh});
          if (step.copy != nullptr && !step.copy->carded() &&
              std::find(s.non_carded_refreshes.begin(), s.non_carded_refreshes.end(), mine) ==
                  s.non_carded_refreshes.end())
            s.non_carded_refreshes.push_back(mine);
          if (step.kind == Step::Kind::Refresh && line != nullptr &&
              touches_other(line->written, line->by_copy, mine, from, to)) {
            for (const auto& [o, a, b] : line->by_copy) {
              if (o == mine || !(a < to && from < b)) continue;
              const auto [oa, ob] = page_align(std::max(a, from), std::min(b, to));
              s.writes.emplace_back(o, oa, ob);
            }
          }
          break;
        }
        case Step::Kind::GpuWrite: {
          const auto [wa, wb] = page_align(step.src, add_sat(step.src, step.len));
          s.writes.emplace_back(reinterpret_cast<usize>(step.copy.get()), wa, wb);
          break;
        }
        case Step::Kind::Run: s.run = true; break;
        case Step::Kind::Host: break;
      }
    }
    for (const Back& back : d->backs) {
      const auto [row, rows, pitch] = back.rows;
      if (row > 0 && rows > 0) {
        const usize span = add_sat(mul_sat(rows - 1, pitch), row);
        const auto [ba, bb] = page_align(back.dst, add_sat(back.dst, span));
        s.writes.emplace_back(0, ba, bb);
      }
    }
  }
  return s;
}

void Prefix::take(const Summary& s) {
  std::vector<std::pair<usize, usize>> w;
  w.reserve(s.writes.size());
  for (const auto& [o, a, b] : s.writes) w.emplace_back(a, b);
  join_ranges(written, w);
  join_copy_ranges(by_copy, s.writes);
  std::vector<std::pair<usize, usize>> r;
  r.reserve(s.reads.size());
  for (const Read& x : s.reads) r.emplace_back(x.from, x.to);
  join_ranges(read, r);
  for (const usize copy : s.non_carded_refreshes)
    if (std::find(non_carded_refreshes.begin(), non_carded_refreshes.end(), copy) == non_carded_refreshes.end())
      non_carded_refreshes.push_back(copy);
}

bool touches_same(std::span<const std::tuple<usize, usize, usize>> by_copy, usize copy, usize from,
                  usize to) noexcept {
  if (copy == 0 || from >= to) return false;
  return std::any_of(by_copy.begin(), by_copy.end(), [&](const auto& r) {
    const auto& [owner, a, b] = r;
    return owner == copy && a < to && b > from;
  });
}

bool is_cut_safe(const Prefix& p, std::span<const Summary> rest) {
  for (const Summary& s : rest)
    if (s.run) return false;
  if (!p.non_carded_refreshes.empty()) {
    for (const Summary& s : rest)
      for (const usize copy : s.non_carded_refreshes)
        if (std::find(p.non_carded_refreshes.begin(), p.non_carded_refreshes.end(), copy) !=
            p.non_carded_refreshes.end())
          return false;
  }
  for (const Summary& s : rest)
    for (const auto& [a, b] : s.title_writes)
      if (touches(p.read, a, b)) return false;
  if (p.written.empty()) return true;
  // Each host copy's refreshes in the rest as one page-aligned envelope [min from, max to), as Batch::add widens
  // them: one meeting a write of another copy or a read back blocks the cut (touches_other); a widened one (more
  // than one refresh) over a GPU write of the same copy too, as Batch::update would upload the stale host page in
  // between over what the first part's shaders wrote.
  struct Envelope {
    usize copy, from, to, count;
  };
  std::vector<Envelope> envelopes;
  for (const Summary& s : rest) {
    for (const Read& r : s.reads) {
      if (r.kind != ReadKind::Refresh) continue;
      const auto e = std::find_if(envelopes.begin(), envelopes.end(), [&](const Envelope& x) { return x.copy == r.copy; });
      if (e != envelopes.end()) {
        e->from = std::min(e->from, r.from);
        e->to = std::max(e->to, r.to);
        ++e->count;
      } else {
        envelopes.push_back({r.copy, r.from, r.to, 1});
      }
    }
  }
  for (const Envelope& e : envelopes) {
    if (touches_other(p.written, p.by_copy, e.copy, e.from, e.to)) return false;
    if (e.count > 1 && touches_same(p.by_copy, e.copy, e.from, e.to)) return false;
  }
  for (const Summary& s : rest)
    for (const Read& r : s.reads)
      if (r.kind != ReadKind::Refresh && touches(p.written, r.from, r.to)) return false;
  return true;
}

std::vector<usize> plan_bounds(std::span<const Summary> sums) {
  const usize n = sums.size();
  if (n < 2) return {0, n};
  u64 total = 0;
  for (const Summary& s : sums) total += s.weight;
  if (total < kMinWeight) return {0, n};
  const std::array<u64, kParts - 1> targets{total >> 1};
  std::vector<usize> bounds{0};
  usize t = 0, tries = 0;
  u64 weight = 0;
  Prefix prefix;
  for (usize j = 1; j < n; ++j) {
    weight += sums[j - 1].weight;
    prefix.take(sums[j - 1]);
    if (t >= targets.size() || weight < targets[t]) continue;
    if (is_cut_safe(prefix, sums.subspan(j))) {
      bounds.push_back(j);
      while (t < targets.size() && weight >= targets[t]) ++t;
      if (t >= targets.size()) break;
    } else if (++tries >= kMaxTries) {
      break;
    }
  }
  bounds.push_back(n);
  return bounds;
}

bool reaches_min_weight(std::span<const std::vector<const Deferred*>> hosts) {
  u64 weight = 0;
  for (const auto& group : hosts) {
    for (const Deferred* d : group) {
      weight += 1 + d->copies.size();
      if (weight >= kMinWeight) return true;
      for (const Step& step : d->copies) {
        if (step.kind != Step::Kind::Copy && step.kind != Step::Kind::Fill) continue;
        weight += static_cast<u64>(step.len >> 16);
        if (weight >= kMinWeight) return true;
      }
    }
  }
  return false;
}

namespace {
// 0 nothing forced, 1 off, 2 on.
std::atomic<u8> g_split_forced{0};

bool read_split() {
  char value[16];
  const DWORD n = GetEnvironmentVariableA("LARP_NEO_SPLIT_LATE_SUBMISSIONS", value, sizeof value);
  std::string_view v = n > 0 && n < sizeof value ? std::string_view(value, n) : std::string_view();
  while (!v.empty() && (v.front() == ' ' || (v.front() >= '\t' && v.front() <= '\r'))) v.remove_prefix(1);
  while (!v.empty() && (v.back() == ' ' || (v.back() >= '\t' && v.back() <= '\r'))) v.remove_suffix(1);
  const bool on = v == "1" || (v.size() == 2 && (v[0] == 'o' || v[0] == 'O') && (v[1] == 'n' || v[1] == 'N'));
  log_text(Level::Info, "larp_gpu::host",
           std::string("neo: large late submissions are sent in two closed groups (upstream #3326) "
                       "(LARP_NEO_SPLIT_LATE_SUBMISSIONS, off unless 1) on=") +
               (on ? "true" : "false"));
  return on;
}
}  // namespace

bool split_late_submissions() {
  if (const u8 f = g_split_forced.load(std::memory_order_relaxed); f != 0) return f == 2;
  static const bool on = read_split();
  return on;
}

namespace detail {
void set_split_for_tests(std::optional<bool> on) noexcept {
  g_split_forced.store(on ? (*on ? u8{2} : u8{1}) : u8{0}, std::memory_order_relaxed);
}
}  // namespace detail

}  // namespace larp::gpu::host::sendprep
