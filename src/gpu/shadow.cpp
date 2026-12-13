#include "larp/gpu/shadow.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <mutex>

#if defined(_MSC_VER) && defined(_M_X64)
#include <immintrin.h>
#include <intrin.h>
#define LARP_SHADOW_AVX2 1
#endif

namespace larp::gpu::shadow {

std::vector<Range> joined(std::vector<Range> ranges) {
  if (ranges.size() < 2) return ranges;
  std::sort(ranges.begin(), ranges.end());
  // Compact in the caller's storage. The next output never passes the input.
  usize used = 1;
  for (usize i = 1; i < ranges.size(); ++i) {
    const auto [from, to] = ranges[i];
    auto& end = ranges[used - 1].second;
    if (from <= end)
      end = std::max(end, to);
    else
      ranges[used++] = {from, to};
  }
  ranges.resize(used);
  return ranges;
}

std::vector<Range> outside(usize from, usize to, std::vector<Range> skip) {
  std::sort(skip.begin(), skip.end());
  std::vector<Range> out;
  usize at = from;
  for (const auto& [a, b] : skip) {
    if (b <= at) continue;
    if (a >= to) break;
    if (a > at) out.emplace_back(at, a);
    at = std::max(at, b);
  }
  if (at < to) out.emplace_back(at, to);
  return out;
}

namespace detail {
namespace {

constexpr usize kDiffChunk = 32;

std::mutex g_pool_mu;
std::vector<std::vector<u8>> g_pool;

#ifdef LARP_SHADOW_AVX2
bool has_avx2() noexcept {
  static const bool has = [] {
    int regs[4] = {};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuid(regs, 1);
    // OSXSAVE and AVX, and the system keeps the YMM state.
    if ((regs[2] & (1 << 27)) == 0 || (regs[2] & (1 << 28)) == 0) return false;
    if ((_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
  }();
  return has;
}

// Bit i set: byte i of the 32 at `a` equals byte i at `b`.
u32 equal_mask(const u8* a, const u8* b) noexcept {
  const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
  const __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
  return static_cast<u32>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(x, y)));
}

std::vector<Range> changed_runs_avx2(std::span<const u8> now, std::span<const u8> was) {
  const usize n = std::min(now.size(), was.size());
  const u8* const a = now.data();
  const u8* const b = was.data();
  std::vector<Range> runs;
  usize i = 0;
  while (i < n) {
    while (i + 32 <= n) {
      const u32 eq = equal_mask(a + i, b + i);
      if (eq == ~u32{0}) {
        i += 32;
      } else {
        i += static_cast<usize>(std::countr_zero(~eq));
        break;
      }
    }
    while (i + 8 <= n && std::memcmp(a + i, b + i, 8) == 0) i += 8;
    while (i < n && a[i] == b[i]) ++i;
    if (i >= n) break;
    const usize first = i;
    while (i + 32 <= n) {
      const u32 eq = equal_mask(a + i, b + i);
      if (eq == 0) {
        i += 32;
      } else {
        i += static_cast<usize>(std::countr_zero(eq));
        break;
      }
    }
    while (i < n && a[i] != b[i]) ++i;
    runs.emplace_back(first, i - first);
  }
  return runs;
}
#endif

}  // namespace

std::optional<u64> grid_start(u64 offset, u64 element, u64 lead) noexcept {
  constexpr u64 kLine = u64{1} << 16;
  if (element == 0) return std::nullopt;
  if (lead + offset < lead) return std::nullopt;
  const u64 at = lead + offset;
  const auto fits = [at, element](u64 from) { return from <= at && (at - from) % element == 0; };
  // (The Rust's sums wrap nowhere for the leads and elements there are; a
  // line past the view's byte never fits, so the walk ends there.)
  for (u64 k = 1; k < element; ++k) {
    if (k > (~u64{0} - lead) / kLine) break;
    const u64 from = lead + k * kLine;
    if (from > at) break;
    if (fits(from)) return from;
  }
  for (u64 k = 1; k < element; ++k) {
    if (k > lead / kLine) break;
    const u64 from = lead - k * kLine;
    if (fits(from)) return from;
  }
  return std::nullopt;
}

u64 cover(std::span<const std::pair<u64, u64>> windows) noexcept {
  u64 covered = 0, reached = 0;
  for (const auto& [start, bytes] : windows) {
    const u64 end = start + bytes;
    if (end > reached) {
      covered += end - std::max(start, reached);
      reached = end;
    }
  }
  return covered;
}

std::array<u64, 6> windows_held(std::span<const WindowHeld> windows) {
  std::unordered_set<usize> seen;
  std::array<u64, 6> out{};
  for (const WindowHeld& w : windows) {
    if (!seen.insert(w.copy).second) continue;
    out[0] += 1;
    out[1] += w.bytes;
    if (w.holders > 1) {
      out[2] += 1;
      out[3] += w.bytes;
    }
    if (w.references > 1) {
      out[4] += 1;
      out[5] += w.bytes;
    }
  }
  return out;
}

std::optional<usize> first_difference(std::span<const u8> a, std::span<const u8> b) noexcept {
  const usize len = std::min(a.size(), b.size());
  const usize chunks = len / kDiffChunk;
  usize offset = chunks * kDiffChunk, end = len;
  for (usize c = 0; c < chunks; ++c) {
    if (std::memcmp(a.data() + c * kDiffChunk, b.data() + c * kDiffChunk, kDiffChunk) != 0) {
      offset = c * kDiffChunk;
      end = offset + kDiffChunk;
      break;
    }
  }
  for (usize i = offset; i < end; ++i)
    if (a[i] != b[i]) return i;
  return std::nullopt;
}

std::optional<usize> last_difference(std::span<const u8> a, std::span<const u8> b) noexcept {
  const usize len = std::min(a.size(), b.size());
  const usize chunks = len / kDiffChunk;
  for (usize i = len; i > chunks * kDiffChunk; --i)
    if (a[i - 1] != b[i - 1]) return i - 1;
  for (usize c = chunks; c > 0; --c) {
    const usize base = (c - 1) * kDiffChunk;
    if (std::memcmp(a.data() + base, b.data() + base, kDiffChunk) == 0) continue;
    for (usize i = kDiffChunk; i > 0; --i)
      if (a[base + i - 1] != b[base + i - 1]) return base + i - 1;
  }
  return std::nullopt;
}

std::vector<Range> changed_runs_scalar(std::span<const u8> now, std::span<const u8> was) {
  const usize n = std::min(now.size(), was.size());
  std::vector<Range> runs;
  usize i = 0;
  while (i < n) {
    while (i + 8 <= n && std::memcmp(now.data() + i, was.data() + i, 8) == 0) i += 8;
    while (i < n && now[i] == was[i]) ++i;
    if (i >= n) break;
    const usize first = i;
    while (i < n && now[i] != was[i]) ++i;
    runs.emplace_back(first, i - first);
  }
  return runs;
}

std::vector<Range> changed_runs(std::span<const u8> now, std::span<const u8> was) {
#ifdef LARP_SHADOW_AVX2
  if (std::min(now.size(), was.size()) >= 32 && has_avx2()) return changed_runs_avx2(now, was);
#endif
  return changed_runs_scalar(now, was);
}

void merge_piece(std::span<const u8> now, std::span<const u8> was, std::span<u8> title, usize at,
                 std::vector<Range>& runs) {
  for (const auto& [a, n] : changed_runs(now, was)) {
    if (std::memcmp(title.data() + a, now.data() + a, n) != 0) {
      std::memcpy(title.data() + a, now.data() + a, n);
      runs.emplace_back(at + a, n);
    }
  }
}

void Flights::declare(const Range& range, u64 number) {
  auto& f = map_[range];
  if (f.first == 0 || f.second != number) {
    f.first += 1;
    f.second = number;
  }
}

std::vector<Range> Flights::done(std::span<const Range> ranges) {
  std::vector<Range> free;
  for (const Range& range : ranges) {
    const auto f = map_.find(range);
    if (f == map_.end()) {
      free.push_back(range);
      continue;
    }
    if (f->second.first > 0) f->second.first -= 1;
    if (f->second.first == 0) {
      map_.erase(f);
      free.push_back(range);
    }
  }
  return free;
}

std::vector<u8> pooled(usize n) {
  std::vector<u8> v;
  {
    const std::lock_guard lock(g_pool_mu);
    const usize four = n > ~usize{0} / 4 ? ~usize{0} : n * 4;
    const usize most = std::max(four, usize{1} << 20);
    std::optional<usize> fit;
    for (usize i = 0; i < g_pool.size(); ++i) {
      const usize capacity = g_pool[i].capacity();
      if (capacity >= n && capacity <= most && (!fit || capacity < g_pool[*fit].capacity())) fit = i;
    }
    if (fit) {
      // (swap_remove)
      v = std::move(g_pool[*fit]);
      if (*fit + 1 != g_pool.size()) g_pool[*fit] = std::move(g_pool.back());
      g_pool.pop_back();
    }
  }
  if (v.capacity() < n) v.reserve(n);
  v.clear();
  return v;
}

void give_back(std::vector<u8> v) {
  if (v.capacity() == 0 || v.capacity() > kSnapshotPoolKept) return;
  // (What is dropped is freed outside the lock.)
  std::vector<std::vector<u8>> dropped;
  const std::lock_guard lock(g_pool_mu);
  g_pool.push_back(std::move(v));
  std::stable_sort(g_pool.begin(), g_pool.end(),
                   [](const std::vector<u8>& a, const std::vector<u8>& b) { return a.capacity() > b.capacity(); });
  while (g_pool.size() > 8) {
    dropped.push_back(std::move(g_pool[8]));
    g_pool.erase(g_pool.begin() + 8);
  }
  usize total = 0, i = 0;
  while (i < g_pool.size()) {
    const usize capacity = g_pool[i].capacity();
    const usize next = total + capacity < total ? ~usize{0} : total + capacity;
    if (next <= kSnapshotPoolKept) {
      total = next;
      ++i;
    } else {
      dropped.push_back(std::move(g_pool[i]));
      g_pool.erase(g_pool.begin() + static_cast<std::ptrdiff_t>(i));
    }
  }
}

std::vector<usize> pool_capacities() {
  const std::lock_guard lock(g_pool_mu);
  std::vector<usize> out;
  out.reserve(g_pool.size());
  for (const auto& v : g_pool) out.push_back(v.capacity());
  return out;
}

void pool_clear() {
  std::vector<std::vector<u8>> dropped;
  const std::lock_guard lock(g_pool_mu);
  std::swap(dropped, g_pool);
}

}  // namespace detail

}  // namespace larp::gpu::shadow
