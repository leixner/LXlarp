#pragma once

#include <algorithm>
#include <array>
#include <cstdlib>
#include <span>
#include <vector>
#include <string_view>

namespace larp::gpu::scatter {

inline bool enabled() {
#ifdef _WIN32
  static const bool on = [] {
    const char* value = std::getenv("LARP_HEAP_SCATTER");
    return value && std::string_view(value) == "1";
  }();
  return on;
#else
  return false;
#endif
}

// ByteAddressBuffer offsets are unsigned dwords expressed in bytes.
// Bound long loops and leave larger copies to the native copy engine.
constexpr bool fits(unsigned long long offset, unsigned long long at, unsigned long long bytes) {
  return bytes && bytes <= (1u << 20) && ((offset | at | bytes) & 3) == 0 &&
         offset <= (1ull << 32) - bytes && at <= (1ull << 32) - bytes;
}

// For a single destination and independent upload sources. Keep every connected
// component of overlapping writes together, including transitive overlaps.
// Bound the scan for exceptional ranges and leave dense cases on the old path.
template<class Copy>
bool split(std::span<const Copy> input, std::vector<Copy>& gpu, std::vector<Copy>& native) {
  std::array<std::size_t, 8> index{};
  std::size_t count = 0;
  for (std::size_t i = 0; i < input.size(); ++i) {
    const auto& c = input[i];
    if (!fits(c.offset, c.at, c.len)) {
      if (count == index.size() || c.at > ~0ull - c.len) return false;
      index[count++] = i;
    }
  }
  if (!count) return false;
  for (std::size_t k = 0; k < count; ++k) {
    const auto& a = input[index[k]];
    for (std::size_t i = 0; i < input.size(); ++i) {
      const auto& b = input[i];
      if (a.at >= b.at + b.len || b.at >= a.at + a.len) continue;
      const auto end = index.begin() + static_cast<std::ptrdiff_t>(count);
      if (std::find(index.begin(), end, i) != end) continue;
      if (count == index.size()) return false;
      index[count++] = i;
    }
  }
  if (input.size() - count < 64) return false;
  std::sort(index.begin(), index.begin() + static_cast<std::ptrdiff_t>(count));
  gpu.reserve(input.size() - count);
  native.reserve(count);
  std::size_t k = 0;
  for (std::size_t i = 0; i < input.size(); ++i) {
    if (k < count && index[k] == i) {
      native.push_back(input[i]);
      ++k;
    } else {
      gpu.push_back(input[i]);
    }
  }
  return true;
}
}  // namespace larp::gpu::scatter
