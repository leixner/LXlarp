#pragma once

#include <cstddef>
#include <span>

struct ID3D12CommandQueue;
struct ID3D12CommandList;

namespace larp::gpu {
namespace async_lane {
struct Lane;
// After execute(), use this queue for every subsequent signal or wait
// on the logical timeline. The next execute() may move the timeline.
ID3D12CommandQueue* active(const Lane& lane) noexcept;

// Use only existing ExecuteCommandLists boundaries. A null or absent
// mirror keeps its entire group on DIRECT, including any inserted list.
inline void select_groups(std::span<ID3D12CommandList*> lists,
                          std::span<ID3D12CommandList* const> mirrors,
                          std::span<const std::size_t> ends) {
  std::size_t start = 0;
  auto group = [&](std::size_t end) {
    for (std::size_t i = start; i < end; ++i) {
      if (!mirrors[i]) return;
    }
    for (std::size_t i = start; i < end; ++i) lists[i] = mirrors[i];
  };
  for (const auto end : ends) {
    if (end > mirrors.size() || end > lists.size() || end < start) return;
    group(end);
    start = end;
  }
  if (mirrors.size() == lists.size()) group(lists.size());
}
}
namespace host {
struct Host;
// The submit lock must cover both lookup and submission.
void* submission_queue(Host& host, std::size_t queue) noexcept;
}
}  // namespace larp::gpu
