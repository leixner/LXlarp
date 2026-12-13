// Assign alternating scratch pairs to exchanges between two waves. The
// only possible hazard is reusing the previous exchange's pair before
// both waves have read it. Each intervening exchange already synchronizes
// the whole group after its stores and before its reads.
#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace larp::shader::emit::exchange {

struct Choice {
  unsigned first = 0;
  bool fence = true;
};

inline std::vector<Choice> schedule(const std::vector<std::vector<std::size_t>>& predecessors,
                                    std::span<const std::size_t> counts) {
  const auto n = counts.size();
  std::vector<Choice> result(n);
  if (predecessors.size() != n) return result;
  std::vector<std::size_t> seen(n, n), stack;
  std::vector<std::vector<std::size_t>> prior(n);
  // Build the exchange graph through blocks that do not touch either
  // pair. Limit compile work on pathological control flow.
  std::size_t budget = 1'000'000;
  for (std::size_t i = 0; i < n; ++i) {
    if (!counts[i]) continue;
    stack = predecessors[i];
    while (!stack.empty()) {
      const auto b = stack.back();
      stack.pop_back();
      if (!budget || b >= n) return result;
      --budget;
      if (seen[b] == i) continue;
      seen[b] = i;
      if (counts[b]) prior[i].push_back(b);
      else stack.insert(stack.end(), predecessors[b].begin(), predecessors[b].end());
    }
  }
  const auto last = [&](std::size_t b) {
    return result[b].first ^ static_cast<unsigned>((counts[b] - 1) & 1);
  };
  // Numbering order affects only the heuristic. Recheck every incoming
  // edge, including back edges, after all assignments are final.
  for (std::size_t i = 0; i < n; ++i) {
    unsigned used = 0;
    for (const auto b : prior[i]) if (b < i) used |= 1u << last(b);
    if (used == 1) result[i].first = 1;
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (!counts[i]) continue;
    result[i].fence = false;
    for (const auto b : prior[i]) {
      if (last(b) == result[i].first) result[i].fence = true;
    }
  }
  return result;
}

}  // namespace larp::shader::emit::exchange
