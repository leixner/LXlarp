#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>

namespace larp::gpu::pipeline::neighbors {

struct PriorDraw {
  bool drawn;
  bool quad;
};

// Predictions never enter the history files. Only an actual first
// draw can turn one into a retained entry for the next session.
struct Ranked {
  static constexpr std::size_t limit = 64;
  static constexpr std::size_t row_size = 35;
  static constexpr std::size_t max_bytes = 2 * limit * row_size;
  std::unordered_set<std::string> bases, variants;

  static Ranked parse(std::string_view input) {
    Ranked out;
    if (input.size() > max_bytes || input.size() % row_size) return {};
    while (!input.empty()) {
      const auto row = input.substr(0, row_size);
      input.remove_prefix(row_size);
      if ((row[0] != 'B' && row[0] != 'Q') || row[1] != ' ' || row.back() != '\n') return {};
      const auto id = row.substr(2, 32);
      auto& target = row[0] == 'B' ? out.bases : out.variants;
      if (id.find_first_not_of("0123456789abcdef") != std::string_view::npos ||
          target.size() >= limit || !target.emplace(id).second) return {};
    }
    return out;
  }

  PriorDraw take(const std::string& id, PriorDraw prior, bool mask) {
    return {!prior.drawn && bases.erase(id) != 0, mask && !prior.quad && variants.erase(id) != 0};
  }
};

// A single hole between two draws is weak evidence when almost no
// permutations with this graphics state were used. A dense run still
// qualifies even for a state never drawn before.
struct StateUse {
  std::size_t listed = 0;
  std::size_t used = 0;

  void note(bool drawn) {
    ++listed;
    if (drawn) ++used;
  }

  bool frequent() const { return listed != 0 && used >= 1 + (listed - 1) / 25; }
};

// Look only at previous sessions. Adding a prediction to the input here
// would turn a single cluster into an unbounded chain of speculative work.
struct NeighborBudget {
  std::size_t bases = 384;
  std::size_t variants = 128;

  PriorDraw select(std::span<const PriorDraw> history, std::size_t i, bool mask, bool allow_gap = true) {
    if (i >= history.size()) return {};
    const bool gap = i > 0 && i + 1 < history.size() && history[i - 1].drawn && history[i + 1].drawn;
    bool base = false, quad = false;
    if (bases && !history[i].drawn) {
      unsigned left = 0, right = 0;
      for (std::size_t n = 1; n <= 8; ++n) {
        if (i >= n && history[i - n].drawn) ++left;
        if (i + n < history.size() && history[i + n].drawn) ++right;
      }
      base = (gap && allow_gap) || left >= 7 || right >= 7;
      if (base) --bases;
    }
    if (variants && mask && !history[i].quad && gap && (history[i - 1].quad || history[i + 1].quad)) {
      quad = true;
      --variants;
    }
    return {base, quad};
  }
};

}  // namespace larp::gpu::pipeline::neighbors
