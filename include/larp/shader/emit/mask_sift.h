#pragma once

#include <algorithm>
#include <optional>
#include <vector>

#include "larp/shader/structure.h"

namespace larp::shader::emit::mask_sift {

// A local copy of a single guard. Terminals 0 and 1 are false and true.
// Other nodes follow their children. Variable numbers keep the ordering
// of the source diagram until the first swap.
struct Node {
  u32 var, lo, hi;
};

struct Plan {
  std::vector<Node> nodes{{}, {}};
  u32 root = 0;

  // Exchange two adjacent variables by splitting both arms of x on y.
  // No path crosses a third variable between them. Rebuild only reachable
  // nodes and intern identical decisions in this order.
  [[nodiscard]] Plan swap_adjacent(u32 x, u32 y) const {
    Plan out;
    out.nodes.reserve(nodes.size());
    structure::detail::BoolTable unique;
    std::vector<u32> memo(nodes.size());
    const auto make = [&](u32 v, u32 lo, u32 hi) {
      if (lo == hi) return lo;
      if (const auto hit = unique.find(v, lo, hi)) return hit->id;
      const u32 id = static_cast<u32>(out.nodes.size());
      out.nodes.push_back({v, lo, hi});
      unique.insert(v, lo, hi, structure::Bool{id});
      return id;
    };
    const auto visit = [&](auto&& self, u32 i) -> u32 {
      if (i < 2) return i;
      if (memo[i]) return memo[i];
      const auto [v, a, b] = nodes[i];
      if (v != x) {
        const u32 lo = self(self, a);
        const u32 hi = self(self, b);
        return memo[i] = make(v, lo, hi);
      }
      const auto split = [&](u32 child, bool high) {
        const Node& n = nodes[child];
        if (child >= 2 && n.var == y) child = high ? n.hi : n.lo;
        return self(self, child);
      };
      const u32 a0 = split(a, false), a1 = split(a, true);
      const u32 b0 = split(b, false), b1 = split(b, true);
      const u32 lo = make(x, a0, b0);
      const u32 hi = make(x, a1, b1);
      return memo[i] = make(y, lo, hi);
    };
    out.root = visit(visit, root);
    return out;
  }

  void sift() {
    std::vector<u32> order;
    for (usize i = 2; i < nodes.size(); ++i) order.push_back(nodes[i].var);
    std::ranges::sort(order);
    order.erase(std::unique(order.begin(), order.end()), order.end());
    if (order.size() > 24) return;
    const auto original = order;
    for (const u32 var : original) {
      const usize at = static_cast<usize>(std::ranges::find(order, var) - order.begin());
      Plan best = *this;
      auto best_order = order;
      for (bool down : {false, true}) {
        Plan trial = *this;
        auto path = order;
        for (usize i = at; down ? i + 1 < path.size() : i != 0;) {
          const usize j = down ? i : i - 1;
          trial = trial.swap_adjacent(path[j], path[j + 1]);
          if (trial.nodes.size() > 512) break;
          std::swap(path[j], path[j + 1]);
          if (trial.nodes.size() < best.nodes.size()) {
            best = trial;
            best_order = path;
          }
          i = down ? j + 1 : j;
        }
      }
      *this = std::move(best);
      order = std::move(best_order);
    }
  }
};

}  // namespace larp::shader::emit::mask_sift
