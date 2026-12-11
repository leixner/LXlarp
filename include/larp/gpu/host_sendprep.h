#pragma once
// A large late submission sent as closed groups (upstream larp #3326, host/sendprep.rs; Neo's Rust patch
// upstream-open/0205; switch LARP_NEO_SPLIT_LATE_SUBMISSIONS, off unless 1): the plan of where its lists are cut,
// so the card starts on the first group while the second is prepared.
//
// A cut between lists[..j] and lists[j..] is taken only where the rest can neither invalidate nor depend on what
// the first part's preparation did: no Run step (work that may write title memory anywhere) in the rest; no title
// buffer copy in the rest over a watch::kPage-aligned range the first part reads; no read in the rest over a
// page-aligned write of the first part (a GPU write, a read back, a card copy in flight; a refresh of the same host
// copy is told apart with touches_other); no host copy without a card buffer refreshed in both parts.
//
// Only the plan is here: the C++ host has no late submission of its own yet (Host::execute_late, submit), so
// nothing calls it; execute_late_locked and sendprep::execute come with that port.

#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::host {
struct Deferred;
}

namespace larp::gpu::host::sendprep {

// Groups wanted for a large submission (one cut at half its weight).
inline constexpr usize kParts = 2;
// The least weight worth a split.
inline constexpr u64 kMinWeight = 96;
// Cut checks that may fail before the rest is sent as one group.
inline constexpr usize kMaxTries = 4;

enum class ReadKind : u8 { Refresh, Copy, Fill, Host };

// [from, to) widened to watch::kPage (64 KiB) bounds, as watch and Shadow::copy_stale see pages.
[[nodiscard]] std::pair<usize, usize> page_align(usize from, usize to) noexcept;

struct Read {
  usize copy = 0;  // the host copy (Refresh, Exact), else 0
  usize from = 0, to = 0;
  ReadKind kind = ReadKind::Copy;
};

// What one title list's host lists do, for the plan.
struct Summary {
  u64 weight = 0;
  // A step that may write title memory anywhere (Run).
  bool run = false;
  // What its steps read (page-aligned).
  std::vector<Read> reads;
  // What it writes for later preparation to see: (owner copy or 0, from, to), page-aligned.
  std::vector<std::tuple<usize, usize, usize>> writes;
  // Title memory its buffer copies write (page-aligned).
  std::vector<std::pair<usize, usize>> title_writes;
  // Host copies without a card buffer refreshed here.
  std::vector<usize> non_carded_refreshes;
};

// The line of flights' writes (Line::written, Line::by_copy) when the submission is planned.
struct LineWrites {
  std::span<const std::pair<usize, usize>> written;
  std::span<const std::tuple<usize, usize, usize>> by_copy;
};

// The summary of one title list from its host lists' deferred work (read under their deferred_mu by the caller).
[[nodiscard]] Summary summary(std::span<const Deferred* const> hosts, const LineWrites* line);

// What the lists before a cut did, joined.
struct Prefix {
  std::vector<std::pair<usize, usize>> written;
  std::vector<std::tuple<usize, usize, usize>> by_copy;
  std::vector<std::pair<usize, usize>> read;
  std::vector<usize> non_carded_refreshes;
  void take(const Summary& s);
};

// Whether [from, to) of `copy` meets a write of the first part that belongs to `copy` itself.
[[nodiscard]] bool touches_same(std::span<const std::tuple<usize, usize, usize>> by_copy, usize copy, usize from,
                                usize to) noexcept;
// Whether `rest` is closed against `p`: a cut before it is safe.
[[nodiscard]] bool is_cut_safe(const Prefix& p, std::span<const Summary> rest);
// The groups' bounds: 0, the cuts, sums.size().
[[nodiscard]] std::vector<usize> plan_bounds(std::span<const Summary> sums);
// Whether the lists reach kMinWeight, stopping as soon as they do (no summaries made for a small submission).
[[nodiscard]] bool reaches_min_weight(std::span<const std::vector<const Deferred*>> hosts);

// LARP_NEO_SPLIT_LATE_SUBMISSIONS (1 or on; read once, said once).
[[nodiscard]] bool split_late_submissions();
namespace detail {
void set_split_for_tests(std::optional<bool> on) noexcept;
}

}  // namespace larp::gpu::host::sendprep
