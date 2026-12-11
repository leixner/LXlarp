// A large late submission's cuts (upstream #3326, host/sendprep.rs's tests).
#include <vector>

#include "check.h"
#include "larp/gpu/host_defer.h"
#include "larp/gpu/host_sendprep.h"
#include "larp/gpu/watch.h"

using namespace larp;
namespace sp = larp::gpu::host::sendprep;

namespace {
std::vector<sp::Summary> heavy(usize n, u64 weight) {
  std::vector<sp::Summary> v(n);
  for (auto& s : v) s.weight = weight;
  return v;
}
bool eq(const std::vector<usize>& a, std::initializer_list<usize> b) { return a == std::vector<usize>(b); }
}  // namespace

TEST(gpu_sendprep_splits_independent_heavy_lists_into_groups) {
  CHECK(eq(sp::plan_bounds(heavy(8, 20)), {0, 4, 8}));
  // Too light, or one list: whole.
  CHECK(eq(sp::plan_bounds(heavy(4, 20)), {0, 4}));
  CHECK(eq(sp::plan_bounds(heavy(1, 500)), {0, 1}));
}

TEST(gpu_sendprep_refuses_a_cut_before_a_run_or_an_overlapping_write) {
  auto sums = heavy(8, 20);
  sums[7].run = true;
  CHECK(eq(sp::plan_bounds(sums), {0, 8}));

  // A title write in the rest over a page the first part reads, even other bytes of it.
  auto sums2 = heavy(4, 32);
  const auto [ra, rb] = sp::page_align(0x10'0000, 0x10'0100);
  const auto [wa, wb] = sp::page_align(0x10'8000, 0x10'8100);
  sums2[0].reads.push_back({0, ra, rb, sp::ReadKind::Copy});
  sums2[3].title_writes.emplace_back(wa, wb);
  CHECK(eq(sp::plan_bounds(sums2), {0, 4}));

  // A refresh of another copy over the first part's GPU write blocks; of the same (carded) copy it does not.
  auto sums3 = heavy(4, 32);
  sums3[0].writes.emplace_back(0xAAA, 0x40000, 0x50000);
  sums3[3].reads.push_back({0xBBB, 0x40000, 0x50000, sp::ReadKind::Refresh});
  CHECK(eq(sp::plan_bounds(sums3), {0, 4}));
  sums3[3].reads[0].copy = 0xAAA;
  CHECK(sp::plan_bounds(sums3).size() > 2);

  // A copy without a card buffer refreshed in both parts.
  auto sums4 = heavy(4, 32);
  sums4[0].non_carded_refreshes.push_back(0xCCC);
  sums4[3].non_carded_refreshes.push_back(0xCCC);
  CHECK(eq(sp::plan_bounds(sums4), {0, 4}));
}

TEST(gpu_sendprep_refuses_a_cut_where_the_rests_refresh_envelope_covers_a_write) {
  // Same copy: two refreshes in the rest, neither over the write, widened over it.
  auto sums = heavy(3, 32);
  sums[0].writes.emplace_back(0xAAA, 0x40000, 0x50000);
  sums[1].reads.push_back({0xAAA, 0x30000, 0x31000, sp::ReadKind::Refresh});
  sums[2].reads.push_back({0xAAA, 0x30000, 0x31000, sp::ReadKind::Refresh});
  sums[2].reads.push_back({0xAAA, 0x60000, 0x61000, sp::ReadKind::Refresh});
  sp::Prefix p;
  p.take(sums[0]);
  CHECK(!sp::is_cut_safe(p, std::span(sums).subspan(1)));
  p.take(sums[1]);
  CHECK(!sp::is_cut_safe(p, std::span(sums).subspan(2)));
  CHECK(eq(sp::plan_bounds(sums), {0, 3}));

  // Another copy, the same way.
  auto cross = heavy(2, 64);
  cross[0].writes.emplace_back(0xAAA, 0x40000, 0x50000);
  cross[1].reads.push_back({0xBBB, 0x30000, 0x31000, sp::ReadKind::Refresh});
  cross[1].reads.push_back({0xBBB, 0x60000, 0x61000, sp::ReadKind::Refresh});
  CHECK(eq(sp::plan_bounds(cross), {0, 2}));
}

TEST(gpu_sendprep_page_align_widens_to_64k_pages) {
  CHECK((sp::page_align(0x10'0100, 0x10'0200) == std::pair<usize, usize>(0x10'0000, 0x11'0000)));
  CHECK((sp::page_align(0x20'0000, 0x20'0000) == std::pair<usize, usize>(0x20'0000, 0x20'0000)));
  CHECK((sp::page_align(0x30'0000, 0x31'0000) == std::pair<usize, usize>(0x30'0000, 0x31'0000)));
}

// A read back whose rows times pitch pass the address space (2^62 rows of 4 bytes wrap to 0): its write saturates
// at the top page, as the Rust's saturating_mul does, instead of wrapping to a small range a later read misses.
TEST(gpu_sendprep_a_huge_read_back_saturates_its_write) {
  namespace gh = larp::gpu::host;
  gh::Deferred d;
  d.backs.push_back(gh::Back{nullptr, 0x1000'0000, {16, (usize{1} << 62) + 1, 4}});
  const gh::Deferred* const hosts[] = {&d};
  const sp::Summary s = sp::summary(hosts, nullptr);
  d.backs.clear();  // no buffer to let go
  REQUIRE(s.writes.size() == 1);
  CHECK(std::get<1>(s.writes[0]) == 0x1000'0000);
  CHECK(std::get<2>(s.writes[0]) == (~usize{0} & ~(larp::gpu::watch::kPage - 1)));
}
