// draw.rs's pass over the view heap's buffer views (gpu/draw_heap.h,
// gpu-draw-7b): view_shifts' cache and its buffer kept at its first use, a
// sampler heap passed over; heap_buffers' pass once per list and once per
// frame, every slot at a heap's first pass and the named ones after, the
// copies refreshed in the order of their numbers over the span their views
// cover, an unwatched copy at most once a frame. Through the templates with
// a stand-in of what they ask. The refdiff mode gpu-draw-heap runs them
// against the Rust's lines.
#include <array>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/draw_heap.h"
#include "larp/gpu/shadow_copy.h"

using namespace larp;
namespace dr = larp::gpu::draw;
namespace sh = larp::gpu::shadow;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct Host {
  int n = 0;
};
struct St {
  std::array<usize, 2> heaps{};
  std::array<std::tuple<u64, std::array<usize, 2>, u64>, 2> heap_tables{};
};

struct Fake {
  u64 id = 1;
  std::set<usize> used;
  std::vector<usize> kept;
  bool sampler_one = false;
  u64 frame_now = 1;
  std::vector<u32> written;
  u32 count = 4;
  std::array<sh::ShadowRef, 2> copies{sh::Shadow::make(std::make_shared<u64>(1), nullptr, 0, 0x1000, 0x1000),
                                      sh::Shadow::make(std::make_shared<u64>(2), nullptr, 0, 0x2000, 0x1000)};
  std::vector<std::tuple<int, u64, u64>> refreshed;
  Host host_heap{7};
  int passes_logged = 0;

  u64 list_id() const { return id; }
  bool first_use(usize key) { return used.insert(key).second; }
  void keep(usize buffer) { kept.push_back(buffer); }
  static bool fast() { return true; }
  u64 frame() const { return frame_now; }
  static usize heap(usize h) { return h; }
  bool samplers(usize h) const { return sampler_one && h == 1; }
  const Host* host(usize) const { return &host_heap; }
  static std::optional<u64> shifts_gpu(const Host&) { return 0xa000; }
  static std::optional<usize> shifts_buffer(const Host&) { return 0x50; }
  static std::optional<u64> strides_gpu(const Host&) { return 0xb000; }
  static std::optional<usize> strides_buffer(const Host&) { return 0x60; }
  static usize host_key(const Host& h) { return reinterpret_cast<usize>(&h); }
  static u64 seq() { return 0; }
  static u64 ended_count() { return 0; }
  static std::optional<std::vector<std::pair<u64, u64>>> changes_in(u64, u64) {
    return std::vector<std::pair<u64, u64>>{};
  }
  static std::optional<std::vector<u32>> ended_in(u64, u64) { return std::vector<u32>{}; }
  std::vector<u32> buffer_changes(const Host&) { return std::exchange(written, {}); }
  std::vector<u32> buffer_slots(const Host&) const {
    std::vector<u32> out;
    for (u32 i = 0; i < count; ++i) out.push_back(i);
    return out;
  }
  static std::optional<u64> handle(usize, u32 index) { return 0x100 + u64{index}; }
  static std::optional<u32> mirror(const Host&, u32 index, u64) { return index; }
  static std::optional<std::string> device_removed() { return std::nullopt; }
  static std::optional<u32> view(u64 h) { return static_cast<u32>(h); }
  static std::string view_debug(u32 v) { return std::to_string(v); }
  static void removed(const std::string&, u32, const std::string&) {}
  static void log_removal_context() {}
  // Slot i reads copy i % 2 at [start + 16 i, + 16).
  std::optional<dr::HeapWatched> buffer_copy_watched(u32 i) const {
    dr::HeapWatched w;
    const u64 start = (i % 2 == 0 ? 0x1000 : 0x2000) + 16 * u64{i};
    w.watch = {start, start + 16};
    w.copy = std::tuple<dr::ShadowRef, u64, u64>{copies[i % 2], start, 16};
    return w;
  }
  static std::optional<u32> entry_at(u64) { return std::nullopt; }
  bool unwatched(const dr::ShadowRef& s) const { return s == copies[1]; }
  int number(const dr::ShadowRef& s) const { return s == copies[0] ? 1 : 2; }
  u64 copy_id(const dr::ShadowRef& s) const { return static_cast<u64>(number(s)); }
  void refresh(const dr::ShadowRef& s, u64 from, u64 len) { refreshed.emplace_back(number(s), from, len); }
  void debug_log(usize, u32, usize, u64, u64) { ++passes_logged; }
};

}  // namespace

TEST(draw_heap_view_shifts) {
  Fake f;
  St st;
  st.heaps = {1, 2};
  CK(dr::view_shifts_by(f, st) == 0xa000u);
  CK(f.kept.size() == 1u && f.kept[0] == 0x50u);
  CK(std::get<0>(st.heap_tables[1]) == 1u && std::get<2>(st.heap_tables[1]) == 0xa000u);
  // The cache: nothing asked again, nothing kept again.
  CK(dr::view_shifts_by(f, st) == 0xa000u);
  CK(f.kept.size() == 1u);
  // Another list: the table asked again; the buffer is kept once per list
  // (this stand-in's lists share their first uses, so not again).
  f.id = 2;
  CK(dr::view_shifts_by(f, st) == 0xa000u);
  CK(std::get<0>(st.heap_tables[1]) == 2u && f.kept.size() == 1u);
  // A sampler heap first: the other one is the view heap; none bound: none.
  f.sampler_one = true;
  st.heaps = {1, 0};
  CK(!dr::view_shifts_by(f, st).has_value());
}

TEST(draw_heap_heap_buffers) {
  Fake f;
  St st;
  st.heaps = {1, 0};
  dr::HeapPass pass;
  {
    const std::lock_guard lock(dr::heap_picks_lock());
    dr::heap_picks().erase(Fake::host_key(f.host_heap));
  }
  // The heap's first pass: every slot; copy 1 (slots 0, 2) over 0x1000..0x1030,
  // copy 2 (slots 1, 3) over 0x2010..0x2040, in the order of their numbers.
  CK(dr::heap_buffers_by(f, st, pass) == 0xb000u);
  CK(f.kept.size() == 1u && f.kept[0] == 0x60u);
  CK(f.refreshed.size() == 2u);
  CK(f.refreshed[0] == std::tuple<int, u64, u64>{1, 0x1000, 0x30});
  CK(f.refreshed[1] == std::tuple<int, u64, u64>{2, 0x2010, 0x30});
  CK(pass.logged.load() == 4u && f.passes_logged == 1);
  // Another list in the same frame: its strides kept, no pass.
  f.id = 2;
  f.used.clear();
  CK(dr::heap_buffers_by(f, st, pass) == 0xb000u);
  CK(f.kept.size() == 2u && f.refreshed.size() == 2u);
  // The next frame, a third list: slot 3 was written and is looked at;
  // both copies refreshed again (copy 2's whole refresh was last frame's).
  f.id = 3;
  f.used.clear();
  f.frame_now = 2;
  f.written = {3};
  CK(dr::heap_buffers_by(f, st, pass) == 0xb000u);
  CK(f.refreshed.size() == 4u);
  // The same frame for a fourth list after the FRAME mark is set back (as a
  // pass would see the frame again): copy 2 is unwatched, not refreshed twice
  // in one frame; copy 1 is.
  f.id = 4;
  f.used.clear();
  pass.frame.store(1);
  CK(dr::heap_buffers_by(f, st, pass) == 0xb000u);
  CK(f.refreshed.size() == 5u && std::get<0>(f.refreshed[4]) == 1);
  {
    const std::lock_guard lock(dr::heap_picks_lock());
    const dr::Picks& p = dr::heap_picks().at(Fake::host_key(f.host_heap));
    CK(p.passes == 3u && p.views == 4u && p.slots.size() == 4u && p.spans.size() == 2u);
    dr::heap_picks().erase(Fake::host_key(f.host_heap));
  }
}

TEST(draw_heap_picks_skip_unchanged_slots_and_cache_spans) {
  Fake f;
  dr::Picks picks;
  const auto shadow = f.copies[0];
  dr::Picked first{dr::PickedCopy{shadow, 0x1100, 0x1180}, {0x4000, 0x4100}, 7};
  picks.update(1, first);
  CK(picks.slots.size() == 1u && picks.views == 1u && picks.spans_dirty);
  const auto initial = picks.published_spans([&](const auto& a, const auto& b) {
    return std::get<1>(a) < std::get<1>(b);
  });
  CK(initial->size() == 1u);
  CK(std::get<1>((*initial)[0]) == 0x1100u && std::get<2>((*initial)[0]) == 0x1180u);
  CK(!picks.spans_dirty);

  // An identical mirror result leaves all indexes and the published snapshot untouched.
  picks.update(1, first);
  CK(picks.slots.size() == 1u && picks.views == 1u && !picks.spans_dirty);
  CK(picks.published_spans([](const auto&, const auto&) { return false; }) == initial);

  // An interior range changes its counts but not the published outer span.
  auto interior = first;
  interior.copy->from = 0x1120;
  interior.copy->to = 0x1160;
  picks.update(2, interior);
  CK(picks.views == 2u && !picks.spans_dirty);
  CK(picks.published_spans([](const auto&, const auto&) { return false; }) == initial);

  // Expanding and then removing an outer endpoint rebuilds an immutable snapshot.
  auto expanded = interior;
  expanded.copy->from = 0x1080;
  picks.update(2, expanded);
  CK(picks.spans_dirty);
  const auto wider = picks.published_spans([](const auto&, const auto&) { return false; });
  CK(wider != initial && std::get<1>((*wider)[0]) == 0x1080u);
  picks.update(2, std::nullopt);
  const auto restored = picks.published_spans([](const auto&, const auto&) { return false; });
  CK(*restored == *initial && restored != wider);
  picks.update(1, std::nullopt);
  CK(picks.slots.empty() && picks.views == 0u && picks.spans_dirty);
  const auto empty = picks.published_spans([](const auto&, const auto&) { return false; });
  CK(empty->empty() && empty != wider && std::get<1>((*wider)[0]) == 0x1080u);
}

TEST(draw_heap_picks_index_changed_ranges) {
  dr::Picks picks;
  const u64 bucket = dr::Picks::kWatchBucketBytes;
  auto add = [&](u32 slot, u64 from, u64 to) {
    picks.update(slot, dr::Picked{std::nullopt, {from, to}, std::nullopt});
  };
  add(1, 0x100, 0x180);                         // same bucket
  add(2, bucket - 8, bucket + 8);               // straddles a bucket edge
  add(3, 2 * bucket, 2 * bucket + 0x100);       // neighboring bucket
  add(4, 0x100, 0x180);                         // duplicate watch, distinct slot
  add(5, 4 * bucket, 9 * bucket + 1);           // broad watch fallback
  add(6, 8 * bucket, 8 * bucket);               // empty watch is never a match

  const std::array edge{std::pair<u64, u64>{0x180, 0x200}};
  CK(picks.slots_meeting(edge).empty());  // half-open edge only
  const std::array overlap{std::pair<u64, u64>{bucket - 4, bucket + 4},
                           std::pair<u64, u64>{bucket + 2, bucket + 12}};
  const auto found = picks.slots_meeting(overlap);
  CK(found.size() == 1u && found[0] == 2u);  // overlapping changes still return a slot once

  const std::array broad_query{std::pair<u64, u64>{5 * bucket, 5 * bucket + 1}};
  const auto broad = picks.slots_meeting(broad_query);
  CK(broad.size() == 1u && broad[0] == 5u);
  const std::array large_query{std::pair<u64, u64>{0, 8 * bucket}};
  const auto large = picks.slots_meeting(large_query);  // >4 buckets uses exact-filtered full fallback
  CK((std::set<u32>(large.begin(), large.end()) == std::set<u32>{1, 2, 3, 4, 5}));

  picks.update(1, std::nullopt);
  picks.update(4, std::nullopt);
  const std::array removed_watch{std::pair<u64, u64>{0x100, 0x180}};
  CK(picks.slots_meeting(removed_watch).empty());
  picks.update(5, std::nullopt);
  CK(picks.broad_watches.empty() && picks.slots_meeting(broad_query).empty());
  CK(picks.watch_buckets.at(0).size() == 1);
  picks.update(2, std::nullopt);
  CK(picks.watch_buckets.find(0) == picks.watch_buckets.end());
}
