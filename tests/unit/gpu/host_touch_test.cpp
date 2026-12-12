// host.rs's touch algebra (host_touch.cpp, gpu-host-11a): a list's named textures, Deferred ranges and card ranges
// make a Touch with ranges joined; meet orders on a written texture or meeting ranges and only counts held copies;
// untold, bracketed and across find the bracketed textures; a pending flight touch is built once. The table is put
// back.
#include "larp/gpu/host_touch.h"

#include <memory>
#include <vector>

#include "check.h"
#include "larp/gpu/host_defer.h"
#include "larp/gpu/host_list.h"

using namespace larp;
namespace ho = larp::gpu::host;
namespace ls = larp::gpu::list;
namespace sh = larp::gpu::shadow;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

constexpr usize kBase = 0x5000'0000;
usize key_of(usize id) { return kBase + id * 0x40; }
std::shared_ptr<sh::Shadow> stand(usize id) {
  const auto owner = std::make_shared<int>(0);
  return std::shared_ptr<sh::Shadow>(owner, reinterpret_cast<sh::Shadow*>(key_of(id)));
}

int g_unordered = 0;

struct Saved {
  ho::TouchCalls calls = ho::touch_calls();
  Saved() {
    g_unordered = 0;
    ho::TouchCalls c;
    c.unordered = [](usize, std::array<u64, 3> pairs) { g_unordered += static_cast<int>(pairs[0] + pairs[1] + pairs[2]); };
    ho::set_touch_calls(c);
  }
  ~Saved() { ho::set_touch_calls(calls); }
};

}  // namespace

TEST(gpu_host_touch_of_and_meet) {
  const Saved saved;
  const auto c0 = stand(0);
  const auto c1 = stand(1);
  ls::HostList l;
  ls::Named nm;
  nm.write = true;
  l.named.insert_or_assign(usize{3}, nm);
  ho::Step a;
  a.kind = ho::Step::Kind::Refresh;
  a.copy = c0;
  a.src = 0x10;
  a.len = 0x10;
  l.deferred.copies.push_back(std::move(a));
  ho::Step b;
  b.kind = ho::Step::Kind::Exact;
  b.copy = c0;
  b.src = 0x18;
  b.len = 0x20;
  l.deferred.copies.push_back(std::move(b));
  l.deferred.copies_held.insert_or_assign(key_of(1), c1);
  l.card_declared.emplace_back(c1, 0x100, 0x10);
  const ls::HostList* runs[] = {&l};
  ls::PreludeNotes noted;
  noted.moves.push_back(5);
  const ho::Touch t = ho::Touch::of(runs, {}, noted, 4);
  CK(t.from == 4);
  CK(t.reads.at(key_of(0)) == std::vector<std::pair<usize, usize>>{{0x10, 0x38}});
  CK(t.writes.at(key_of(1)).size() == 1);
  CK(t.textures.at(3).write && !t.textures.at(3).bracket);
  CK(t.textures.at(5).bracket && !t.textures.at(5).write);
  CK(t.names(key_of(0)) && t.names(key_of(1)) && !t.names(key_of(2)));

  // Another submission writing c0 where t reads it: ordered, by ranges; both hold nothing in common.
  ls::HostList m;
  ho::Step w;
  w.kind = ho::Step::Kind::GpuWrite;
  w.copy = c0;
  w.src = 0x30;
  w.len = 0x10;
  m.deferred.copies.push_back(std::move(w));
  const ls::HostList* other[] = {&m};
  const ho::Touch u = ho::Touch::of(other, {}, ls::PreludeNotes{}, 1);
  const ho::Shared s = ho::meet(t, u);
  CK(s.order && s.ranges && !s.textures);
  CK(s.held == false);
  const ho::Shared s2 = ho::meet(u, t);
  CK(s2.order && s2.ranges);
  // Texture 5 is bracketed by t and named by neither u nor written: untold counts it.
  CK(ho::untold(t, u) == 1);
  CK(ho::bracketed(u, t, 0) == 1);
  const ho::FlightAt flights[] = {{1, nullptr}, {2, &u}};
  const auto [shared, found] = ho::across(0, t, flights, 0, 0);
  CK(shared == 2);
  CK(found.has_value() && found->latest == 2 && found->found[0] == 1);
  CK(g_unordered == 1);
}

TEST(gpu_host_touch_flight_built_once) {
  const Saved saved;
  ls::PreludeNotes noted;
  noted.moves.push_back(2);
  const ho::FlightTouch f = ho::FlightTouch::pending(std::move(noted), 7);
  int built = 0;
  for (int k = 0; k < 3; ++k) {
    const ho::Touch& t = f.get_or_build([&](const ls::PreludeNotes& n, u64 from) {
      ++built;
      return ho::Touch::of({}, {}, n, from);
    });
    CK(t.from == 7 && t.textures.at(2).bracket);
  }
  CK(built == 1);
  const ho::FlightTouch r = ho::FlightTouch::ready(std::make_unique<ho::Touch>());
  CK(r.get_or_build([](const ls::PreludeNotes&, u64) { return ho::Touch{}; }).from == 0);
  CK(ho::touches(std::vector<std::pair<usize, usize>>{{0x10, 0x20}}, 0x1f, 0x30));
  CK(!ho::touches(std::vector<std::pair<usize, usize>>{{0x10, 0x20}}, 0x20, 0x30));
  CK(!ho::touches(std::vector<std::pair<usize, usize>>{{0x10, 0x20}}, 0x18, 0x18));
}

// Upstream #5507: a ray-tracing structure or positions write meets any ray-tracing read or write on the other queue;
// ray-tracing reads together, and work that is not ray tracing, still overlap.
TEST(gpu_host_touch_meet_orders_cross_queue_rt_writes_only) {
  ho::Touch none, read, write, both;
  read.rt_read = true;
  write.rt_write = true;
  both.rt_read = both.rt_write = true;
  CK(ho::meet(write, read).order && ho::meet(read, write).order && ho::meet(write, write).order);
  CK(ho::meet(both, read).order && ho::meet(read, both).order);
  CK(!ho::meet(read, read).order && !ho::meet(write, none).order && !ho::meet(none, write).order);
  CK(!ho::meet(read, none).order && !ho::meet(none, none).order);
}

TEST(gpu_host_touch_of_reads_the_lists_rt_notes) {
  const Saved saved;
  ls::HostList reader, writer;
  reader.note_rt_read();
  writer.note_rt_write();
  CK(reader.dirty.load() && writer.dirty.load());
  const ls::HostList* const runs[] = {&reader, &writer};
  const ho::Touch t = ho::Touch::of(std::span<const ls::HostList* const>(runs, 1), {}, {}, 0);
  const ho::Touch u = ho::Touch::of(std::span<const ls::HostList* const>(runs + 1, 1), {}, {}, 0);
  const ho::Touch both = ho::Touch::of(runs, {}, {}, 0);
  CK(t.rt_read && !t.rt_write && u.rt_write && !u.rt_read && both.rt_read && both.rt_write);
  CK(ho::meet(t, u).order && !ho::meet(t, t).order);
}

TEST(gpu_host_touch_newest_hazard_and_bracket_counts) {
  const Saved saved;
  const auto diagnostics = ho::touch_calls();
  u32 seed = 29;
  const auto next = [&] {
    seed = seed * 1664525u + 1013904223u;
    return seed >> 8;
  };
  const auto make = [&] {
    ho::Touch t;
    t.from = next() % 12;
    const usize n = next() % 13;
    for (usize i = 0; i < n; ++i) {
      const usize k = next() % 8;
      switch (next() % 9) {
        case 0: t.reads[k] = {{4, 8}}; break;
        case 1: t.writes[k] = {{next() % 10, 12}}; break;
        case 2: t.steps[k] = {{2, 5}}; break;
        case 3: t.held.insert(k); break;
        case 4: t.card.insert(k); break;
        case 5: t.fills.insert(k); break;
        default: t.textures[k] = {next() % 2 != 0, next() % 2 != 0}; break;
      }
    }
    return t;
  };
  for (usize n = 0; n < 512; ++n) {
    const ho::Touch t = make();
    std::array<ho::Touch, 8> old;
    std::vector<ho::FlightAt> flights;
    const usize count = next() % 9;
    const u64 waited = next() % 10, floor = next() % 12;
    u64 shared = 0, latest = 0;
    std::array<u32, 2> found{};
    int expected = 0;
    for (usize i = 0; i < count; ++i) {
      old[i] = make();
      const bool unknown = next() % 11 == 0;
      flights.push_back({i + 1, unknown ? nullptr : &old[i]});
      if (unknown) {
        shared = i + 1;
        continue;
      }
      const auto m = ho::meet(t, old[i]);
      expected += m.textures + m.ranges + m.held;
      if (m.order) shared = i + 1;
      if (i + 1 <= waited) continue;
      const u32 b = ho::bracketed(t, old[i], floor);
      found[1] += b;
      if (i + 1 == count) found[0] = ho::untold(t, old[i]);
      if (b || found[0]) latest = i + 1;
    }
    for (bool trace : {false, true}) {
      g_unordered = 0;
      ho::set_touch_calls(trace ? diagnostics : ho::real_touch_calls());
      const auto [fence, extra] = ho::across(1, t, flights, waited, floor);
      CK(fence == shared);
      CK(extra.has_value() == (latest != 0));
      if (extra) CK(extra->latest == latest && extra->found == found);
      CK(g_unordered == (trace ? expected : 0));
    }
  }
}
