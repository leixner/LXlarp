// refdiff gpu-draw-heap <n>: draw.rs's pass over the view heap's buffer
// views (gpu/draw_heap.h, gpu-draw-7b) against the Rust's lines (refdiff-rs
// src/gpu_draw_heap.rs: Picked, Picks, Span, HEAP_PICKS, the pass counters,
// joined, meets, fast_heap_tables, view_shifts, heap_buffers verbatim; the
// fn-local statics at the module so each case starts afresh). Both sides run
// the same stand-ins, each saying what it is asked: the list's id " li",
// first_use " fu", keep " kp"; fast_heap_tables " ff", frame " fr", the
// heap " hp", samplers " sp", host " ho", shifts_gpu/buffer " sg"/" sb",
// strides_gpu/buffer " tg"/" tb", stage::seq " sq", ended_count " ec",
// changes_in " ci", ended_in " ei", buffer_changes " bc", buffer_slots " bs",
// the heap's handle " h", mirror " m", device_removed " dr", view " v",
// buffer_copy_watched " w", entry_at " e", log_removal_context " lrc", the
// error and debug lines " ER<…>"/" DB<…>". Their answers are the case's
// world, drawn before each call. The copies' refreshes are said sorted after
// each call: the Rust walks a HashMap (picks.spans), whose order is
// unspecified (the C++ walks them by copy number).
// A case: 1-5 copies, the heaps' slot counts, when the device is found
// removed, then 1-6 calls of view_shifts or heap_buffers from one of two
// lists. After each its answer, the heap tables and the refreshes; after the
// case the counters, the statics and each host heap's picks (sorted).
// Never two draws in one expression.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "larp/gpu/draw.h"
#include "larp/gpu/draw_heap.h"
#include "larp/gpu/shadow_copy.h"

using namespace larp;
namespace dr = larp::gpu::draw;
namespace sh = larp::gpu::shadow;

namespace {

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

constexpr u64 kBase = 0x7000'0000;
std::string g_said;
std::vector<std::string> g_refreshed;

u64 e_of(u64 h) { return (h - kBase) / 32; }

// The world of one call (heaps and hosts by number 1-3).
struct W {
  bool fast = false;
  u64 frame = 0;
  u64 seq = 0;
  u64 ended = 0;
  bool changes_ok = false;
  std::vector<std::pair<u64, u64>> changes;
  bool entries_ok = false;
  std::vector<u32> entries;
  std::array<bool, 4> samplers{};
  std::array<bool, 4> has_host{};
  std::array<std::optional<u64>, 4> shifts_gpu{};
  std::array<bool, 4> shifts_buf{};
  std::array<std::optional<u64>, 4> strides_gpu{};
  std::array<bool, 4> strides_buf{};
  std::array<std::vector<u32>, 4> changed;
  std::array<u32, 4> count{};
  u32 vgen = 0;
  u32 rm_at = 0;
  u32 rm_asks = 0;
  // The case's copies and whether each is unwatched; a copy's number is its place + 1.
  std::vector<std::pair<sh::ShadowRef, bool>> copies;
} g_w;

// A view: the slot it was made for and the world's generation it shows.
struct V {
  u32 i = 0;
  u32 k = 0;
};
struct SHost {
  usize n = 0;
};
SHost g_hosts[4] = {{0}, {1}, {2}, {3}};
struct SList {
  u64 n = 0;
  std::unordered_set<usize> used;
};
struct St {
  std::array<usize, 2> heaps{};
  std::array<std::tuple<u64, std::array<usize, 2>, u64>, 2> heap_tables{};
};

usize copy_number(const dr::ShadowRef& s) {
  for (usize i = 0; i < g_w.copies.size(); ++i)
    if (g_w.copies[i].first.get() == s.get()) return i + 1;
  std::fprintf(stderr, "refdiff gpu-draw-heap: a copy not of the case\n");
  std::abort();
}

struct Asks {
  SList* list = nullptr;
  u64 list_id() const {
    g_said += " li";
    return list->n;
  }
  bool first_use(usize key) const {
    const bool first = list->used.insert(key).second;
    g_said += std::format(" fu{:x}={}", key, first ? 1 : 0);
    return first;
  }
  static void keep(usize buffer) { g_said += std::format(" kp{:x}", buffer); }
  static bool fast() {
    g_said += " ff";
    return g_w.fast;
  }
  static u64 frame() {
    g_said += std::format(" fr{}", g_w.frame);
    return g_w.frame;
  }
  static usize heap(usize h) {
    g_said += std::format(" hp{}", h);
    return h;
  }
  static bool samplers(usize h) {
    g_said += " sp";
    return g_w.samplers[h];
  }
  static const SHost* host(usize h) {
    g_said += " ho";
    return g_w.has_host[h] ? &g_hosts[h] : nullptr;
  }
  static std::optional<u64> shifts_gpu(const SHost& h) {
    g_said += " sg";
    return g_w.shifts_gpu[h.n];
  }
  static std::optional<usize> shifts_buffer(const SHost& h) {
    g_said += " sb";
    return g_w.shifts_buf[h.n] ? std::optional<usize>(0x5000 + h.n) : std::nullopt;
  }
  static std::optional<u64> strides_gpu(const SHost& h) {
    g_said += " tg";
    return g_w.strides_gpu[h.n];
  }
  static std::optional<usize> strides_buffer(const SHost& h) {
    g_said += " tb";
    return g_w.strides_buf[h.n] ? std::optional<usize>(0x6000 + h.n) : std::nullopt;
  }
  static usize host_key(const SHost& h) { return reinterpret_cast<usize>(&h); }
  static u64 seq() {
    g_said += " sq";
    return g_w.seq;
  }
  static u64 ended_count() {
    g_said += " ec";
    return g_w.ended;
  }
  static std::optional<std::vector<std::pair<u64, u64>>> changes_in(u64 after, u64 upto) {
    g_said += std::format(" ci{}.{}", after, upto);
    if (!g_w.changes_ok) return std::nullopt;
    return g_w.changes;
  }
  static std::optional<std::vector<u32>> ended_in(u64 after, u64 upto) {
    g_said += std::format(" ei{}.{}", after, upto);
    if (!g_w.entries_ok) return std::nullopt;
    return g_w.entries;
  }
  static std::vector<u32> buffer_changes(const SHost& h) {
    g_said += " bc";
    return std::exchange(g_w.changed[h.n], {});
  }
  static std::vector<u32> buffer_slots(const SHost& h) {
    g_said += " bs";
    std::vector<u32> out;
    for (u32 i = 0; i < g_w.count[h.n]; ++i)
      if (i % 5 != 4) out.push_back(i);
    return out;
  }
  static std::optional<u64> handle(usize, u32 index) {
    g_said += std::format(" h{}", index);
    if (index % 13 == 12) return std::nullopt;
    return kBase + 32 * u64{index};
  }
  static std::optional<V> mirror(const SHost&, u32 index, u64) {
    g_said += std::format(" m{}", index);
    const u32 vgen = g_w.vgen;
    if ((index + vgen) % 7 == 3) return std::nullopt;
    return V{index, (index + vgen) % 4 == 0 ? vgen : 0};
  }
  static std::optional<std::string> device_removed() {
    g_said += " dr";
    ++g_w.rm_asks;
    if (g_w.rm_asks >= g_w.rm_at) return std::format("removed {}", g_w.rm_asks);
    return std::nullopt;
  }
  static std::optional<V> view(u64 handle) {
    const u64 i = e_of(handle);
    g_said += std::format(" v{}", i);
    if (i % 5 == 0) return std::nullopt;
    return V{static_cast<u32>(i), 9};
  }
  static std::string view_debug(const V& v) { return std::format("View({}, {})", v.i, v.k); }
  static void removed(const std::string& why, u32 slot, const std::string& text) {
    g_said += std::format(" ER<{}|{}|{}>", why, slot, text);
  }
  static void log_removal_context() { g_said += " lrc"; }
  static std::optional<dr::HeapWatched> buffer_copy_watched(const V& v) {
    g_said += " w";
    const u64 i = v.i;
    const u64 k = v.k;
    if ((i * 3 + k) % 11 == 5) return std::nullopt;
    const u64 start = 0x10000 + 0x40 * ((i * 5 + k) % 64);
    dr::HeapWatched out;
    out.watch = {start, start + 0x40 * (1 + (i + k) % 3)};
    if ((i + k) % 6 == 1) return out;
    const sh::ShadowRef& copy = g_w.copies[(i * 7 + k) % g_w.copies.size()].first;
    const u64 address = start + 8 * ((i + k) % 4);
    const u64 len = 0x20 + 8 * (k % 3);
    out.copy = std::tuple<dr::ShadowRef, u64, u64>{copy, address, len};
    return out;
  }
  static std::optional<u32> entry_at(u64 handle) {
    const u64 i = e_of(handle);
    g_said += " e";
    if (i % 3 == 0) return std::nullopt;
    return static_cast<u32>(i / 2) + g_w.vgen % 2;
  }
  static bool unwatched(const dr::ShadowRef& s) { return g_w.copies[copy_number(s) - 1].second; }
  static u64 copy_id(const dr::ShadowRef& s) { return copy_number(s); }
  static void refresh(const dr::ShadowRef& s, u64 address, u64 len) {
    g_refreshed.push_back(std::format("{}:{:x}+{:x}", copy_number(s), address, len));
  }
  static void debug_log(usize slots, u32 views, usize copies, u64 mb, u64) {
    g_said += std::format(" DB<{}|{}|{}|{}|buffer views picked by index: those of the heap made ready>", slots, views,
                          copies, mb);
  }
};

std::string opt(std::optional<u64> v) { return v ? std::format("{:x}", *v) : "-"; }

std::string dump_picks() {
  std::string s;
  const auto& kept = dr::heap_picks();
  for (usize n = 1; n < 4; ++n) {
    const auto it = kept.find(reinterpret_cast<usize>(&g_hosts[n]));
    if (it == kept.end()) continue;
    const dr::Picks& p = it->second;
    s += std::format(" P{}:{}.{}.{}.{}[", n, p.passes, p.seq, p.ended, p.views);
    std::vector<std::pair<u32, const dr::Picked*>> slots;
    for (const auto& [slot, pk] : p.slots) slots.emplace_back(slot, &pk);
    std::ranges::sort(slots, {}, &std::pair<u32, const dr::Picked*>::first);
    for (const auto& [slot, pk] : slots) {
      const std::string entry = pk->entry ? std::to_string(*pk->entry) : "-";
      const std::string copy =
          pk->copy ? std::format("{}.{:x}.{:x}", copy_number(pk->copy->shadow), pk->copy->from, pk->copy->to) : "-";
      s += std::format("{}:{:x}-{:x}/{}/{},", slot, pk->watch.first, pk->watch.second, entry, copy);
    }
    s += "] E[";
    for (const auto& [en, sl] : p.by_entry) s += std::format("{}.{},", en, sl);
    s += "] B[";
    std::map<std::pair<u64, u64>, std::vector<u32>> watches;
    for (const auto& [wk, pos] : p.by_watch) {
      auto& members = watches[wk];
      p.pages.at(wk.first / dr::Picks::kPage).watches.at(pos).append(members);
      std::ranges::sort(members);
    }
    for (const auto& [wk, at] : watches) {
      s += std::format("{:x}-{:x}:", wk.first, wk.second);
      for (const u32 a : at) s += std::format("{}.", a);
      s += ",";
    }
    s += "] Sp[";
    std::vector<std::pair<usize, const dr::Span*>> spans;
    for (const auto& [key, sp] : p.spans) spans.emplace_back(copy_number(sp.shadow), &sp);
    std::ranges::sort(spans, {}, &std::pair<usize, const dr::Span*>::first);
    for (const auto& [id, sp] : spans) {
      s += std::format("{}:", id);
      for (const auto& [k, v] : sp->from) s += std::format("{:x}={};", k, v);
      s += "/";
      for (const auto& [k, v] : sp->to) s += std::format("{:x}={};", k, v);
      s += ",";
    }
    s += "]";
  }
  return s;
}

void one_case(Mix& m) {
  dr::HeapPass statics;
  dr::heap_picks().clear();
  for (auto& c : dr::counters::heap_pass_why) c.store(0);
  for (auto& c : dr::counters::heap_pass_views) c.store(0);
  dr::counters::heap_buffer_passes.store(0);
  const u32 p = 1 + m.below(5);
  std::vector<std::pair<sh::ShadowRef, bool>> copies;
  for (u32 i = 0; i < p; ++i) {
    const u32 u = m.below(3);
    copies.emplace_back(sh::Shadow::make(std::make_shared<u64>(i), nullptr, 0, 0x10000, 0x1000), u == 0);
  }
  std::array<u32, 4> counts{};
  for (usize h = 1; h < 4; ++h) {
    const u32 big = m.below(12);
    if (big == 0) {
      const u32 c = m.below(90);
      counts[h] = 64 + c;
    } else {
      counts[h] = m.below(24);
    }
  }
  const u32 rmc = m.below(8);
  u32 rm_at = 1000;
  if (rmc < 2) {
    const u32 r = m.below(3);
    rm_at = 1 + r;
  }
  const u32 frame0 = 1 + m.below(4);
  const u32 seq0 = m.below(5);
  const u32 ended0 = m.below(5);
  g_w.copies = std::move(copies);
  g_w.count = counts;
  g_w.rm_at = rm_at;
  g_w.rm_asks = 0;
  g_w.frame = frame0;
  g_w.seq = seq0;
  g_w.ended = ended0;
  g_w.vgen = 0;
  for (auto& c : g_w.changed) c.clear();
  g_said += std::format(" c{}.{}.{}.{}.{}", p, counts[1], counts[2], counts[3], rm_at);
  SList lists[2] = {{1, {}}, {2, {}}};
  St st;
  const u32 calls = 1 + m.below(6);
  for (u32 call = 0; call < calls; ++call) {
    const bool first = call == 0;
    const u32 li = m.below(2);
    const u32 hc = m.below(3);
    if (hc == 0 || first) {
      const u32 h0 = m.below(4);
      const u32 h1 = m.below(4);
      st.heaps = {h0, h1};
    }
    const bool fast = m.below(4) != 0;
    for (usize h = 1; h < 4; ++h) {
      const u32 chg = m.below(4);
      if (chg == 0 || first) {
        const bool smp = m.below(5) == 0;
        const bool hh = m.below(6) != 0;
        const u32 sgv = m.below(5);
        const bool sbv = m.below(3) != 0;
        const u32 tgv = m.below(5);
        const bool tbv = m.below(3) != 0;
        g_w.samplers[h] = smp;
        g_w.has_host[h] = hh;
        g_w.shifts_gpu[h] = sgv != 0 ? std::optional<u64>(0xa000'0000 + 0x1000 * u64{h} + 16 * u64{sgv}) : std::nullopt;
        g_w.shifts_buf[h] = sbv;
        g_w.strides_gpu[h] = tgv != 0 ? std::optional<u64>(0xb000'0000 + 0x1000 * u64{h} + 16 * u64{tgv}) : std::nullopt;
        g_w.strides_buf[h] = tbv;
      }
    }
    const u32 fs = m.below(3);
    const u32 ss = m.below(4);
    const u32 es = m.below(3);
    const bool cok = m.below(6) != 0;
    const u32 nch = m.below(4);
    std::vector<std::pair<u64, u64>> changes;
    for (u32 i = 0; i < nch; ++i) {
      const u64 a = m.below(64);
      const u64 l = 1 + u64{m.below(4)};
      changes.emplace_back(0x10000 + 0x40 * a, 0x10000 + 0x40 * (a + l));
    }
    const bool eok = m.below(6) != 0;
    const u32 nen = m.below(4);
    std::vector<u32> entries;
    for (u32 i = 0; i < nen; ++i) entries.push_back(m.below(40));
    for (usize h = 1; h < 4; ++h) {
      const u32 nbc = m.below(4);
      for (u32 i = 0; i < nbc; ++i) {
        const u32 s = m.below(counts[h] + 4);
        g_w.changed[h].push_back(s);
      }
    }
    const u32 vg = m.below(3);
    const u32 op = m.below(4);
    g_w.fast = fast;
    g_w.frame += fs;
    g_w.seq += ss;
    g_w.ended += es;
    g_w.changes_ok = cok;
    g_w.changes = std::move(changes);
    g_w.entries_ok = eok;
    g_w.entries = std::move(entries);
    if (vg == 0) ++g_w.vgen;
    g_refreshed.clear();
    Asks a{&lists[li]};
    g_said += std::format(" |{}l{}h{}.{}", op, li, st.heaps[0], st.heaps[1]);
    const std::optional<u64> r = op == 0 ? dr::view_shifts_by(a, st) : dr::heap_buffers_by(a, st, statics);
    g_said += std::format(" ={}", opt(r));
    std::string s = " T";
    for (const auto& t : st.heap_tables)
      s += std::format("{}.{}.{}.{:x}/", std::get<0>(t), std::get<1>(t)[0], std::get<1>(t)[1], std::get<2>(t));
    s += " R[";
    std::vector<std::string> rf = std::exchange(g_refreshed, {});
    std::ranges::sort(rf);
    for (const std::string& x : rf) s += x + ",";
    s += "]";
    g_said += s;
  }
  std::string s = " C";
  for (const auto& c : dr::counters::heap_pass_why) s += std::format("{}.", c.load());
  s += std::format("/{}.{}/{}", dr::counters::heap_pass_views[0].load(), dr::counters::heap_pass_views[1].load(),
                   dr::counters::heap_buffer_passes.load());
  s += std::format(" F{} G{} L{} Wh[", opt(statics.frame.load()), statics.gone.load() ? 1 : 0, statics.logged.load());
  std::vector<std::pair<usize, u64>> whole(statics.whole.begin(), statics.whole.end());
  std::ranges::sort(whole);
  for (const auto& [k, f] : whole) s += std::format("{}:{},", k, f);
  s += "]";
  s += dump_picks();
  g_said += s;
  dr::heap_picks().clear();
}

}  // namespace

int gpu_draw_heap_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-draw-heap") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  Mix m{0x7b4e'a9d3};
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case(m);
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  return 0;
}
