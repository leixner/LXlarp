// refdiff gpu-draw-tables <n>: draw.rs's view tables of a stage put together
// for a bind (gpu/draw_tables.h, gpu-draw-6b) against the Rust's lines
// (refdiff-rs src/gpu_draw_tables.rs: table_entry, past_host, sampler_tables,
// table_lists, stage_lists, heap_of, roots_ref and gpu-draw-6a's stand,
// read_entry, built_mut/ref, place, put verbatim). Both sides run the same
// stand-ins as gpu-draw-lists (tools/refdiff_gpu_draw_lists.cpp's, a heap key
// said as the heap's number), and: the heaps' index " ix", host " ho",
// samplers " sa", the host heap's count " hc" and mirror " mi", region_in
// " ri", live.begin " lb", Seen's begin " sb", refreshes/textures/objects
// " rn tn on", stage::moved " mv", halves::add " h", user_value " uv",
// half_twins " ht", twin_entry " te", view_entry " ve" (gpu-draw-7's; each
// fails at the bind's entry).
// A case: a view heap (heap 1, its records 64 of 32 bytes, maybe no host
// heap, a host count maybe short) and a sampler heap (2), either maybe not
// bound; five roots of each kind (tables of either heap or of none,
// constants, views) and what describes each slot's table; then 1-6 binds,
// each after up to 3 moves of the world, of a random plan of 0-3 tables
// (used entries, named, indexed by root constants, halves, slot bits) through
// table_lists or sampler_tables. After each: the handle, `made`, the scratch
// words and starts (and the words their chunk holds), the lists of the
// plan's tables, the list views. Never two draws in one expression.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/gpu/draw.h"
#include "larp/gpu/draw_lists.h"
#include "larp/gpu/draw_tables.h"
#include "larp/gpu/pipeline.h"

using namespace larp;
namespace dr = larp::gpu::draw;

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

constexpr u32 kConstantsInHeap = u32{1} << 31;

std::string g_said;
alignas(32) std::array<std::array<u64, 4>, 64> g_records{};
u32 g_arena[1024]{};

struct World {
  u64 base = 0;
  u32 epoch = 0;
  u64 fail = 64;
  bool noscratch = false;
  u32 singles_left = 0;
  u32 singles_given = 0;
  u64 named = 0;
  std::array<u64, 3> writes{};
  std::array<std::pair<u32, std::vector<u32>>, 4> layouts;
  std::array<u32, 3> persistent_layout{};
  u64 list = 0;
  usize chunk = 0;
  usize used = 0;
} g;

// A heap key as the rules say it: the heap's number.
usize hk(usize key);

u64 e_of(u64 h) { return (h - g.base) / 32; }

char kc(dr::ViewKind k) {
  switch (k) {
    case dr::ViewKind::Srv: return 's';
    case dr::ViewKind::Uav: return 'u';
    case dr::ViewKind::Cbv: return 'c';
    default: return 'p';
  }
}

u32 word_of(u64 k, u32 epoch) { return 0x100 + static_cast<u32>(k) + (k % 4 == 1 ? (epoch % 3) * 0x40 : 0); }

// The views the rules give: a constant view (of entry k) or a shader view.
struct SV {
  bool constant = false;
  u64 k = 0;
};
std::string vc(const SV& v) { return v.constant ? std::string("C") : std::format("S{}", v.k); }
struct Rec {
  u64 k;
};
struct Qk {
  u32 index;
  bool texture;
};
struct Tk {
  u32 idx;
  SV v;
  [[nodiscard]] u32 index() const { return idx; }
  [[nodiscard]] const SV& view() const { return v; }
};

std::string sc(const dr::Steady& s) {
  switch (s.kind) {
    case dr::Steady::Kind::Read: return "r";
    case dr::Steady::Kind::Any: return "a";
    case dr::Steady::Kind::Held: return s.writes ? "h1" : "h0";
    case dr::Steady::Kind::Object: return "o";
    default: return "t";
  }
}

std::optional<dr::Steady> readable_rule(dr::ViewKind kind, const SV& view, bool staged) {
  const u64 k = view.k;
  g_said += std::format(" rb{}{}{}", kc(kind), vc(view), staged ? 1 : 0);
  switch ((static_cast<u32>(k) + g.epoch) % 6) {
    case 0: return std::nullopt;
    case 1: return dr::Steady{dr::Steady::Kind::Read, false};
    case 2: return dr::Steady{dr::Steady::Kind::Any, false};
    case 3: return dr::Steady{dr::Steady::Kind::Held, k % 2 == 0};
    case 4: return dr::Steady{dr::Steady::Kind::Object, false};
    default: return dr::Steady{dr::Steady::Kind::Texture, false};
  }
}

struct Named {
  bool test(usize n) const {
    g_said += std::format(" nt{}", n);
    return ((g.named >> (n % 64)) & 1) != 0;
  }
};
struct SeenR {
  Named named;
  std::optional<dr::Lasts> ready(const dr::HostList*, usize n, dr::ViewKind kind, bool texture) {
    g_said += std::format(" rd{}{}{}", n, kc(kind), texture ? 1 : 0);
    switch ((static_cast<u32>(n) + g.epoch) % 4) {
      case 0: return dr::Lasts::Counts;
      case 1: return dr::Lasts::Opening;
      case 2: return dr::Lasts::List;
      default: return std::nullopt;
    }
  }
  void made_ready(const dr::HostList*, usize n, dr::Steady steady) { g_said += std::format(" mr{}{}", n, sc(steady)); }
};

struct RA {
  std::optional<Rec> staged_record(u64 h) const {
    const u64 k = e_of(h);
    g_said += std::format(" sr{}", k);
    return k % 4 != 0 ? std::optional<Rec>(Rec{k}) : std::nullopt;
  }
  std::optional<Qk> quick(const Rec& r) const {
    const u64 k = r.k;
    g_said += std::format(" qk{}", k);
    if (k % 5 == 3) return std::nullopt;
    return Qk{word_of(k, g.epoch) + (k % 6 == 5 ? 1u : 0u), k % 2 == 1};
  }
  std::optional<usize> numbered(u32 word) const {
    g_said += std::format(" nb{:x}", word);
    return word % 7 != 3 ? std::optional<usize>(word & 0x3f) : std::nullopt;
  }
  std::optional<Tk> find(const Rec& r) const {
    const u64 k = r.k;
    g_said += std::format(" fd{}", k);
    if (k % 3 == 0) return std::nullopt;
    return Tk{word_of(k, g.epoch) + (k % 9 == 4 ? 2u : 0u), SV{false, k}};
  }
  std::optional<dr::Steady> readable_taken(const dr::HostList*, dr::ViewKind kind, const Tk& t) const {
    return readable_rule(kind, t.view(), true);
  }
  std::optional<SV> view(u64 h) const {
    const u64 k = e_of(h);
    g_said += std::format(" vw{}", k);
    switch (k % 6) {
      case 0: return std::nullopt;
      case 1: return SV{true, k};
      default: return SV{false, k};
    }
  }
  bool is_constant(const SV& v) const { return v.constant; }
  std::optional<dr::Steady> readable(const dr::HostList*, dr::ViewKind kind, const SV& v) const {
    return readable_rule(kind, v, false);
  }
};

struct Scr {
  usize chunk = 0;
  u64 offset = 0;
  u8* to = nullptr;
};
struct PA {
  usize heap_key = 0;
  std::optional<Scr> scratch_view(u64 len) const {
    g_said += std::format(" sv{}", len);
    const usize n = static_cast<usize>(len / 4);
    if (g.noscratch || n > 64) return std::nullopt;
    if (g.used + n > 64) {
      g.chunk += 1;
      g.used = 0;
    }
    if (g.chunk >= 16) return std::nullopt;
    const usize at = g.chunk * 64 + g.used;
    const u64 offset = g.used * 4;
    g.used += n;
    return Scr{(g.chunk + 1) * 0x10, offset, reinterpret_cast<u8*>(&g_arena[at])};
  }
  void no_scratch() const {}
  static usize chunk(const Scr& v) { return v.chunk; }
  std::optional<u32> single() const {
    g_said += std::format(" sg{}", hk(heap_key));
    if (g.singles_left == 0) return std::nullopt;
    g.singles_left -= 1;
    g.singles_given += 1;
    return 500 + g.singles_given;
  }
  static u64 width(const Scr& v) { return 256 * (v.chunk / 0x10); }
  void raw_at(u32 view, const Scr& v, u64 offset, u64 width) const {
    g_said += std::format(" ra{}:{}+{}+{}", view, v.chunk, offset, width);
  }
};

struct SA {
  dr::State* st = nullptr;
  usize heap_key = 0;
  bool staged_here = false;

  static u64 writes(u32 i) {
    g_said += std::format(" wr{}", i);
    return g.writes[i];
  }
  static std::optional<u32> entries(const dr::Described& d, std::vector<u32>& out) {
    u32 id = 0;
    switch (d.kind) {
      case dr::Described::Kind::None: g_said += " en-"; return std::nullopt;
      case dr::Described::Kind::Transient:
        g_said += std::format(" enT{}", d.value);
        id = static_cast<u32>(d.value);
        break;
      case dr::Described::Kind::Persistent:
        g_said += std::format(" enP{}", d.value);
        id = g.persistent_layout[d.value];
        break;
    }
    if (id == 0) return std::nullopt;
    out.insert(out.end(), g.layouts[id].second.begin(), g.layouts[id].second.end());
    return g.layouts[id].first;
  }
  static std::array<u64, 4> record(u64 h) {
    std::array<u64, 4> r{};
    std::memcpy(r.data(), reinterpret_cast<const void*>(static_cast<usize>(h)), sizeof r);
    return r;
  }
  static std::optional<u32> bytes_word(u64 h) {
    const u64 k = e_of(h);
    g_said += std::format(" bw{}", k);
    if (k % 5 == 2 && (g.epoch % 2 == 0 || k % 3 == 0)) return 0x8000'0000u | static_cast<u32>(k);
    return std::nullopt;
  }
  std::optional<dr::Entry> list_entry(std::optional<u32> title, u64 h, dr::ViewKind kind, bool read,
                                      std::optional<std::pair<dr::Own, u32>> kept) const {
    const u64 k = e_of(h);
    const std::string t = title ? std::format("{}", *title) : std::string("-");
    const std::string kp =
        kept ? std::format("{}:{:x}", static_cast<u32>(kept->first), kept->second) : std::string("-");
    g_said += std::format(" le{}:{}{}{}{}{}{}", k, t, kc(kind), read ? 1 : 0, staged_here ? 1 : 0, kp, hk(heap_key));
    if (k == g.fail) return std::nullopt;
    const u32 epoch = g.epoch;
    dr::Own own = dr::Own::None;
    switch ((static_cast<u32>(k) + epoch / 2) % 7) {
      case 1:
      case 2: own = dr::Own::View; break;
      case 3: own = dr::Own::Refused; break;
      case 6: own = dr::Own::Place; break;
      default: break;
    }
    u32 word = 0;
    switch (own) {
      case dr::Own::None: word = word_of(k, epoch); break;
      case dr::Own::View:
      case dr::Own::Refused: word = 0x2000 + static_cast<u32>(k); break;
      case dr::Own::Place: word = (k % 2 == 0 ? kConstantsInHeap : 0) | (static_cast<u32>(k) * 16); break;
    }
    dr::Lasts lasts = dr::Lasts::List;
    switch ((static_cast<u32>(k) * 7 + epoch) % 3) {
      case 0: lasts = dr::Lasts::Counts; break;
      case 1: lasts = dr::Lasts::Opening; break;
      default: break;
    }
    return dr::Entry{word, (static_cast<u32>(k) + epoch) % 3 == 0, lasts, own};
  }
  std::optional<dr::Lasts> read_entry(std::optional<u32> title, u32 word, u64 h, dr::ViewKind kind) const {
    RA ra;
    SeenR seen;
    return dr::read_entry_by(ra, seen, nullptr, title, word, h, kind);
  }
  std::optional<std::pair<usize, u64>> put(std::span<const u32> words) const {
    PA pa{heap_key};
    return dr::put_by(pa, st->list_views, heap_key, words);
  }
  static void add(u32 counter, u64 by) { g_said += std::format(" +{}:{}", counter, by); }
};

// ---- gpu-draw-6b's heaps and asks.

struct HH {
  usize id = 0;
  u32 count = 0;
  usize heap = 0;
};
struct H {
  usize id = 0;
  u64 start = 0;
  u64 end = 0;
  bool samplers = false;
  std::optional<HH> host;
};
H g_heaps[3];
usize hk(usize key) { return (key - reinterpret_cast<usize>(&g_heaps[0])) / sizeof(H); }
std::array<u32, 4> g_uvals{};
u64 g_moved = 0, g_cb = 0, g_ct = 0, g_co = 0, g_vfail = 999, g_tfail = 999, g_live = 0;
bool g_staged = false;

struct Twin {
  u32 entry;
  SV view;
  SV twin;
};

struct TA {
  dr::State* st = nullptr;

  static const H* heap(usize h) { return &g_heaps[h]; }
  static std::optional<u32> index(const H& hp, u64 h) {
    std::optional<u32> i;
    if (h >= hp.start && h < hp.end) i = static_cast<u32>((h - hp.start) / 32);
    g_said += std::format(" ix{}:{}", hp.id, i ? std::format("{}", *i) : std::string("-"));
    return i;
  }
  static const HH* host(const H& hp) {
    g_said += std::format(" ho{}", hp.id);
    return hp.host ? &*hp.host : nullptr;
  }
  static bool samplers(const H& hp) {
    g_said += std::format(" sa{}", hp.id);
    return hp.samplers;
  }
  static u32 count(const HH& h) {
    g_said += std::format(" hc{}", h.id);
    return h.count;
  }
  static std::optional<SV> mirror(const HH& h, u32 index, u64) {
    g_said += std::format(" mi{}:{}", h.id, index);
    return index % 5 != 0 ? std::optional<SV>(SV{false, index}) : std::nullopt;
  }
  static void readable(const dr::HostList*, dr::ViewKind kind, const SV& v) { (void)readable_rule(kind, v, false); }
  static usize key(const H& hp) { return reinterpret_cast<usize>(&hp); }
  static bool region_in(const HH&) {
    g_said += " ri";
    return g_staged;
  }
  static dr::Counts counts_now(const dr::HostList*) {
    g_said += std::format(" lb{}", g_live);
    g_said += std::format(" sb{}", g_live);
    g_said += " mv";
    const u64 moved = g_moved;
    g_said += " rn";
    g_said += " tn";
    g_said += " on";
    return dr::Counts{moved, g_cb, g_ct, g_co};
  }
  static void halves_add(u32 n, u64 by) { g_said += std::format(" h{}:{}", n, by); }
  static u32 user_value(bool, u8 slot, u32 dword) {
    g_said += std::format(" uv{}.{}", slot, dword);
    return g_uvals[(usize{slot} + dword) % 4];
  }
  bool stand(const dr::HostList*, const HH&, const H& hp, usize heap_key, bool staged_here, u64 table, u32 first,
             const dr::Described& described, const dr::Counts& now, const dr::Reads& reads, dr::Built& built) const {
    SA sa{st, heap_key, staged_here};
    dr::StandAt s;
    s.part = st->part;
    s.list = g.list;
    s.live = g_live;
    s.heap_key = heap_key;
    s.table = table;
    s.first = first;
    s.described = described;
    s.now = now;
    s.in_heap = dr::entries_to(hp.end, table);
    s.title_null = 0x3ff;
    return dr::stand_by(sa, s, reads, built);
  }
  static std::vector<Twin> half_twins(const H&, u64, std::span<const u32> halves) {
    g_said += std::format(" ht{}", halves.size());
    std::vector<Twin> twins;
    for (const u32 d : halves) {
      const u32 k = d / 8;
      if ((k + g.epoch) % 4 == 3) continue;
      twins.push_back(Twin{k, SV{false, k}, SV{false, u64{k} + 0x100}});
    }
    return twins;
  }
  static u32 title_null(const HH&) { return 0x3ff; }
  static std::optional<u32> twin_entry(const dr::HostList*, const HH&, usize heap_key, const SV& view, const SV& twin,
                                       dr::ViewKind kind) {
    g_said += std::format(" te{}{}{}{}", vc(view), vc(twin), kc(kind), hk(heap_key));
    return twin.k != g_tfail ? std::optional<u32>(0x6000 + static_cast<u32>(twin.k)) : std::nullopt;
  }
  static std::optional<u32> view_entry(const dr::HostList*, const HH&, usize heap_key, u64 handle, dr::ViewKind kind) {
    const u64 k = e_of(handle);
    g_said += std::format(" ve{}{}{}", k, kc(kind), hk(heap_key));
    return k != g_vfail ? std::optional<u32>(0x4000 + static_cast<u32>(k)) : std::nullopt;
  }
  std::optional<std::pair<usize, u64>> put(const dr::HostList*, usize heap_key, const HH&,
                                           std::span<const u32> words) const {
    PA pa{heap_key};
    return dr::put_by(pa, st->list_views, heap_key, words);
  }
  std::optional<dr::Place> place(const dr::HostList*, usize heap_key, const HH&, usize n) const {
    PA pa{heap_key};
    return dr::place_by(pa, st->list_views, heap_key, n);
  }
  static void add(u32 counter, u64 by) { g_said += std::format(" +{}:{}", counter, by); }
  static u64 gpu_handle(const HH& h, u32 view) { return 0x9000'0000 + h.id * 0x10000 + u64{view} * 32; }
  static void no_view_heap() {}
  static void undescribed(u8, u64) {}
  static void past_most(u8) {}
  static void past_size(u8, u32, u32) {}
  static void not_one_chunk() {}
};

std::pair<u32, std::vector<u32>> layout(Mix& m) {
  const u32 count = 1 + m.below(40);
  std::vector<u32> v;
  for (u32 k = 0; k < count; ++k) {
    if (m.below(4) != 0) {
      const u32 cls = m.below(4);
      v.push_back(k | cls << 16);
    }
  }
  if (m.below(3) == 0) std::reverse(v.begin(), v.end());
  return {count, std::move(v)};
}

shader::ResourceType kind_of(u32 n) {
  switch (n) {
    case 0: return shader::ResourceType::Srv;
    case 1: return shader::ResourceType::Uav;
    case 2: return shader::ResourceType::Cbv;
    default: return shader::ResourceType::Sampler;
  }
}

std::string arena(usize chunk, u64 offset, usize len) {
  std::string s = "[";
  if (chunk != 0) {
    const usize at = (chunk / 0x10 - 1) * 64 + static_cast<usize>(offset / 4);
    for (usize i = 0; i < len; ++i) s += std::format("{:x},", g_arena[(at + i) % 1024]);
  }
  return s + "]";
}

void dump(const dr::State& st, bool compute, dr::At at) {
  const dr::Built& b = dr::built_ref(st, compute, at);
  std::string s = std::format(" m{} n{} c{}+{} o{} L{} p{} k{},{},{},{} e[", b.made ? 1 : 0, b.count, b.chunk, b.offset,
                              b.owed, b.layout, b.prior ? 1 : 0, b.counts.moved, b.counts.buffers, b.counts.textures,
                              b.counts.objects);
  for (const u32 e : b.entries) s += std::format("{:x},", e);
  s += "] w[";
  for (const u32 w : b.words) s += std::format("{:x},", w);
  s += "] a[";
  for (const u16 a : b.at) s += std::format("{},", a);
  s += "] b[";
  for (const u16 k : b.bytes) s += std::format("{},", k);
  s += "]";
  if (b.made && b.chunk != 0) s += " s" + arena(b.chunk, b.offset, b.words.size());
  g_said += s;
}

dr::Root root(Mix& m, u64 base, u64 sbase) {
  const u32 r = m.below(8);
  switch (r) {
    case 0: return dr::RootConstants{};
    case 1: return dr::RootView{0x5000, 0};
    case 2: {
      const u32 j = m.below(12);
      return dr::RootTable{sbase + u64{j} * 32};
    }
    case 3: return dr::RootTable{base + 0x20'0000};
    default: {
      const u32 t = m.below(8);
      return dr::RootTable{base + u64{t} * 32};
    }
  }
}

dr::Described described_of(Mix& m) {
  const u32 d = m.below(10);
  if (d == 0) return dr::Described{};
  if (d <= 2) {
    const u32 i = m.below(3);
    return dr::Described{dr::Described::Kind::Persistent, i};
  }
  const u32 l = m.below(4);
  return dr::Described{dr::Described::Kind::Transient, l};
}

void set_slot(Mix& m, dr::State& st, usize c, usize s) {
  const std::vector<dr::Root>& roots = c == 1 ? st.compute : st.graphics;
  u64 table = 0;
  if (const auto* t = std::get_if<dr::RootTable>(&roots[s])) table = t->handle;
  if (m.below(6) == 0) table = 0x1234;
  const dr::Described d = described_of(m);
  st.table_slots[c][s].table = table;
  st.table_slots[c][s].described = d;
}

gpu::pipeline::Plan plan_of(Mix& m) {
  const u32 n = m.below(4);
  gpu::pipeline::Plan plan;
  for (u32 i = 0; i < n; ++i) {
    gpu::pipeline::TablePlan tp;
    tp.slot = static_cast<u8>(m.below(6));
    const u32 nu = m.below(4);
    for (u32 j = 0; j < nu; ++j) {
      const u32 kind = m.below(4);
      const bool other = m.below(4) == 0;
      u8 slot = tp.slot;
      if (other) slot = static_cast<u8>(m.below(6));
      const u32 off = m.below(64);
      shader::UsedResource u{};
      u.kind = kind_of(kind);
      u.slot = slot;
      u.table_offset_dwords = off * 8;
      tp.used.push_back(u);
    }
    const u32 nlen = m.below(42);
    u64 bits = 0;
    for (u32 k = 0; k < nlen; ++k) {
      if (m.below(2) == 1) {
        const u32 kind = m.below(3);
        tp.named.emplace_back(kind_of(kind));
        bits |= u64{1} << k;
      } else {
        tp.named.emplace_back(std::nullopt);
      }
    }
    if (m.below(4) == 0) {
      const u32 bit = m.below(64);
      bits |= u64{1} << bit;
    }
    if (m.below(8) != 0) tp.named_bits.push_back(bits);
    if (m.below(3) == 0) {
      const u32 ni = 1 + m.below(2);
      for (u32 j = 0; j < ni; ++j) {
        shader::resource::RootIndexedView v;
        v.table_slot = tp.slot;
        v.constant_slot = static_cast<u8>(m.below(6));
        v.constant_dword = m.below(4);
        const bool big = m.below(12) == 0;
        if (big) {
          v.byte_offset = m.below(1u << 20);
        } else {
          v.byte_offset = m.below(1600);
        }
        v.shift = static_cast<u8>(m.below(6));
        tp.indexed.push_back(v);
      }
    }
    const u32 nh = m.below(4);
    for (u32 j = 0; j < nh; ++j) {
      const bool far = m.below(40) == 0;
      u32 k = 0;
      if (far) {
        k = 16384 + m.below(4);
      } else {
        k = m.below(48);
      }
      tp.halves.push_back(k);
    }
    std::sort(tp.halves.begin(), tp.halves.end());
    tp.halves.erase(std::unique(tp.halves.begin(), tp.halves.end()), tp.halves.end());
    for (const u32 k : tp.halves) {
      const u32 d = m.below(8);
      tp.half_dwords.push_back(k * 8 + d);
    }
    if (m.below(3) != 0) {
      const u64 w = m.next();
      tp.slot_bits.push_back(w);
    }
    tp.every_slot = m.below(6) == 0;
    plan.tables.push_back(std::move(tp));
  }
  return plan;
}

void one_case(Mix& m) {
  const u64 base = reinterpret_cast<u64>(g_records.data());
  const u64 sbase = base + 0x10'0000;
  dr::State st;
  st.part = m.below(3);
  g_live = 1 + u64{m.below(3)};
  for (auto& slots : st.table_slots) slots.resize(5);
  if (m.below(2) == 1) st.built_pool.push_back(std::make_unique<dr::Built>());
  {
    const u32 epoch = m.below(6);
    const u32 few = m.below(4);
    const u32 singles = few == 0 ? m.below(2) : 16;
    const u64 named = m.next();
    std::array<u64, 3> writes{};
    for (u64& w : writes) w = m.below(3);
    auto l1 = layout(m);
    auto l2 = layout(m);
    auto l3 = layout(m);
    std::array<u32, 3> pl{};
    for (u32& p : pl) p = m.below(4);
    const u64 list = 1 + u64{m.below(2)};
    const u64 moved = m.below(2);
    const u64 cb = m.below(2);
    const u64 ct = m.below(2);
    const u64 co = m.below(2);
    const bool staged = m.below(2) == 1;
    std::array<u32, 4> uvals{};
    for (u32& u : uvals) {
      const bool big = m.below(10) == 0;
      if (big) {
        u = static_cast<u32>(m.next());
      } else {
        u = m.below(64);
      }
    }
    g.base = base;
    g.epoch = epoch;
    g.fail = 64;
    g.noscratch = false;
    g.singles_left = singles;
    g.singles_given = 0;
    g.named = named;
    g.writes = writes;
    g.layouts[0] = {0, {}};
    g.layouts[1] = std::move(l1);
    g.layouts[2] = std::move(l2);
    g.layouts[3] = std::move(l3);
    g.persistent_layout = pl;
    g.list = list;
    g.chunk = 0;
    g.used = 0;
    g_moved = moved;
    g_cb = cb;
    g_ct = ct;
    g_co = co;
    g_staged = staged;
    g_vfail = 999;
    g_tfail = 999;
    g_uvals = uvals;
  }
  for (usize i = 0; i < 64; ++i) {
    const u64 gen = m.below(3);
    g_records[i] = {gen, 0x1000 + i, 0, 0};
  }
  std::fill(std::begin(g_arena), std::end(g_arena), 0u);
  const u64 endk = 8 + u64{m.below(56)};
  const bool odd = m.below(2) == 1;
  const bool nohost = m.below(16) == 0;
  const bool less = m.below(3) == 0;
  const u32 cut = m.below(8);
  const u32 count = less ? (static_cast<u32>(endk) > cut ? static_cast<u32>(endk) - cut : 0) : static_cast<u32>(endk);
  const u32 scount = 4 + m.below(9);
  g_heaps[1] = H{1, base, base + endk * 32 + (odd ? 7 : 0), false, std::nullopt};
  if (!nohost) g_heaps[1].host = HH{1, count, 1};
  g_heaps[2] = H{2, sbase, sbase + 12 * 32, true, HH{2, scount, 2}};
  const u32 h0 = m.below(12);
  const u32 h1 = m.below(4);
  st.heaps = {h0 == 0 ? usize{0} : usize{1}, h1 == 0 ? usize{0} : usize{2}};
  for (usize c = 0; c < 2; ++c) {
    for (int j = 0; j < 5; ++j) {
      dr::Root r = root(m, base, sbase);
      (c == 1 ? st.compute : st.graphics).push_back(std::move(r));
    }
    for (usize s = 0; s < 5; ++s) set_slot(m, st, c, s);
  }
  g_said += std::format(" e{}{} n{}{} s{} h{}{}", endk, odd ? "+" : "", count, nohost ? "x" : "", scount, st.heaps[0],
                        st.heaps[1]);
  const u32 binds = 1 + m.below(6);
  for (u32 b = 0; b < binds; ++b) {
    const u32 muts = m.below(4);
    for (u32 j = 0; j < muts; ++j) {
      const u32 what = m.below(16);
      g_said += std::format(" *{}", what);
      switch (what) {
        case 0: g.epoch += 1; break;
        case 1: g_moved += 1; break;
        case 2: g_cb += 1; break;
        case 3: g_ct += 1; break;
        case 4: g_co += 1; break;
        case 5: st.part += 1; break;
        case 6: g.list += 1; break;
        case 7: g_live += 1; break;
        case 8: {
          const usize i = m.below(48);
          g_records[i][0] += 1;
          break;
        }
        case 9: {
          const usize i = m.below(3);
          g.writes[i] += 1;
          break;
        }
        case 10: {
          const usize id = 1 + static_cast<usize>(m.below(3));
          g.layouts[id] = layout(m);
          break;
        }
        case 11: {
          const u32 bit = m.below(64);
          g.named ^= u64{1} << bit;
          break;
        }
        case 12: {
          const usize c = m.below(2);
          const usize s = m.below(5);
          dr::Root r = root(m, base, sbase);
          (c == 1 ? st.compute : st.graphics)[s] = std::move(r);
          set_slot(m, st, c, s);
          break;
        }
        case 13: {
          const usize c = m.below(2);
          const usize s = m.below(5);
          set_slot(m, st, c, s);
          break;
        }
        case 14: {
          // A new fill at a root slot (set_table): the list before is prior if it was made.
          const usize c = m.below(2);
          const u32 s = m.below(5);
          dr::Built& bt = *dr::built_mut(st, c == 1, dr::At{false, s});
          bt.prior = bt.made;
          bt.made = false;
          break;
        }
        default: {
          const usize u = m.below(4);
          const u32 v = m.below(64);
          g_uvals[u] = v;
          break;
        }
      }
    }
    u64 fail = 64;
    if (m.below(12) == 0) fail = m.below(48);
    u64 vfail = 999;
    if (m.below(12) == 0) vfail = m.below(48);
    u64 tfail = 999;
    if (m.below(12) == 0) tfail = 0x100 + u64{m.below(48)};
    const bool noscratch = m.below(16) == 0;
    g.fail = fail;
    g_vfail = vfail;
    g_tfail = tfail;
    g.noscratch = noscratch;
    const bool compute = m.below(2) == 1;
    const bool halfv = m.below(3) == 0;
    const gpu::pipeline::Plan plan = plan_of(m);
    const bool lists = m.below(5) != 0;
    g_said += std::format(" #{}{}{}{} f{} v{} t{}{} T{}", b, compute ? 'c' : 'g', lists ? 'L' : 'S', halfv ? "h" : "",
                          fail, vfail, tfail, noscratch ? "x" : "", plan.tables.size());
    for (const gpu::pipeline::TablePlan& tp : plan.tables) {
      g_said += std::format(" [{} u{} n{} i{} h{} d{} b{}{}]", tp.slot, tp.used.size(), tp.named.size(),
                            tp.indexed.size(), tp.halves.size(), tp.half_dwords.size(), tp.slot_bits.size(),
                            tp.every_slot ? "e" : "");
    }
    TA ta{&st};
    if (lists) {
      std::vector<std::pair<u8, u32>> made{{0xff, 0}};
      const std::optional<u64> handle = dr::table_lists_by(ta, st, nullptr, halfv, plan, compute, made);
      g_said += std::format(" ={}", handle ? std::format("{:x}", *handle) : std::string("-"));
      std::string s = " M[";
      for (const auto& [slot, word] : made) s += std::format("{}:{:x},", slot, word);
      s += "] W[";
      for (const u32 w : st.scratch.words) s += std::format("{:x},", w);
      s += "] P[";
      for (const dr::Placed& p : st.scratch.starts) {
        std::string src;
        if (p.source.own) {
          src = std::format("o{}", p.source.from);
        } else {
          src = std::format("{}{}", p.source.table.persistent ? 'p' : 's', p.source.table.index);
        }
        s += std::format("{}:{}:{}:{}+{}{},", p.slot, src, p.len, p.chunk, p.offset, arena(p.chunk, p.offset, p.len));
      }
      s += "] S[";
      for (const u32 k : st.scratch.selected) s += std::format("{},", k);
      s += "]";
      g_said += s;
    } else {
      std::vector<shader::UsedResource> used;
      for (const gpu::pipeline::TablePlan& tp : plan.tables) used.insert(used.end(), tp.used.begin(), tp.used.end());
      dr::sampler_tables_by(ta, st, nullptr, std::span<const shader::UsedResource>(used), compute);
    }
    const usize c = compute ? 1 : 0;
    std::vector<std::pair<char, u32>> seen;
    for (const gpu::pipeline::TablePlan& tp : plan.tables) {
      const usize s = tp.slot;
      if (s >= 5) continue;
      const dr::Described& d = st.table_slots[c][s].described;
      if (d.kind == dr::Described::Kind::None) continue;
      const dr::At at = d.kind == dr::Described::Kind::Transient ? dr::At{false, tp.slot}
                                                                  : dr::At{true, static_cast<u32>(d.value)};
      const std::pair<char, u32> key{at.persistent ? 'p' : 's', at.index};
      if (std::find(seen.begin(), seen.end(), key) != seen.end() || (at.persistent && !st.persistent.contains(at.index))) {
        continue;
      }
      seen.push_back(key);
      g_said += std::format(" {}{}:", key.first, key.second);
      dump(st, compute, at);
    }
    std::vector<std::tuple<usize, u64, u32>> views;
    st.list_views.for_each([&](const std::pair<u64, u64>& k, u32 v) {
      views.emplace_back(hk(static_cast<usize>(k.first)), k.second, v);
    });
    std::sort(views.begin(), views.end());
    std::string s = " v[";
    for (const auto& [h, ch, v] : views) s += std::format("{}.{}:{},", h, ch, v);
    s += "]";
    g_said += s;
  }
}

}  // namespace

int gpu_draw_tables_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-draw-tables") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  Mix m{0x6b7a'b1e5};
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case(m);
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  return 0;
}
