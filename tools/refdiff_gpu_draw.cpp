// `refdiff gpu-draw-state <n>` (refdiff-rs gpu_draw_state.rs: draw.rs's
// state that needs no host, as it stands, with stand-ins for the host list,
// host, tablefill, bufobj and shadow): each case is one of five kinds. The
// root arguments the host list has (`Sent`: begins, forgets, constants'
// spans, views and tables set, constants sent) with the commands and counters
// they gave; the fixed-function caches (topology, viewports, scissors, blend
// factor, stencil reference, depth bounds, pipeline sets, clears, root
// signatures) with the commands they gave; joined ranges and what meets them,
// the scratch length and the HUD's projected scissors; the pass's picks taken
// and put, and what they keep; the bits of the slots made readable (`Seen`)
// over a list whose id, refreshes and texture writes change.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "larp/gpu/draw.h"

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

std::string g_said;
bool g_depth_bounds = true;
u64 g_opened = 0;

struct List {
  u64 id = 1;
  u64 refresh = 0;
  u64 writes = 0;
};
const List* as(const dr::HostList* l) { return reinterpret_cast<const List*>(l); }
const dr::HostList* host(const List& l) { return reinterpret_cast<const dr::HostList*>(&l); }

u32 bits(f32 x) {
  u32 b = 0;
  std::memcpy(&b, &x, 4);
  return b;
}
f32 from_bits(u32 b) {
  f32 x = 0;
  std::memcpy(&x, &b, 4);
  return x;
}

void install() {
  dr::DrawHooks h;
  h.host_list_id = [](const dr::HostList* l) { return as(l)->id; };
  h.host_list_refresh_key = [](const dr::HostList* l) { return std::pair{as(l)->id, as(l)->refresh}; };
  h.host_list_texture_writes = [](const dr::HostList* l) { return as(l)->writes; };
  h.host_depth_bounds = [] { return g_depth_bounds; };
  h.root_argument = [](const dr::HostList*, bool compute, u32 param, dr::Arg kind, u64 value) {
    g_said += std::format(" a{}{}:{}={:x}", compute ? 'c' : 'g', param, static_cast<u32>(kind), value);
  };
  h.root_constants = [](const dr::HostList*, bool compute, u32 param, std::span<const u32> words, u32 offset) {
    g_said += std::format(" k{}{}@{}:", compute ? 'c' : 'g', param, offset);
    for (const u32 w : words) g_said += std::format("{:x},", w);
  };
  h.viewports = [](const dr::HostList*, std::span<const dr::Viewport> v) {
    g_said += std::format(" v{}", v.size());
    for (const auto& x : v)
      for (const f32 f : {x.x, x.y, x.width, x.height, x.min_depth, x.max_depth}) g_said += std::format(",{:x}", bits(f));
  };
  h.scissors = [](const dr::HostList*, std::span<const dr::Rect> r) {
    g_said += std::format(" s{}", r.size());
    for (const auto& x : r) g_said += std::format(",{}/{}/{}/{}", x.left, x.top, x.right, x.bottom);
  };
  h.blend_factor = [](const dr::HostList*, const std::array<f32, 4>* f) {
    if (f == nullptr) {
      g_said += " b-";
    } else {
      g_said += std::format(" b{:x},{:x},{:x},{:x}", bits((*f)[0]), bits((*f)[1]), bits((*f)[2]), bits((*f)[3]));
    }
  };
  h.stencil_ref = [](const dr::HostList*, u32 r) { g_said += std::format(" r{:x}", r); };
  h.depth_bounds = [](const dr::HostList*, f32 a, f32 b) { g_said += std::format(" d{:x},{:x}", bits(a), bits(b)); };
  h.topology = [](const dr::HostList*, u32 t) { g_said += std::format(" t{}", t); };
  h.tablefill_add = [](u32 n, u64) { g_said += std::format(" n{}", n); };
  h.bufobj_opened = [] { return g_opened; };
  dr::set_draw_hooks(h);
}

std::string took() { return std::exchange(g_said, std::string()); }

f32 pick_f32(Mix& m) {
  const u32 k = m.below(8);
  switch (k) {
    case 0: return 0.0f;
    case 1: return -0.0f;
    case 2: return 1.0f;
    case 3: return 0.5f;
    case 4: return from_bits(0x7fc0'0000);
    case 5: return 1920.0f;
    case 6: {
      const u32 v = m.below(4000);
      return static_cast<f32>(v) - 1000.0f;
    }
    default: {
      const u64 b = m.next();
      return from_bits(static_cast<u32>(b));
    }
  }
}

std::vector<u32> values(Mix& m) {
  static constexpr usize kLens[] = {0, 1, 2, 4, 8, 64, 70};
  const u32 k = m.below(7);
  const usize len = kLens[k];
  std::vector<u32> v;
  for (usize i = 0; i < len; ++i) {
    const u32 odd = m.below(4);
    if (odd == 0) {
      const u32 w = m.below(1000);
      v.push_back(w);
    } else {
      v.push_back(static_cast<u32>(i));
    }
  }
  return v;
}

void sent_case(Mix& m, std::string& out) {
  List list;
  dr::Sent sent;
  const u32 ops = 4 + m.below(28);
  for (u32 i = 0; i < ops; ++i) {
    const u32 op = m.below(6);
    const bool c = m.below(2) == 1;
    const u32 param = m.below(6);
    switch (op) {
      case 0:
        sent.begin(c);
        out += std::format(" B{}", c ? 1 : 0);
        break;
      case 1:
        sent.forget(c, param);
        out += std::format(" F{}{}", c ? 1 : 0, param);
        break;
      case 2: {
        const auto v = values(m);
        const auto r = sent.update_constants(c, param, v);
        out += std::format(" U{}-{}", r.begin, r.end);
        break;
      }
      case 3:
      case 5: {
        const u32 k = m.below(4);
        static constexpr dr::Arg kKinds[] = {dr::Arg::Srv, dr::Arg::Cbv, dr::Arg::Uav, dr::Arg::Table};
        u64 value = 0;
        if (op == 3) {
          value = m.below(3);
        } else {
          value = m.next();
        }
        sent.set(host(list), c, param, kKinds[k], value);
        out += std::format(" S{}", took());
        break;
      }
      default: {
        const auto v = values(m);
        sent.constants(host(list), c, param, v);
        out += std::format(" K{}", took());
        break;
      }
    }
  }
  for (usize c = 0; c < 2; ++c) {
    out += " |";
    for (const auto& h : sent.had[c]) {
      u32 fold = 0x811c'9dc5u;
      for (const u32 w : h.words) fold = (fold ^ w) * 0x0100'0193u;
      out += std::format(" {}:{:x}:{}:{:x}", h.kind, h.value, h.words.size(), fold);
    }
  }
}

void fixed_case(Mix& m, std::string& out) {
  List list;
  dr::State state;
  g_depth_bounds = m.below(2) == 1;
  const u32 ops = 4 + m.below(28);
  for (u32 i = 0; i < ops; ++i) {
    const u32 op = m.below(9);
    switch (op) {
      case 0: {
        const u32 t = m.below(22);
        state.set_topology(host(list), t);
        break;
      }
      case 1: {
        const u32 n = m.below(3);
        std::vector<dr::Viewport> v;
        for (u32 k = 0; k < n; ++k) {
          const f32 a = pick_f32(m);
          const f32 b = pick_f32(m);
          const f32 w = pick_f32(m);
          const f32 h = pick_f32(m);
          const f32 lo = pick_f32(m);
          const f32 hi = pick_f32(m);
          v.push_back({a, b, w, h, lo, hi});
        }
        state.set_viewports(host(list), v);
        break;
      }
      case 2: {
        const u32 n = m.below(3);
        std::vector<dr::Rect> v;
        for (u32 k = 0; k < n; ++k) {
          const auto l = static_cast<i32>(m.below(3));
          const auto t = static_cast<i32>(m.below(3));
          const auto r = static_cast<i32>(m.below(3));
          const auto b = static_cast<i32>(m.below(3));
          v.push_back({l, t, r, b});
        }
        state.set_scissors(host(list), v);
        break;
      }
      case 3: {
        const bool none = m.below(3) == 0;
        if (none) {
          state.set_blend_factor(host(list), nullptr);
        } else {
          const f32 a = pick_f32(m);
          const f32 b = pick_f32(m);
          const f32 c = pick_f32(m);
          const f32 d = pick_f32(m);
          const std::array<f32, 4> f = {a, b, c, d};
          state.set_blend_factor(host(list), &f);
        }
        break;
      }
      case 4: {
        const u32 r = m.below(3);
        state.set_stencil_ref(host(list), r);
        break;
      }
      case 5: {
        const f32 a = pick_f32(m);
        const f32 b = pick_f32(m);
        state.set_depth_bounds(host(list), a, b);
        break;
      }
      case 6: {
        const usize p = m.below(3);
        state.set_pipeline(p);
        out += " P";
        break;
      }
      case 7:
        state.clear();
        out += " C";
        break;
      default: {
        const bool lost = m.below(2) == 1;
        if (lost) state.host_compute_lost();
        const bool c = m.below(2) == 1;
        const usize root = m.below(3);
        state.bind_root_if_changed(c, root, [] { g_said += " R"; });
        out += std::format(" L{}", lost ? 1 : 0);
        break;
      }
    }
    out += took();
  }
  out += std::format(" | {} {} {} {} {} {} {}", state.topology, state.topology_set ? 1 : 0, state.viewports.size(),
                     state.scissors.size(), state.pipeline, state.host_roots[0], state.host_roots[1]);
}

void ranges_case(Mix& m, std::string& out) {
  const u32 n = m.below(12);
  std::vector<std::pair<u64, u64>> ranges;
  for (u32 i = 0; i < n; ++i) {
    const u64 s = m.below(100);
    const u64 l = m.below(20);
    ranges.emplace_back(s, s + l);
  }
  dr::joined(ranges);
  for (const auto& [a, b] : ranges) out += std::format(" {}-{}", a, b);
  out += " |";
  for (int i = 0; i < 6; ++i) {
    const u64 s = m.below(120);
    const u64 l = m.below(10);
    out += std::format(" {}", dr::meets(ranges, {s, s + l}) ? 1 : 0);
  }
  u64 rects = m.next();
  const u32 rs = m.below(64);
  const u64 factor = m.below(8);
  u64 stride = m.next();
  const u32 ss = m.below(64);
  rects >>= rs;
  stride >>= ss;
  if (const auto v = dr::rects_scratch_len(rects, factor, stride)) {
    out += std::format(" | {:x}", *v);
  } else {
    out += " | -";
  }
  const f32 x = pick_f32(m);
  const f32 y = pick_f32(m);
  const f32 w = pick_f32(m);
  const f32 h = pick_f32(m);
  const dr::Viewport vp{x, y, w, h, 0.0f, 1.0f};
  const u32 k = m.below(4);
  std::vector<dr::Rect> src;
  for (u32 i = 0; i < k; ++i) {
    const i32 l = static_cast<i32>(m.below(5000)) - 500;
    const i32 t = static_cast<i32>(m.below(5000)) - 500;
    const i32 r = static_cast<i32>(m.below(5000)) - 500;
    const i32 b = static_cast<i32>(m.below(5000)) - 500;
    src.push_back({l, t, r, b});
  }
  std::vector<dr::Rect> hud;
  dr::map_hud_scissors_into(hud, src, vp);
  for (const auto& r : hud) out += std::format(" {}/{}/{}/{}", r.left, r.top, r.right, r.bottom);
}

void picks_case(Mix& m, std::string& out) {
  // Four copies, by address only (the picks keep and compare their pointers).
  static char tags[4];
  std::vector<dr::ShadowRef> shadows;
  for (usize k = 0; k < 4; ++k)
    shadows.push_back(dr::ShadowRef(dr::ShadowRef(), reinterpret_cast<gpu::shadow::Shadow*>(&tags[k])));
  const auto idx = [&](const dr::ShadowRef& s) {
    for (usize k = 0; k < shadows.size(); ++k)
      if (shadows[k] == s) return k;
    std::abort();
  };
  dr::Picks picks;
  const u32 ops = 4 + m.below(40);
  for (u32 i = 0; i < ops; ++i) {
    const u32 slot = m.below(16);
    const bool take = m.below(3) == 0;
    if (take) {
      const auto p = picks.take(slot);
      if (!p) {
        out += std::format(" T{}-", slot);
        continue;
      }
      out += std::format(" T{}", slot);
      if (p->copy) {
        out += std::format(":{}/{}/{}", idx(p->copy->shadow), p->copy->from, p->copy->to);
      } else {
        out += ":-";
      }
      out += std::format(":{}/{}", p->watch.first, p->watch.second);
      if (p->entry) {
        out += std::format(":{}", *p->entry);
      } else {
        out += ":-";
      }
    } else {
      const bool none = m.below(4) == 0;
      std::optional<dr::PickedCopy> copy;
      if (!none) {
        const u32 k = m.below(4);
        const u64 from = m.below(8);
        const u64 len = m.below(8);
        copy = dr::PickedCopy{shadows[k], from, from + 1 + len};
      }
      const u64 wa = m.below(3);
      const u64 wb = m.below(3);
      const bool has = m.below(2) == 1;
      std::optional<u32> entry;
      if (has) {
        const u32 e = m.below(5);
        entry = e;
      }
      picks.put(slot, dr::Picked{std::move(copy), {wa, wb}, entry});
      out += std::format(" P{}", slot);
    }
  }
  out += std::format(" | {}", picks.views);
  for (const auto& [e, s] : picks.by_entry) out += std::format(" e{}/{}", e, s);
  for (usize k = 0; k < shadows.size(); ++k) {
    const auto it = picks.spans.find(reinterpret_cast<usize>(shadows[k].get()));
    if (it == picks.spans.end()) continue;
    out += std::format(" s{}={}", k, idx(it->second.shadow));
    for (const auto& [a, n] : it->second.from) out += std::format(",f{}x{}", a, n);
    for (const auto& [a, n] : it->second.to) out += std::format(",t{}x{}", a, n);
  }
  for (u64 a = 0; a < 3; ++a) {
    for (u64 b = 0; b < 3; ++b) {
      const auto it = picks.by_watch.find({a, b});
      if (it == picks.by_watch.end()) continue;
      out += std::format(" w{}{}", a, b);
      std::vector<u32> members;
      picks.pages.at(a / dr::Picks::kPage).watches.at(it->second).append(members);
      std::ranges::sort(members);
      for (const u32 s : members) out += std::format(",{}", s);
    }
  }
  out += " |";
  for (u32 s = 0; s < 16; ++s) out += picks.slots.contains(s) ? "1" : "0";
  out += std::format(" {}", picks.spans.size());
}

void seen_case(Mix& m, std::string& out) {
  List list;
  dr::Seen seen;
  const u32 ops = 4 + m.below(30);
  for (u32 i = 0; i < ops; ++i) {
    const u32 op = m.below(7);
    switch (op) {
      case 0: {
        const u64 live = m.below(3);
        seen.begin(host(list), live);
        break;
      }
      case 1: {
        const usize n = m.below(200);
        const u32 k = m.below(3);
        const bool tex = m.below(2) == 1;
        static constexpr dr::ViewKind kKinds[] = {dr::ViewKind::Srv, dr::ViewKind::Uav, dr::ViewKind::Cbv};
        const auto r = seen.ready(host(list), n, kKinds[k], tex);
        out += std::format(" r{}", r ? static_cast<u32>(*r) : 9u);
        break;
      }
      case 2: {
        const usize n = m.below(200);
        const u32 k = m.below(5);
        const bool writes = m.below(2) == 1;
        static constexpr dr::Steady::Kind kKinds[] = {dr::Steady::Kind::Read, dr::Steady::Kind::Any,
                                                      dr::Steady::Kind::Held, dr::Steady::Kind::Object,
                                                      dr::Steady::Kind::Texture};
        seen.made_ready(host(list), n, dr::Steady{kKinds[k], writes});
        out += " m";
        break;
      }
      case 3: {
        const u64 d = m.below(2);
        list.refresh += d;
        break;
      }
      case 4: {
        const u64 d = m.below(2);
        list.writes += d;
        break;
      }
      case 5: {
        const u64 id = m.below(3);
        list.id = id;
        break;
      }
      default: {
        const u64 d = m.below(2);
        g_opened += d;
        seen.objects_now();
        break;
      }
    }
  }
  out += std::format(" | {} {} {} {} {} {} {} {}", seen.live, seen.list, seen.refresh, seen.textures, seen.opened,
                     seen.buffers_emptied, seen.textures_emptied, seen.objects_emptied);
  out += " |";
  for (usize n = 0; n < 200; ++n) {
    const u32 b = (seen.read.test(n) ? 1u : 0u) | (seen.write.test(n) ? 2u : 0u) | (seen.texture.test(n) ? 4u : 0u) |
                  (seen.owned_read.test(n) ? 8u : 0u) | (seen.owned_write.test(n) ? 16u : 0u) |
                  (seen.object_read.test(n) ? 32u : 0u);
    if (b != 0) out += std::format(" {}:{}", n, b);
  }
  const auto e = static_cast<u32>(m.next());
  out += std::format(" | {} {}", static_cast<u32>(dr::lasts_of(e)), static_cast<u32>(dr::own_of(e)));
}

int gpu_draw_state_cases(u64 n) {
  install();
  Mix m{0xd4a3'57a7};
  g_opened = 0;
  for (u64 c = 0; c < n; ++c) {
    std::string out;
    const u32 kind = m.below(5);
    switch (kind) {
      case 0: sent_case(m, out); break;
      case 1: fixed_case(m, out); break;
      case 2: ranges_case(m, out); break;
      case 3: picks_case(m, out); break;
      default: seen_case(m, out); break;
    }
    std::printf("%llu %u:%s\n", static_cast<unsigned long long>(c), kind, out.c_str());
  }
  return 0;
}

}  // namespace

int gpu_draw_run(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[1], "gpu-draw-state") == 0)
    return gpu_draw_state_cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
