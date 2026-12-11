// `refdiff gpu-host-create <n>` (the Rust side: host.rs's struct Host, host() and create() verbatim with the same
// driver on stand-ins): per case one of 2 groups: host() twice with host_if_initialized/the cell before and after
// (an older case's Host is let go of silently, as the Rust's leaked static), or create() itself, its Host said and
// let go of. The stand-ins say each call and each object's release. Never two draws of the Mix in one expression.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <string>
#include <string_view>

#include "larp/gpu/host.h"
#include "larp/gpu/host_device.h"

using namespace larp;

namespace {

namespace ho = larp::gpu::host;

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

constexpr std::array<u32, 6> CODES = {0x8000'4005, 0x887A'0004, 0x8007'000E, 0x887A'0005, 0x887A'0022, 0x8007'0057};
constexpr std::array<std::string_view, 3> BUILDS = {"dev", "v1.2.4-amd", "neo-t9"};

i32 code(Mix& m) {
  const u32 pick = m.below(8);
  if (pick < 6) return static_cast<i32>(CODES[pick]);
  if (pick == 6) {
    const u32 r = static_cast<u32>(m.next());
    return static_cast<i32>(r | 0x8000'0000u);
  }
  return 1;
}
i32 answer(Mix& m, u32 ok, u32 of) {
  const u32 pick = m.below(of);
  return pick < ok ? 0 : code(m);
}
bool flag(Mix& m, u32 of) { return m.below(of) == 0; }

struct Case {
  bool debug = false, gbv = false, dred = false, streamline = false, wine = false, capturing = false;
  bool gpu_mod = false, timing_mod = false;
  i32 layer_hr = 0;
  bool layer_fill = false;
  i32 d1 = 0, d2 = 0;
  i32 dred_hr = 0;
  bool dred_fill = false;
  i32 device = 0;
  i32 o1_hr = 0;
  u32 wmin = 0, wmax = 0;
  i32 info = 0;
  bool slfg_queue = false;
  std::array<i32, 3> queue{};
  std::array<i32, 4> fence{};
  i32 event = 0;
  u32 rtv = 0;
  i32 factory = 0, by_luid = 0;
  bool identity = false;
  u32 luid_low = 0;
  i32 luid_high = 0;
  std::string_view build;
};

Case g_case;
u32 g_next = 0;
usize g_queues = 0;
usize g_fences = 0;
bool g_quiet = false;
std::string g_log;

void say(std::string_view text) {
  if (g_quiet) return;
  g_log += text;
  g_log += '\n';
}
std::string hex(i32 c) { return std::format("{:#x}", static_cast<u32>(c)); }

// A stand-in object: kind and number.
struct Obj {
  const char* kind;
  u32 id;
};
std::string name(const void* o) {
  const auto* obj = static_cast<const Obj*>(o);
  return std::format("{}{}", obj->kind, obj->id);
}
void* obj(const char* kind) {
  ++g_next;
  return new Obj{kind, g_next};
}
// The Rust's `made`: says the call with its code and, where made, the object.
i32 made(const std::string& what, i32 c, const char* kind, void** out) {
  if (c >= 0) {
    *out = obj(kind);
    say(std::format("{} {} {}", what, hex(c), name(*out)));
  } else {
    *out = nullptr;
    say(std::format("{} {}", what, hex(c)));
  }
  return c;
}

void install() {
  ho::DeviceCalls d;
  d.release = [](void* o) {
    say(std::format("drop {}", name(o)));
    delete static_cast<Obj*>(o);
  };
  d.check_feature = [](ID3D12Device* device, ho::Feature f, ho::Features* io) -> i32 {
    say(std::format("CheckFeatureSupport {} {} {}", name(device), static_cast<u32>(f), hex(g_case.o1_hr)));
    io->wave_min = g_case.wmin;
    io->wave_max = g_case.wmax;
    return g_case.o1_hr;
  };
  d.adapter_luid = [](ID3D12Device* device) {
    say(std::format("GetAdapterLuid {}", name(device)));
    return ho::Luid{g_case.luid_low, g_case.luid_high};
  };
  d.log = [](Level level, std::string_view text) {
    const char* lv = level == Level::Error ? "ERROR" : level == Level::Warn ? "WARN" : level == Level::Info ? "INFO" : "DEBUG";
    say(std::format("{} {}", lv, text));
  };
  ho::set_device_calls(d);
  ho::CreateCalls c;
  c.prepare_host = [] { say("prepare_host"); };
  c.pix_load = [] { say("pix load"); };
  c.pix_capturing = [] {
    say(std::format("pix capturing {}", g_case.capturing));
    return g_case.capturing;
  };
  c.pix_mark_attached = [] { say("pix mark_attached"); };
  c.debug_on = [] { return g_case.debug; };
  c.gbv_on = [] { return g_case.debug && g_case.gbv; };
  c.dred_on = [] { return g_case.dred; };
  c.debug_interface = [](ho::DebugInterface which, void** out) -> i32 {
    const bool debug = which == ho::DebugInterface::Debug;
    const i32 hr = debug ? g_case.layer_hr : g_case.dred_hr;
    const bool filled = debug ? g_case.layer_fill : g_case.dred_fill;
    say(std::format("D3D12GetDebugInterface {} {} {}", debug ? "debug" : "dred", hex(hr), filled));
    *out = filled && hr >= 0 ? obj(debug ? "debug" : "dred") : nullptr;
    return hr;
  };
  c.enable_debug_layer = [](void* l) { say(std::format("EnableDebugLayer {}", name(l))); };
  c.debug_cast = [](void*, u32 which, void** out) -> i32 {
    return which == 1 ? made("cast debug1", g_case.d1, "debug1_", out) : made("cast debug2", g_case.d2, "debug2_", out);
  };
  c.set_gbv = [](void* d1, bool on) { say(std::format("SetEnableGPUBasedValidation {} {}", name(d1), on)); };
  c.set_gbv_flags = [](void* d2, u32 f) { say(std::format("SetGPUBasedValidationFlags {} {}", name(d2), f)); };
  c.dred_breadcrumbs = [](void* s, i32 e) { say(std::format("SetAutoBreadcrumbsEnablement {} {}", name(s), e)); };
  c.dred_page_faults = [](void* s, i32 e) { say(std::format("SetPageFaultEnablement {} {}", name(s), e)); };
  c.streamline = [] {
    say(std::format("slfg backend_streamline {}", g_case.streamline));
    return g_case.streamline;
  };
  c.slfg_init = [] { say("slfg init"); };
  c.slfg_device_made = [](ID3D12Device* device) -> void* {
    say(std::format("slfg device_made {} {}", name(device), g_case.slfg_queue));
    return g_case.slfg_queue ? obj("slqueue") : nullptr;
  };
  c.build_name = [] { return g_case.build; };
  c.on_wine = [] { return g_case.wine; };
  c.module_loaded = [](const wchar_t* n) {
    const bool gpu = std::wstring_view(n) == L"WinPixGpuCapturer.dll";
    const bool found = gpu ? g_case.gpu_mod : g_case.timing_mod;
    say(std::format("GetModuleHandleW {} {}", gpu ? "WinPixGpuCapturer.dll" : "WinPixTimingCapturer.dll", found));
    if (!found) (void)ho::error_from_thread(static_cast<i32>(0x8007'007Eu));
    return found;
  };
  c.host_device = []() -> std::expected<ID3D12Device*, ho::WinError> {
    void* d = nullptr;
    const i32 hr = made("create_host_device", g_case.device, "device", &d);
    if (hr < 0) return std::unexpected(ho::error_from_thread(hr));
    return static_cast<ID3D12Device*>(d);
  };
  c.samplers_prime = [](ID3D12Device* device) { say(std::format("samplers prime {}", name(device))); };
  c.tdr_log = [] { say("tdr log"); };
  c.set_host_max_wave = [](u32 n) { say(std::format("set_host_max_wave {}", n)); };
  // Upstream #2811: the vendor check reads the adapter of a real device; the Rust harness says nothing of it.
  c.set_host_nvidia = [](ID3D12Device*) {};
  c.info_queue = [](ID3D12Device* device, void** out) {
    return made(std::format("cast info {}", name(device)), g_case.info, "info", out);
  };
  c.create_queue = [](ID3D12Device* device, i32 type, void** out) {
    const usize i = g_queues++;
    return made(std::format("CreateCommandQueue {} {}", name(device), type), g_case.queue[i], "queue", out);
  };
  c.create_fence = [](ID3D12Device* device, u64 v, void** out) {
    const usize i = g_fences++;
    return made(std::format("CreateFence {} {} 0", name(device), v), g_case.fence[i], "fence", out);
  };
  c.create_event = [](void** out) -> i32 {
    say(std::format("CreateEventW false false {}", hex(g_case.event)));
    *out = g_case.event >= 0 ? reinterpret_cast<void*>(static_cast<uptr>(0x1000 + g_next)) : nullptr;
    return g_case.event;
  };
  c.rtv_size = [](ID3D12Device* device) {
    say(std::format("GetDescriptorHandleIncrementSize {} 2", name(device)));
    return g_case.rtv;
  };
  c.factory4 = [](void** out) { return made("CreateDXGIFactory2 0", g_case.factory, "factory", out); };
  c.adapter_by_luid = [](void* f, ho::Luid l, void** out) {
    return made(std::format("EnumAdapterByLuid {} {} {}", name(f), l.low, l.high), g_case.by_luid, "adapter", out);
  };
  c.pipeline_identity = [](void* a, bool pix) -> ho::WindowsIdentity* {
    say(std::format("windows_pipeline_identity {} {} {}", name(a), pix, g_case.identity));
    // The identity stands for the adapter's number (never released: the Rust's is a plain value).
    return g_case.identity ? reinterpret_cast<ho::WindowsIdentity*>(static_cast<uptr>(static_cast<Obj*>(a)->id)) : nullptr;
  };
  c.set_windows_identity = [](ho::WindowsIdentity* i) {
    say(i == nullptr ? std::string("set_windows_identity None")
                     : std::format("set_windows_identity Some({})", reinterpret_cast<uptr>(i)));
  };
  c.require_shader_caps = [](ID3D12Device* device) { say(std::format("require_shader_caps {}", name(device))); };
  c.require_ray_queries = [](ID3D12Device* device) { say(std::format("require_ray_queries {}", name(device))); };
  ho::set_create_calls(c);
}

std::string opt_name(const void* o) { return o == nullptr ? std::string("-") : name(o); }

void describe(ho::Host& h) {
  say(std::format("host {} queues {} {} fences {} {} copy {} {} tiles {} event {:#x} rtv {} messages {} adapter {}",
                  name(h.device), name(h.queues[0]), name(h.queues[1]), name(h.fences[0]), name(h.fences[1]),
                  name(h.copy_queue), name(h.copy_fence), name(h.tiles_fence), reinterpret_cast<uptr>(h.event),
                  h.rtv_size, opt_name(h.messages), opt_name(h.adapter)));
  auto arr = [](ho::Locked<std::array<u64, 2>>& l) {
    const std::lock_guard<std::mutex> g(l.lock);
    return std::format("[{}, {}]", l.value[0], l.value[1]);
  };
  bool presenter = false;
  {
    const std::lock_guard<std::mutex> g(h.presenter.lock);
    presenter = h.presenter.value != nullptr;
  }
  say(std::format("state {} {} {} {} {} {} {} {} {} {} {} {} {} {}", arr(h.submitted), arr(h.waited),
                  arr(h.copy_waited), h.signalled[0].load(), h.signalled[1].load(), h.ordered[0].load(),
                  h.ordered[1].load(), h.sends_made.load(), h.sends_at.load(), h.copy_sent.load(), h.tiles_sent.load(),
                  h.tiles_waited.load(), presenter, h.pix_queue_events.size()));
}

}  // namespace

int gpu_host_create_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-create") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30'000;
  install();
  Mix m{0x4057'c4ea};
  std::string all;
  for (u64 k = 0; k < n; ++k) {
    const u32 group = m.below(2);
    Case c;
    c.debug = flag(m, 2);
    c.gbv = flag(m, 2);
    c.dred = flag(m, 3);
    c.streamline = flag(m, 4);
    c.wine = flag(m, 4);
    c.capturing = flag(m, 3);
    c.gpu_mod = flag(m, 3);
    c.timing_mod = flag(m, 3);
    c.layer_hr = answer(m, 4, 5);
    c.layer_fill = m.below(5) != 0;
    c.d1 = answer(m, 3, 4);
    c.d2 = answer(m, 3, 4);
    c.dred_hr = answer(m, 3, 4);
    c.dred_fill = m.below(4) != 0;
    c.device = answer(m, 6, 7);
    c.o1_hr = answer(m, 4, 5);
    constexpr std::array<u32, 5> MINS = {4, 8, 16, 32, 64};
    constexpr std::array<u32, 3> MAXES = {32, 64, 128};
    c.wmin = MINS[m.below(5)];
    c.wmax = MAXES[m.below(3)];
    c.info = answer(m, 3, 4);
    c.slfg_queue = flag(m, 4);
    for (usize i = 0; i < 3; ++i) c.queue[i] = answer(m, 14, 15);
    for (usize i = 0; i < 4; ++i) c.fence[i] = answer(m, 14, 15);
    c.event = answer(m, 14, 15);
    c.rtv = m.below(100);
    c.factory = answer(m, 4, 5);
    c.by_luid = answer(m, 4, 5);
    c.identity = m.below(3) != 0;
    c.luid_low = static_cast<u32>(m.next());
    c.luid_high = static_cast<i32>(static_cast<u32>(m.next()));
    c.build = BUILDS[m.below(3)];
    // A new case: the older case's Host goes unsaid (the Rust leaks it).
    g_quiet = true;
    { auto old = ho::detail::reset_host_cell(); }
    g_quiet = false;
    g_case = c;
    g_next = 0;
    g_queues = 0;
    g_fences = 0;
    say(std::format("case {} group {}", k, group));
    if (group == 0) {
      say(std::format("initialized {}", ho::host_if_initialized() != nullptr));
      ho::Host* h = ho::host();
      say(std::format("host {}", h != nullptr));
      if (h != nullptr) describe(*h);
      say(std::format("again {}", ho::host() != nullptr));
      say(std::format("initialized {} cell {}", ho::host_if_initialized() != nullptr,
                      ho::initialized(ho::host_cell()) != nullptr));
    } else {
      auto made_host = ho::create();
      if (made_host) {
        describe(**made_host);
        made_host->reset();
        say("dropped");
      } else {
        say(std::format("err {}", ho::error_text(made_host.error())));
      }
    }
    all += g_log;
    g_log.clear();
    if (all.size() > (1u << 20)) {
      std::fwrite(all.data(), 1, all.size(), stdout);
      all.clear();
    }
  }
  std::fwrite(all.data(), 1, all.size(), stdout);
  return 0;
}
