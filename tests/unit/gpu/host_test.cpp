// host.rs's Host, create() and host() on stand-ins (gpu/host.h). The Rust has no tests for this section.
#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <string_view>
#include <vector>

#include "check.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_device.h"

using namespace larp;
namespace ho = larp::gpu::host;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

// Objects are numbers; the log of calls and releases.
std::vector<std::string> g_said;
uptr g_next = 0;
i32 g_fail_fence = -1;  // the fence call (0-3) that fails, or none
int g_fences = 0;
int g_creates = 0;
bool g_device_ok = true;

void* obj() { return reinterpret_cast<void*>(++g_next); }
std::string n(const void* o) { return std::to_string(reinterpret_cast<uptr>(o)); }

void stand_in() {
  g_said.clear();
  g_next = 0;
  g_fences = 0;
  g_creates = 0;
  ho::DeviceCalls d;
  d.release = [](void* o) { g_said.push_back("drop " + n(o)); };
  d.check_feature = [](ID3D12Device*, ho::Feature, ho::Features* io) -> i32 {
    io->wave_max = 32;
    return 0;
  };
  d.adapter_luid = [](ID3D12Device*) { return ho::Luid{}; };
  d.log = [](Level, std::string_view text) { g_said.push_back(std::string(text)); };
  ho::set_device_calls(d);
  ho::CreateCalls c;
  c.prepare_host = [] {};
  c.pix_load = [] {};
  c.pix_capturing = [] { return false; };
  c.pix_mark_attached = [] {};
  c.debug_on = [] { return false; };
  c.gbv_on = [] { return false; };
  c.dred_on = [] { return false; };
  c.debug_interface = [](ho::DebugInterface, void** out) -> i32 {
    *out = nullptr;
    return -1;
  };
  c.enable_debug_layer = [](void*) {};
  c.debug_cast = [](void*, u32, void** out) -> i32 {
    *out = nullptr;
    return -1;
  };
  c.set_gbv = [](void*, bool) {};
  c.set_gbv_flags = [](void*, u32) {};
  c.dred_breadcrumbs = [](void*, i32) {};
  c.dred_page_faults = [](void*, i32) {};
  c.streamline = [] { return false; };
  c.slfg_init = [] {};
  c.slfg_device_made = [](ID3D12Device*) -> void* { return nullptr; };
  c.build_name = []() -> std::string_view { return "dev"; };
  c.on_wine = [] { return true; };
  c.module_loaded = [](const wchar_t*) { return false; };
  c.host_device = []() -> std::expected<ID3D12Device*, ho::WinError> {
    ++g_creates;
    if (!g_device_ok) return std::unexpected(ho::error_from_hresult(static_cast<i32>(0x887A'0004u)));
    return static_cast<ID3D12Device*>(obj());
  };
  c.samplers_prime = [](ID3D12Device*) {};
  c.tdr_log = [] {};
  c.set_host_max_wave = [](u32) {};
  c.set_host_nvidia = [](ID3D12Device*) {};
  c.info_queue = [](ID3D12Device*, void** out) -> i32 {
    *out = obj();
    return 0;
  };
  c.create_queue = [](ID3D12Device*, i32, void** out) -> i32 {
    *out = obj();
    return 0;
  };
  c.create_fence = [](ID3D12Device*, u64, void** out) -> i32 {
    if (g_fences++ == g_fail_fence) {
      *out = nullptr;
      return static_cast<i32>(0x8007'000Eu);
    }
    *out = obj();
    return 0;
  };
  c.create_event = [](void** out) -> i32 {
    *out = reinterpret_cast<void*>(uptr{0x77});
    return 0;
  };
  c.rtv_size = [](ID3D12Device*) -> u32 { return 32; };
  c.factory4 = [](void** out) -> i32 {
    *out = obj();
    return 0;
  };
  c.adapter_by_luid = [](void*, ho::Luid, void** out) -> i32 {
    *out = obj();
    return 0;
  };
  c.pipeline_identity = [](void*, bool) -> ho::WindowsIdentity* { return nullptr; };
  c.set_windows_identity = [](ho::WindowsIdentity*) {};
  c.require_shader_caps = [](ID3D12Device* d) { g_said.push_back("caps " + n(d)); };
  c.require_ray_queries = [](ID3D12Device* d) { g_said.push_back("rays " + n(d)); };
  ho::set_create_calls(c);
}

std::vector<std::string> drops() {
  std::vector<std::string> out;
  for (const auto& s : g_said)
    if (s.starts_with("drop ")) out.push_back(s.substr(5));
  return out;
}

}  // namespace

TEST(gpu_host_create_makes_and_lets_go_in_field_order) {
  g_fail_fence = -1;
  g_device_ok = true;
  stand_in();
  auto made = ho::create();
  CK(made.has_value());
  ho::Host& h = **made;
  // device 1, queues 2-3, fences 4-5, copy queue 6, copy fence 7, tiles fence 8, factory 9 (let go), adapter 10.
  CK(drops() == std::vector<std::string>{"9"});
  CK(h.rtv_size == 32 && h.messages == nullptr && n(h.adapter) == "10" && n(h.tiles_fence) == "8");
  g_said.clear();
  made->reset();
  CK(drops() == std::vector<std::string>{"1", "2", "3", "4", "5", "6", "7", "8", "10"});
}

TEST(gpu_host_create_failure_lets_go_of_what_was_made_in_reverse) {
  g_fail_fence = 2;  // the copy queue's fence... the third fence: copy_fence
  g_device_ok = true;
  stand_in();
  auto made = ho::create();
  CK(!made.has_value());
  CK(made.error().code() == static_cast<i32>(0x8007'000Eu));
  // device 1, queues 2-3, fences 4-5, copy queue 6; the third fence fails.
  CK(drops() == std::vector<std::string>{"6", "5", "4", "3", "2", "1"});
  g_fail_fence = -1;
}

TEST(gpu_host_host_is_made_once_and_checked) {
  g_fail_fence = -1;
  g_device_ok = true;
  stand_in();
  { auto old = ho::detail::reset_host_cell(); }
  g_said.clear();
  CK(ho::host_if_initialized() == nullptr);
  ho::Host* h = ho::host();
  CK(h != nullptr && ho::host() == h && ho::host_if_initialized() == h && g_creates == 1);
  bool caps = false, rays = false;
  for (const auto& s : g_said) {
    caps = caps || s == "caps 1";
    rays = rays || s == "rays 1";
  }
  CK(caps && rays);
  { auto old = ho::detail::reset_host_cell(); }
}

TEST(gpu_host_host_without_device_says_once_and_stays_none) {
  g_fail_fence = -1;
  g_device_ok = false;
  stand_in();
  { auto old = ho::detail::reset_host_cell(); }
  g_said.clear();
  CK(ho::host() == nullptr && ho::host() == nullptr && g_creates == 1);
  int lines = 0;
  for (const auto& s : g_said)
    lines += s.starts_with("host device: no D3D12 device; command lists will not run error=") ? 1 : 0;
  CK(lines == 1);
  CK(ho::host_if_initialized() == nullptr);
  { auto old = ho::detail::reset_host_cell(); }
  g_device_ok = true;
}

// Upstream #5673: graphics-queue work on two threads never overlaps; other queues' work does not wait for the lock.
TEST(gpu_host_graphics_queue_lock_serializes_graphics_and_leaves_others) {
  std::mutex lock;
  std::atomic<int> inside{0};
  std::atomic<int> overlap{0};
  std::atomic<int> ready{0};
  const auto graphics = [&] {
    ready.fetch_add(1);
    while (ready.load() < 2) std::this_thread::yield();
    for (int i = 0; i < 2000; ++i) {
      ho::detail::with_graphics_lock_for(lock, true, [&] {
        if (inside.fetch_add(1, std::memory_order_acq_rel) != 0) overlap.fetch_add(1, std::memory_order_relaxed);
        std::this_thread::yield();
        inside.fetch_sub(1, std::memory_order_acq_rel);
      });
    }
  };
  std::thread a(graphics);
  std::thread b(graphics);
  a.join();
  b.join();
  CHECK(overlap.load() == 0);
  // Held, the compute queue's work still runs; the graphics answer is returned.
  const std::lock_guard<std::mutex> held(lock);
  int compute = 0;
  for (int i = 0; i < 2000; ++i) ho::detail::with_graphics_lock_for(lock, false, [&] { ++compute; });
  CHECK(compute == 2000);
  // Still held after the compute calls. Asked from another thread: try_lock on a std::mutex this thread owns is
  // undefined.
  bool taken_elsewhere = true;
  std::thread([&] {
    taken_elsewhere = lock.try_lock();
    if (taken_elsewhere) lock.unlock();
  }).join();
  CHECK(!taken_elsewhere);
  // Not a made host's queue: no lock.
  CHECK(!ho::is_graphics_queue(nullptr));
}

TEST(gpu_host_graphics_queue_lock_returns_what_the_call_does) {
  std::mutex lock;
  CHECK(ho::detail::with_graphics_lock_for(lock, true, [] { return 7; }) == 7);
  CHECK(ho::detail::with_graphics_lock_for(lock, false, [] { return 8; }) == 8);
  CHECK(lock.try_lock());
  lock.unlock();
}
