// Port of larp-loader vehicle_notch.rs: see vehicle_notch.h.
#include "larp/loader/vehicle_notch.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <span>

#include "larp/core/log.h"
#include "larp/loader/detour.h"

namespace larp::vehicle_notch {
namespace {

// The title functions the PS5 block calls, as the Xbox build has them.
constexpr usize kPlayerVehicle = 0x4dd'7540;
constexpr usize kControlMode = 0x74'f3b0;
constexpr usize kProfileChooser = 0xd1'bc90;
constexpr usize kProducerGate = 0xd1'bab0;
constexpr usize kSourceFind = 0xd1'b0b0;
constexpr usize kSourceGet = 0xd1'b010;
constexpr usize kComponent12 = 0x4ec'2d10;
constexpr usize kComponent17 = 0x4e2'4670;

// The notch source's name, and the type its object answers to.
constexpr u32 kNotchSource = 1'937'662'562;
constexpr u32 kSourceType = 3'185'043'843;

using Producer = u8(__stdcall*)(uptr, uptr);
using Lookup = uptr(__stdcall*)(u32);
using Mode = u32(__stdcall*)(uptr);
using Chooser = u64(__stdcall*)(uptr, u32*, u32*, u8);
using Gate = u8(__stdcall*)(u32, u64, u8);
using Find = u64(__stdcall*)(uptr, std::array<u8, 4>*, u32);
using Get = u64(__stdcall*)(uptr, std::array<uptr, 2>*, const std::array<u8, 4>*);
using IsType = u8(__stdcall*)(uptr, u32);
using SetKey = void(__stdcall*)(uptr, u32);

std::atomic<uptr> g_base{0};
std::atomic<bool> g_log{false};
// Whether a PlayStation pad is active (or forced on); when not, the Xbox producer's output is left as it is.
std::atomic<bool> g_active{false};
// The PS5's recorded throttle (its global 0xA97B390), as f32 bits; -1 at start.
std::atomic<u32> g_recorded{0xbf80'0000};
std::atomic<uptr> g_pad{0};
// The last decision logged, to log changes only.
std::atomic<u32> g_last{~u32{0}};

void log(Level level, std::string_view text) { log_text(level, "larp_loader::vehicle_notch", text); }

template <class F>
F at(usize offset) {
  return std::bit_cast<F>(g_base.load(std::memory_order_relaxed) + offset);
}

template <class T>
T read(uptr address) {
  T v;
  std::memcpy(&v, reinterpret_cast<const void*>(address), sizeof v);
  return v;
}

// The right trigger, 0..1 after the pad's dead zone, or -1 (the PS5's value when it cannot read the control)
// without a pad. The pad object lives as long as the pad, which outlives play; +0x48/+0x4c hold the triggers.
f32 throttle() {
  const uptr pad = g_pad.load(std::memory_order_relaxed);
  if (pad == 0) return -1.0f;
  const f32 v = read<f32>(pad + 0x4c);
  return std::isfinite(v) ? std::clamp(v, -1.0f, 1.0f) : -1.0f;
}

// The PS5 block for source 1937662562, run after the Xbox producer with what the title passes its producer. The
// reads follow the producer's own; the calls are the title functions it and the PS5 block call, on the title's
// thread, with the arguments they are given there.
void notch(uptr owner, uptr player) {
  if (owner == 0 || player == 0) return;
  const u32 player_id = read<u32>(player + 156);
  const uptr holder = at<Lookup>(kPlayerVehicle)(player_id);
  if (holder == 0 || (read<u8>(holder + 16) & 0x20) == 0) return;
  const uptr vehicle = read<uptr>(holder + 2200);
  if (vehicle == 0) return;
  const u8 vehicle_class = read<u8>(vehicle + 250);
  if (vehicle_class == 8) return;
  const u32 vehicle_id = read<u32>(vehicle + 156);
  const u32 mode = at<Mode>(kControlMode)(player);
  const bool simple = (mode & ~u32{2}) == 0 || mode == 3;
  u32 key = 0, other = 0;
  at<Chooser>(kProfileChooser)(vehicle, &key, &other, simple ? 1 : 0);
  const bool gate = at<Gate>(kProducerGate)(player_id, vehicle_id, vehicle_class) != 0;
  const uptr c12 = at<Lookup>(kComponent12)(vehicle_id);
  const bool flagged = c12 == 0 || read<u8>(c12 + 0x14d) != 0;
  const uptr c17 = at<Lookup>(kComponent17)(vehicle_id);
  const bool geared = c17 != 0 && read<u16>(c17 + 0x5d0) != 0xffff && read<u16>(c17 + 0x5d8) != 0xffff;
  const f32 now = throttle();
  f32 recorded = std::bit_cast<f32>(g_recorded.load(std::memory_order_relaxed));
  const bool apply = detail::decide(vehicle_class, gate && flagged, geared, now, recorded);
  g_recorded.store(std::bit_cast<u32>(recorded), std::memory_order_relaxed);

  const uptr registry = owner + 704;
  std::array<u8, 4> handle{};
  at<Find>(kSourceFind)(registry, &handle, kNotchSource);
  if (handle[2] == 0 || (handle[0] | handle[1] << 8) == 0) return;
  const std::array<u8, 4> key_handle{handle[0], handle[1], handle[2], 0};
  std::array<uptr, 2> got{};
  at<Get>(kSourceGet)(registry, &got, &key_handle);
  const auto [refs, source] = got;
  if (source == 0) return;
  const auto* table = read<const uptr*>(source);
  const std::atomic_ref<i32> busy(*reinterpret_cast<i32*>(owner + 744));
  const std::atomic_ref<i32> ref_count(*reinterpret_cast<i32*>(refs));
  if (std::bit_cast<IsType>(table[0])(source, kSourceType) != 0) {
    busy.fetch_add(1, std::memory_order_seq_cst);
    ref_count.fetch_sub(1, std::memory_order_seq_cst);
    if (apply) {
      std::bit_cast<SetKey>(table[10])(source, key);
    } else {
      *reinterpret_cast<u8*>(source + 24) = 0;
    }
    busy.fetch_sub(1, std::memory_order_seq_cst);
  } else {
    ref_count.fetch_sub(1, std::memory_order_seq_cst);
  }

  if (g_log.load(std::memory_order_relaxed)) {
    const u32 state = u32{vehicle_class} | u32{gate} << 8 | u32{flagged} << 9 | u32{geared} << 10 |
                      u32{apply} << 11 | (key & 0xfff) << 12;
    if (g_last.exchange(state, std::memory_order_relaxed) != state) {
      log(Level::Info, std::format("R2 notch (PS5 vehicle block) class={} gate={} flagged={} geared={} throttle={} "
                                   "recorded={} apply={} key={:#010x}",
                                   vehicle_class, gate, flagged, geared, now, recorded, apply, key));
    }
  }
}

u8 __stdcall producer(uptr owner, uptr player) {
  const u8 result = at<Producer>(kProducer)(owner, player);
  if (g_active.load(std::memory_order_relaxed)) notch(owner, player);
  return result;
}

}  // namespace

namespace detail {
bool decide(u8 vehicle_class, bool gated, bool geared, f32 throttle, f32& recorded) noexcept {
  if (!gated) return false;
  if (vehicle_class >= 9 && vehicle_class <= 11) return true;
  if (geared) {
    recorded = throttle;
    return true;
  }
  // As compared there: off unless recorded+0.1 > throttle > recorded-0.1.
  if (recorded + 0.1f > throttle && throttle > recorded - 0.1f) return true;
  recorded = -1.0f;
  return false;
}
}  // namespace detail

void set_active(bool on) noexcept { g_active.store(on, std::memory_order_relaxed); }
void set_pad(uptr pad) noexcept { g_pad.store(pad, std::memory_order_relaxed); }

void install(uptr base, usize size, bool log_on, bool active) noexcept {
  if (kCallSite + 5 > size) return;
  // Publish base/flags before patching the call site so `producer` never observes `g_base == 0`.
  g_base.store(base, std::memory_order_relaxed);
  g_log.store(log_on, std::memory_order_relaxed);
  g_active.store(active, std::memory_order_release);
  // call_site checks kExpectedCall, the rel32 reach, restores page protections and flushes the instruction cache.
  if (const detour::Res<> r = detour::call_site(base + kCallSite, std::span<const u8, 5>(kExpectedCall),
                                                reinterpret_cast<uptr>(&producer));
      !r) {
    g_active.store(false, std::memory_order_relaxed);
    if (r.error().code == detour::Errc::OtherCode) {
      log(Level::Warn, "R2 notch: not installed, the call is not the expected one (another build?)");
    } else {
      log(Level::Warn, std::format("R2 notch: not installed (error {} at {:#x})", static_cast<int>(r.error().code),
                                   r.error().at));
    }
    return;
  }
  if (active) {
    log(Level::Info, "R2 notch: the PS5 vehicle block runs after the title's vehicle trigger producer");
  } else {
    log(Level::Debug, "R2 notch: hook placed in standby until a PlayStation pad connects");
  }
}

}  // namespace larp::vehicle_notch
