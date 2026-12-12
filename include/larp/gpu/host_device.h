// host.rs's host device: the windows crate's errors as they say themselves, the choice of the adapter
// (create_host_device), what the device must have (enhanced_barriers) and the features asked of it
// (barycentrics_supported, mesh_shaders_supported, Host's mesh_shaders, format_casting, device10, depth_bounds).
// Every D3D12/DXGI call goes through `DeviceCalls` (host_device_win.cpp fills the real ones), so that the decisions
// run on stand-ins in tests and the refdiff. Host's own answers are asked once per process in the Rust (OnceLocks);
// these `_of` forms ask every time: the Host (gpu-host-5b) keeps their first answer.
#pragma once

#include <array>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "larp/core/base.h"
#include "larp/core/log.h"

struct ID3D12Device;
struct ID3D12Device10;

namespace larp::gpu::host {

// ---- the windows crate's Error (windows-result 0.4.1) ----

// Error::empty's stored code (b"S_OK" as an i32); code() reads it as 0.
inline constexpr i32 kEmptyError = 0x535F'4F4B;
// windows::core::Error: an HRESULT (kEmptyError for 0) and, where the thread had error info when it was made,
// that info's message (UTF-16 made UTF-8 as from_utf16_lossy does, trailing space and \t..\r trimmed).
struct WinError {
  i32 stored = kEmptyError;
  std::optional<std::string> info;
  // Error::code.
  [[nodiscard]] constexpr i32 code() const noexcept { return stored == kEmptyError ? 0 : stored; }
};
// Error::empty.
[[nodiscard]] WinError error_empty() noexcept;
// Error::from_hresult: no error info.
[[nodiscard]] WinError error_from_hresult(i32 code) noexcept;
// From<HRESULT> (what `?` and HRESULT::ok make): takes the thread's error info (GetErrorInfo), if any.
[[nodiscard]] WinError error_from_thread(i32 code);
// Error::new: an empty message is from_hresult; else the message is originated (RoOriginateErrorW) and the
// error made as From<HRESULT> takes it back.
[[nodiscard]] WinError error_new(i32 code, std::string_view message);
// HRESULT's Display: {:#010X}.
[[nodiscard]] std::string hresult_text(i32 code);
// HRESULT::message: the system's text for the code (ntdll's for one with bit 28 set), trimmed; empty if none.
[[nodiscard]] std::string system_message(i32 code);
// The language system_message asks Windows for. 0, the default, lets Windows choose: the player's own language,
// as the Rust's HRESULT::message does. The refdiff sets US English, the language its goldens were recorded in, so
// that they hold on any display language. Where Windows has no text in that language (a non-English install
// without the English language pack), `missing` is asked for the code instead, if it is set.
void set_system_message_language(u16 langid, std::string (*missing)(i32) = nullptr) noexcept;
// Error's Display: "message (0x........)", or the code alone where the message is empty.
[[nodiscard]] std::string error_text(const WinError& e);
// String::from_utf16_lossy of `wide` with strings::wide_trim_end's trim (space and \t..\r).
[[nodiscard]] std::string utf16_lossy_trimmed(std::span<const u16> wide);
[[nodiscard]] std::string utf16_lossy(std::span<const u16> wide);

// ---- the calls to D3D12 and DXGI ----

struct Luid {
  u32 low = 0;
  i32 high = 0;
};
// What of DXGI_ADAPTER_DESC1 the choice reads.
struct AdapterInfo {
  std::array<u16, 128> description{};
  u32 vendor = 0;
  u64 dedicated = 0;
  Luid luid;
  u32 flags = 0;
};
// CheckFeatureSupport's features (D3D12_FEATURE values).
enum class Feature : u32 { ShaderModel = 7, Options1 = 8, Options2 = 18, Options3 = 21, Options5 = 27, Options7 = 32, Options12 = 41 };
// The fields read of each feature's data; `shader_model` is also what the query asks (in).
struct Features {
  u32 wave_min = 0, wave_max = 0;      // Options1
  bool depth_bounds = false;           // Options2
  bool barycentrics = false;           // Options3
  i32 mesh_tier = 0;                   // Options7
  i32 shader_model = 0;                // ShaderModel
  bool enhanced_barriers = false;      // Options12
  bool relaxed_casting = false;        // Options12
  i32 raytracing_tier = 0;             // Options5
};
inline constexpr i32 kShaderModel66 = 0x66;
inline constexpr i32 kMeshTierNone = 0;
inline constexpr i32 kDxgiErrorUnsupported = static_cast<i32>(0x887A'0004u);
inline constexpr u32 kAdapterSoftware = 2;
inline constexpr i32 kHighPerformance = 2;
inline constexpr u32 kFeatureLevel12 = 0xc000;

// Objects are opaque pointers holding one reference each, given back by `release`. HRESULTs are i32 (< 0: failed);
// a failed call that the windows crate turns into an Error takes the thread's error info as it does.
struct DeviceCalls {
  // CreateDXGIFactory2::<IDXGIFactory6>: null where it fails.
  void* (*factory6)() = nullptr;
  // EnumAdapterByGpuPreference::<IDXGIAdapter1>(idx, preference): null where it fails (past the last).
  void* (*enum_adapter)(void* factory, u32 idx, i32 preference) = nullptr;
  // GetDesc1: false where it fails.
  bool (*adapter_desc)(void* adapter, AdapterInfo* out) = nullptr;
  // D3D12CreateDevice(adapter or null: the default, level): its HRESULT; `*device` the device made, if any.
  i32 (*create_device)(void* adapter, u32 level, ID3D12Device** device) = nullptr;
  // CheckFeatureSupport(feature) into `io`.
  i32 (*check_feature)(ID3D12Device* device, Feature feature, Features* io) = nullptr;
  // cast::<ID3D12Device10>.
  i32 (*device10)(ID3D12Device* device, ID3D12Device10** out) = nullptr;
  // allocators::closed_list(DIRECT, device) (the list in `*list`), then its cast::<ID3D12GraphicsCommandList7>.
  i32 (*closed_list)(ID3D12Device* device, void** list) = nullptr;
  i32 (*list7)(void* list) = nullptr;
  // GetAdapterLuid.
  Luid (*adapter_luid)(ID3D12Device* device) = nullptr;
  // Release of any object above.
  void (*release)(void* object) = nullptr;
  // mfg::set_device_adapter.
  void (*set_device_adapter)(Luid luid) = nullptr;
  // GetDeviceRemovedReason: S_OK while the device is there.
  i32 (*removed_reason)(ID3D12Device* device) = nullptr;
  // The log: `text` is the message, then " name=value" per field (unset: log_text, module larp_gpu::host).
  void (*log)(Level level, std::string_view text) = nullptr;
};
// The calls in use (unset entries: the real ones on Windows).
[[nodiscard]] const DeviceCalls& device_calls() noexcept;
// Sets the calls (tests, refdiff); set entries replace the real ones.
void set_device_calls(const DeviceCalls& calls) noexcept;
// The real calls (host_device_win.cpp).
[[nodiscard]] DeviceCalls real_device_calls() noexcept;

// ---- the device ----

// Selects the first high-performance hardware adapter whose device has enhanced barriers; else the default
// adapter's device, the last adapter's error winning over the fallback's. The device is the caller's reference.
[[nodiscard]] std::expected<ID3D12Device*, WinError> create_host_device();
// What the host device must have for the layer's barriers; the error names the missing one.
[[nodiscard]] std::expected<void, WinError> enhanced_barriers(ID3D12Device* device);
// D3D12_OPTIONS3.BarycentricsSupported (none: the query failed).
[[nodiscard]] std::optional<bool> barycentrics_supported(ID3D12Device* device);
// Mesh shaders at SM 6.6 (none: a required query failed).
[[nodiscard]] std::optional<bool> mesh_shaders_supported(ID3D12Device* device);
// Host::mesh_shaders' answer, said.
[[nodiscard]] bool mesh_shaders_of(ID3D12Device* device);
// Host::format_casting's: the device as ID3D12Device10 where it reports relaxed casting (the caller's reference),
// whether it does, and whether the device has that interface.
struct Casting {
  ID3D12Device10* device = nullptr;
  bool relaxed = false;
  bool device10 = false;
};
[[nodiscard]] Casting format_casting_of(ID3D12Device* device);
// Host::device10's (the caller's reference; null: none).
[[nodiscard]] ID3D12Device10* device10_of(ID3D12Device* device);
// Host::depth_bounds' answer, said.
[[nodiscard]] bool depth_bounds_of(ID3D12Device* device);

}  // namespace larp::gpu::host
