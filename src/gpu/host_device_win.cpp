// host_device.h's calls to Windows: the windows crate's error texts (FormatMessageW, the thread's error info,
// RoOriginateErrorW) and the real D3D12/DXGI calls of DeviceCalls.
#include "larp/gpu/host_device.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <oaidl.h>
#include <restrictederrorinfo.h>

#include <atomic>

#include "larp/gpu/allocators.h"
#include "larp/gpu/mfg.h"

namespace larp::gpu::host {

namespace {

// A BSTR's text, made as from_utf16_lossy(wide_trim_end(..)) does.
std::string bstr_text(BSTR text) {
  if (text == nullptr) return {};
  return utf16_lossy_trimmed(std::span<const u16>(reinterpret_cast<const u16*>(text), SysStringLen(text)));
}

// error_info::message: the restricted details, else their fallback (each taken whole, trimmed at the end), else
// IErrorInfo's description.
std::string info_message(IErrorInfo* info) {
  BSTR message = nullptr;
  IRestrictedErrorInfo* restricted = nullptr;
  if (SUCCEEDED(info->QueryInterface(__uuidof(IRestrictedErrorInfo), reinterpret_cast<void**>(&restricted))) &&
      restricted != nullptr) {
    BSTR fallback = nullptr, sid = nullptr;
    HRESULT code = 0;
    (void)restricted->GetErrorDetails(&fallback, &code, &message, &sid);
    if (SysStringLen(message) == 0) {
      SysFreeString(message);
      message = fallback;
    } else {
      SysFreeString(fallback);
    }
    SysFreeString(sid);
    restricted->Release();
  }
  if (SysStringLen(message) == 0) {
    SysFreeString(message);
    message = nullptr;
    (void)info->GetDescription(&message);
  }
  std::string text = bstr_text(message);
  SysFreeString(message);
  return text;
}

using RoOriginate = BOOL(WINAPI*)(HRESULT, UINT, PCWSTR);

void originate(i32 code, std::string_view message) {
  static const RoOriginate ro = [] {
    const HMODULE combase = LoadLibraryExW(L"combase.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    return combase == nullptr ? RoOriginate{nullptr}
                              : reinterpret_cast<RoOriginate>(reinterpret_cast<void*>(GetProcAddress(combase, "RoOriginateErrorW")));
  }();
  if (ro == nullptr) return;
  std::wstring wide;
  const int n = MultiByteToWideChar(CP_UTF8, 0, message.data(), static_cast<int>(message.size()), nullptr, 0);
  wide.resize(static_cast<usize>(n));
  MultiByteToWideChar(CP_UTF8, 0, message.data(), static_cast<int>(message.size()), wide.data(), n);
  (void)ro(code, static_cast<UINT>(wide.size()), wide.data());
}

// dxgi.dll's and d3d12.dll's entries, from System32 (the host's, as the other host calls take them).
template <class F>
F system_entry(const wchar_t* dll, const char* name) {
  const HMODULE module = LoadLibraryExW(dll, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  return module == nullptr ? nullptr : reinterpret_cast<F>(reinterpret_cast<void*>(GetProcAddress(module, name)));
}

void* real_factory6() {
  using Create = HRESULT(WINAPI*)(UINT, REFIID, void**);
  static const Create create = system_entry<Create>(L"dxgi.dll", "CreateDXGIFactory2");
  IDXGIFactory6* factory = nullptr;
  const HRESULT hr = create == nullptr ? HRESULT_FROM_WIN32(ERROR_PROC_NOT_FOUND)
                                       : create(0, __uuidof(IDXGIFactory6), reinterpret_cast<void**>(&factory));
  if (FAILED(hr)) {
    (void)error_from_thread(hr);
    return nullptr;
  }
  return factory;
}

void* real_enum_adapter(void* factory, u32 idx, i32 preference) {
  IDXGIAdapter1* adapter = nullptr;
  const HRESULT hr = static_cast<IDXGIFactory6*>(factory)->EnumAdapterByGpuPreference(
      idx, static_cast<DXGI_GPU_PREFERENCE>(preference), __uuidof(IDXGIAdapter1), reinterpret_cast<void**>(&adapter));
  if (FAILED(hr)) {
    (void)error_from_thread(hr);
    return nullptr;
  }
  return adapter;
}

bool real_adapter_desc(void* adapter, AdapterInfo* out) {
  DXGI_ADAPTER_DESC1 d{};
  const HRESULT hr = static_cast<IDXGIAdapter1*>(adapter)->GetDesc1(&d);
  if (FAILED(hr)) {
    (void)error_from_thread(hr);
    return false;
  }
  for (usize i = 0; i < out->description.size(); ++i) out->description[i] = static_cast<u16>(d.Description[i]);
  out->vendor = d.VendorId;
  out->dedicated = d.DedicatedVideoMemory;
  out->luid = Luid{d.AdapterLuid.LowPart, d.AdapterLuid.HighPart};
  out->flags = d.Flags;
  return true;
}

i32 real_create_device(void* adapter, u32 level, ID3D12Device** device) {
  static const PFN_D3D12_CREATE_DEVICE create = system_entry<PFN_D3D12_CREATE_DEVICE>(L"d3d12.dll", "D3D12CreateDevice");
  if (create == nullptr) return HRESULT_FROM_WIN32(ERROR_PROC_NOT_FOUND);
  return create(static_cast<IUnknown*>(adapter), static_cast<D3D_FEATURE_LEVEL>(level), __uuidof(ID3D12Device),
                reinterpret_cast<void**>(device));
}

i32 real_check_feature(ID3D12Device* device, Feature feature, Features* io) {
  switch (feature) {
    case Feature::Options1: {
      D3D12_FEATURE_DATA_D3D12_OPTIONS1 o{};
      const HRESULT hr = device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &o, sizeof o);
      io->wave_min = o.WaveLaneCountMin;
      io->wave_max = o.WaveLaneCountMax;
      return hr;
    }
    case Feature::Options2: {
      D3D12_FEATURE_DATA_D3D12_OPTIONS2 o{};
      const HRESULT hr = device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS2, &o, sizeof o);
      io->depth_bounds = o.DepthBoundsTestSupported != FALSE;
      return hr;
    }
    case Feature::Options3: {
      D3D12_FEATURE_DATA_D3D12_OPTIONS3 o{};
      const HRESULT hr = device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS3, &o, sizeof o);
      io->barycentrics = o.BarycentricsSupported != FALSE;
      return hr;
    }
    case Feature::Options7: {
      D3D12_FEATURE_DATA_D3D12_OPTIONS7 o{};
      const HRESULT hr = device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7, &o, sizeof o);
      io->mesh_tier = static_cast<i32>(o.MeshShaderTier);
      return hr;
    }
    case Feature::ShaderModel: {
      D3D12_FEATURE_DATA_SHADER_MODEL o{static_cast<D3D_SHADER_MODEL>(io->shader_model)};
      const HRESULT hr = device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &o, sizeof o);
      io->shader_model = static_cast<i32>(o.HighestShaderModel);
      return hr;
    }
    case Feature::Options5: {
      D3D12_FEATURE_DATA_D3D12_OPTIONS5 o{};
      const HRESULT hr = device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &o, sizeof o);
      io->raytracing_tier = static_cast<i32>(o.RaytracingTier);
      return hr;
    }
    case Feature::Options12: {
      D3D12_FEATURE_DATA_D3D12_OPTIONS12 o{};
      const HRESULT hr = device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, &o, sizeof o);
      io->enhanced_barriers = o.EnhancedBarriersSupported != FALSE;
      io->relaxed_casting = o.RelaxedFormatCastingSupported != FALSE;
      return hr;
    }
  }
  return E_INVALIDARG;
}

i32 real_device10(ID3D12Device* device, ID3D12Device10** out) {
  return device->QueryInterface(__uuidof(ID3D12Device10), reinterpret_cast<void**>(out));
}

i32 real_closed_list(ID3D12Device* device, void** list) {
  auto made = allocators::closed_list(allocators::kDirect, device);
  if (!made) return made.error();
  *list = *made;
  return S_OK;
}

i32 real_list7(void* list) {
  ID3D12GraphicsCommandList7* l7 = nullptr;
  const HRESULT hr = static_cast<ID3D12GraphicsCommandList*>(list)->QueryInterface(
      __uuidof(ID3D12GraphicsCommandList7), reinterpret_cast<void**>(&l7));
  if (l7 != nullptr) l7->Release();
  return hr;
}

Luid real_adapter_luid(ID3D12Device* device) {
  const LUID l = device->GetAdapterLuid();
  return Luid{l.LowPart, l.HighPart};
}

void real_release(void* object) { static_cast<IUnknown*>(object)->Release(); }

void real_set_device_adapter(Luid luid) { mfg::set_device_adapter(luid.low, luid.high); }

i32 real_removed_reason(ID3D12Device* device) { return device->GetDeviceRemovedReason(); }

}  // namespace

WinError error_from_thread(i32 code) {
  WinError e = error_from_hresult(code);
  IErrorInfo* info = nullptr;
  if (GetErrorInfo(0, &info) == S_OK && info != nullptr) {
    e.info = info_message(info);
    info->Release();
  }
  return e;
}

WinError error_new(i32 code, std::string_view message) {
  if (message.empty()) return error_from_hresult(code);
  originate(code, message);
  return error_from_thread(code);
}

namespace {
std::atomic<u16> g_message_language{0};
std::atomic<std::string (*)(i32)> g_message_missing{nullptr};
}  // namespace

void set_system_message_language(u16 langid, std::string (*missing)(i32)) noexcept {
  g_message_missing.store(missing, std::memory_order_relaxed);
  g_message_language.store(langid, std::memory_order_release);
}

std::string system_message(i32 code) {
  const DWORD language = g_message_language.load(std::memory_order_acquire);
  DWORD flags = FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS;
  u32 id = static_cast<u32>(code);
  HMODULE module = nullptr;
  if ((id & 0x1000'0000u) == 0x1000'0000u) {
    id ^= 0x1000'0000u;
    flags |= FORMAT_MESSAGE_FROM_HMODULE;
    module = LoadLibraryExA("ntdll.dll", nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
  }
  wchar_t* text = nullptr;
  const DWORD size = FormatMessageW(flags, module, id, language, reinterpret_cast<wchar_t*>(&text), 0, nullptr);
  // ERROR_MR_MID_NOT_FOUND: the code has no text in any language. Anything else, with a language asked for, is
  // that language's text not being there (ERROR_RESOURCE_LANG_NOT_FOUND, or no .mui file for it).
  const DWORD why = size == 0 ? GetLastError() : ERROR_SUCCESS;
  std::string message;
  if (text != nullptr && size > 0) message = utf16_lossy_trimmed(std::span<const u16>(reinterpret_cast<const u16*>(text), size));
  if (text != nullptr) HeapFree(GetProcessHeap(), 0, text);
  if (size == 0 && language != 0 && why != ERROR_MR_MID_NOT_FOUND) {
    if (auto* const missing = g_message_missing.load(std::memory_order_relaxed); missing != nullptr) return missing(code);
  }
  return message;
}

DeviceCalls real_device_calls() noexcept {
  DeviceCalls c;
  c.factory6 = real_factory6;
  c.enum_adapter = real_enum_adapter;
  c.adapter_desc = real_adapter_desc;
  c.create_device = real_create_device;
  c.check_feature = real_check_feature;
  c.device10 = real_device10;
  c.closed_list = real_closed_list;
  c.list7 = real_list7;
  c.adapter_luid = real_adapter_luid;
  c.release = real_release;
  c.set_device_adapter = real_set_device_adapter;
  c.removed_reason = real_removed_reason;
  return c;
}

}  // namespace larp::gpu::host
