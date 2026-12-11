// XSystem (port of larp-hle modules/xsystem.rs); see the header.
#include "larp/hle/modules/xsystem.h"

#include <cstring>
#include <optional>
#include <string_view>

#include "larp/core/log.h"
#include "larp/hle/host.h"

namespace larp::hle::xsystem {

namespace {

using xgameruntime::Object;

// 38 characters (39 bytes with the NUL).
constexpr std::string_view kConsoleId = "00000000000000000000000000000000000001";
static_assert(kConsoleId.size() == 38);
// The retail sandbox.
constexpr std::string_view kSandbox = "RETAIL";
// Base64 of 32 bytes: 44 characters (45 bytes with the NUL).
constexpr std::string_view kDeviceId = "VkljdG9yeSBvZmZsaW5lIGRldmljZSBpZGVudGl0eSE=";
static_assert(kDeviceId.size() == 44);

Hresult console_id(const Object*, usize size, u8* buffer, usize* used) {
  return xgameruntime::put_string(kConsoleId, size, buffer, used);
}
Hresult sandbox_id(const Object*, usize size, u8* buffer, usize* used) {
  return xgameruntime::put_string(kSandbox, size, buffer, used);
}
// The device id this title sees (titles see different ones).
Hresult device_id(const Object*, usize size, u8* buffer, usize* used) {
  return xgameruntime::put_string(kDeviceId, size, buffer, used);
}

constexpr Version kOs{10, 0, 22000, 0};

void fixed_text(u8 (&out)[64], std::string_view s) noexcept {
  std::memset(out, 0, sizeof out);
  const usize n = s.size() < sizeof out - 1 ? s.size() : sizeof out - 1;
  std::memcpy(out, s.data(), n);
}

// A struct this large comes back through the caller's buffer, whose address
// is also the return value.
AnalyticsInfo* analytics_info(const Object*, AnalyticsInfo* out) {
  // No buffer: nothing to fill, and the caller is told so (upstream #5635).
  if (out == nullptr) return nullptr;
  AnalyticsInfo info{};
  info.os = kOs;
  info.hosting_os = kOs;
  fixed_text(info.family, "Xbox");
  fixed_text(info.form, gpu::console::name(gpu::console::current()));
  std::memcpy(out, &info, sizeof info);
  return out;
}

const xgameruntime::Methods<6> kVtable{{
    LARP_HLE_MISSING(0),
    LARP_HLE_SLOT(xgameruntime::add_ref),
    LARP_HLE_SLOT(xgameruntime::add_ref),
    LARP_HLE_SLOT(console_id),  // 0x18, by the older table; titles seen do not call it
    LARP_HLE_SLOT(sandbox_id),  // 0x20
    LARP_HLE_SLOT(device_id),   // 0x28
}};

const xgameruntime::Methods<4> kAnalyticsVtable{{
    LARP_HLE_MISSING(0),
    LARP_HLE_SLOT(xgameruntime::add_ref),
    LARP_HLE_SLOT(xgameruntime::add_ref),
    LARP_HLE_SLOT(analytics_info),  // 0x18
}};

// ---- device type ----

constexpr uptr kLocalMachine = 0xffff'ffff'8000'0002ull;
constexpr std::string_view kKey = R"(Software\Microsoft\Windows NT\CurrentVersion\OEM)";
constexpr std::string_view kValue = "ConsoleMode";
constexpr u32 kSuccess = 0;
constexpr u32 kFileNotFound = 2;
constexpr u32 kInvalidParameter = 87;
constexpr u32 kMoreData = 234;
constexpr u32 kDword = 4;

// Stands for the key; never a host handle value.
const char kOem[] = "larp.xsystem.oem";
void* oem() noexcept { return const_cast<char*>(kOem); }

constexpr wchar_t ascii_lower(wchar_t c) noexcept {
  return c >= L'A' && c <= L'Z' ? static_cast<wchar_t>(c - L'A' + L'a') : c;
}

// `text` equals `expected` (ASCII), ignoring ASCII case.
bool is(const wchar_t* text, std::string_view expected) noexcept {
  if (text == nullptr) return false;
  for (const char e : expected) {
    const wchar_t c = *text++;
    if (c == 0 || ascii_lower(c) != ascii_lower(static_cast<wchar_t>(static_cast<unsigned char>(e)))) return false;
  }
  return *text == 0;
}

// Opens our key for its path; the key has no subkeys. No value: not ours,
// ask the host.
std::optional<u32> open(void* root, const wchar_t* sub, void** out) noexcept {
  if (root == oem()) return kFileNotFound;
  if (reinterpret_cast<uptr>(root) == kLocalMachine && is(sub, kKey) && out != nullptr) {
    *out = oem();
    return kSuccess;
  }
  return std::nullopt;
}

}  // namespace

const xgameruntime::Object object{kVtable.slots, "system"};
const xgameruntime::Object analytics_object{kAnalyticsVtable.slots, "analytics"};

std::span<const xgameruntime::Interface> interfaces() noexcept {
  static const xgameruntime::Interface kInterfaces[] = {
      {kProvider, kIid, &object},
      {kProvider, kIid2026, &object},
      {kAnalytics, kAnalytics, &analytics_object},
  };
  return kInterfaces;
}

u32 console_mode(gpu::console::Console console) noexcept {
  return console == gpu::console::Console::SeriesX ? 0x64u : 0x60u;
}

u32 RegOpenKeyW(void* root, const wchar_t* sub, void** out) {
  if (const auto ours = open(root, sub, out)) return *ours;
  return LARP_HLE_HOST("advapi32.dll", "RegOpenKeyW", u32(void*, const wchar_t*, void**))(root, sub, out);
}

u32 RegOpenKeyExW(void* root, const wchar_t* sub, u32 options, u32 access, void** out) {
  if (const auto ours = open(root, sub, out)) return *ours;
  return LARP_HLE_HOST("advapi32.dll", "RegOpenKeyExW", u32(void*, const wchar_t*, u32, u32, void**))(
      root, sub, options, access, out);
}

u32 RegQueryValueExW(void* key, const wchar_t* name, u32* reserved, u32* kind, u8* data, u32* size) {
  if (key != oem()) {
    return LARP_HLE_HOST("advapi32.dll", "RegQueryValueExW", u32(void*, const wchar_t*, u32*, u32*, u8*, u32*))(
        key, name, reserved, kind, data, size);
  }
  // The reserved argument must be null, as Windows has it (upstream #5712).
  if (reserved != nullptr) return kInvalidParameter;
  if (!is(name, kValue)) return kFileNotFound;
  if (data != nullptr && size == nullptr) return kInvalidParameter;
  if (kind != nullptr) *kind = kDword;
  if (size == nullptr) return kSuccess;
  const u32 room = *size;
  *size = 4;
  if (data == nullptr) return kSuccess;
  if (room < 4) return kMoreData;
  const u32 mode = console_mode(gpu::console::current());
  std::memcpy(data, &mode, sizeof mode);
  LARP_LOG(Debug, "hle", "device type: read", log_arg("console", gpu::console::name(gpu::console::current())));
  return kSuccess;
}

u32 RegCloseKey(void* key) {
  if (key == oem()) return kSuccess;
  return LARP_HLE_HOST("advapi32.dll", "RegCloseKey", u32(void*))(key);
}

HleModule module() {
  static constexpr std::string_view kDlls[] = {"advapi32.dll", "api-ms-win-core-registry-*"};
  HleModule out;
  out.name = "device type";
  out.dlls = kDlls;
  out.exports = {
      LARP_HLE_EXPORT(RegOpenKeyW),
      LARP_HLE_EXPORT(RegOpenKeyExW),
      LARP_HLE_EXPORT(RegQueryValueExW),
      LARP_HLE_EXPORT(RegCloseKey),
  };
  return out;
}

}  // namespace larp::hle::xsystem
