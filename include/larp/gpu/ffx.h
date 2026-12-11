// AMD's FidelityFX API: the loader DLL of the SDK's signed binaries
// (amd_fidelityfx_loader_dx12.dll and the effect libraries beside it), from
// the folder LARP_FSR_PATH names; and DittoSR's build of the same interface
// (amd_fidelityfx_dx12.dll, from LARP_DITTOSR_PATH). Port of larp-gpu ffx.rs.
// FSR upscaling (`dlss`) and FSR frame generation (`dlssfg`, `fsrfg`) call
// it through `api`.
//
// Nothing of AMD's is in the tree: the DLLs are the user's, loaded at run
// time by path, and only the five entry points and the structures passed
// through them are declared here (as the Rust declares them), under the
// SDK's MIT licence terms for its interface.
#pragma once

#include <array>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"

struct ID3D12Resource;

namespace larp::gpu::ffx {

// ffxReturnCode_t values (FfxApiReturnCodes).
inline constexpr u32 kOk = 0;
inline constexpr u32 kError = 1;
inline constexpr u32 kUnknownDesctype = 2;
inline constexpr u32 kParameter = 6;

// Descriptor types (the header's `kind`).
inline constexpr u64 kQueryGetVersions = 4;
inline constexpr u64 kQueryGetProviderVersion = 6;
// FFX_API_DESC_TYPE_OVERRIDE_VERSION: chained to a creation, it picks the provider.
inline constexpr u64 kOverrideVersion = 5;
inline constexpr u64 kCreateBackendDx12 = 0x0000'0002;
inline constexpr u64 kCreateUpscale = 0x0001'0000;
inline constexpr u64 kDispatchUpscale = 0x0001'0001;
inline constexpr u64 kQueryUpscaleJitterPhaseCount = 0x0001'0004;
inline constexpr u64 kQueryUpscaleJitterOffset = 0x0001'0005;
inline constexpr u64 kQueryUpscaleGpuMemory = 0x0001'0008;
inline constexpr u64 kCreateUpscaleVersion = 0x0001'000B;
inline constexpr u64 kCreateFramegeneration = 0x0002'0001;
inline constexpr u64 kConfigureFramegeneration = 0x0002'0002;
inline constexpr u64 kDispatchFramegeneration = 0x0002'0003;
inline constexpr u64 kDispatchFramegenerationPrepare = 0x0002'0004;
inline constexpr u64 kDispatchFramegenerationPrepareCamerainfo = 0x0002'000A;
inline constexpr u64 kQueryFramegenerationGpuMemoryUsage = 0x0002'0007;
inline constexpr u64 kDispatchFramegenerationPrepareV2 = 0x0002'000C;
inline constexpr u64 kCreateFramegenerationVersion = 0x0002'000E;

// FfxApiResourceState.
inline constexpr u32 kStateUnorderedAccess = 1u << 1;
inline constexpr u32 kStateComputeRead = 1u << 2;
inline constexpr u32 kStatePixelComputeRead = (1u << 3) | (1u << 2);

// FfxApiResourceDescription.
struct ResourceDescription {
  u32 kind = 0;
  u32 format = 0;
  u32 width = 0;
  u32 height = 0;
  u32 depth = 0;
  u32 mip_count = 0;
  u32 flags = 0;
  u32 usage = 0;
  bool operator==(const ResourceDescription&) const = default;
};
// FfxApiResource (a default one is no resource).
struct Resource {
  void* resource = nullptr;
  ResourceDescription description;
  u32 state = 0;
};
static_assert(sizeof(ResourceDescription) == 32 && sizeof(Resource) == 48);

// FfxApiSurfaceFormat of a DXGI format (0: none).
[[nodiscard]] u32 surface_format(u32 dxgi_format) noexcept;
// `texture` as the API takes it, in `state`.
[[nodiscard]] Resource resource(ID3D12Resource* texture, u32 state);

// ffxApiHeader.
struct Header {
  u64 kind = 0;
  Header* next = nullptr;
};
// ffxCreateBackendDX12Desc.
struct BackendDx12 {
  Header header;
  void* device = nullptr;
};
// ffxQueryGetProviderVersion.
struct ProviderVersion {
  Header header;
  u64 id = 0;
  const char* name = nullptr;
};
// ffxOverrideVersion.
struct OverrideVersion {
  Header header;
  u64 version = 0;
};
static_assert(sizeof(Header) == 16 && sizeof(BackendDx12) == 24 && sizeof(ProviderVersion) == 32 &&
              sizeof(OverrideVersion) == 24);

using Context = void*;
// The loader's entry points (cdecl).
struct Api {
  u32(__cdecl* create)(Context*, Header*, const void*) = nullptr;
  u32(__cdecl* destroy)(Context*, const void*) = nullptr;
  u32(__cdecl* configure)(Context*, const Header*) = nullptr;
  u32(__cdecl* query)(Context*, Header*) = nullptr;
  u32(__cdecl* dispatch)(Context*, const Header*) = nullptr;
};

enum class Library : u8 { Amd = 0, Ditto = 1 };
// "FSR" or "DittoSR".
[[nodiscard]] std::string_view name(Library library) noexcept;

// The library's entry points once prepare has loaded it.
[[nodiscard]] const Api* api(Library library) noexcept;
// The backend description of the host device (none: no host device).
[[nodiscard]] std::optional<BackendDx12> backend();
// The versions the loader has of the effect `create_desc_type` creates: ids
// and names (empty: not loaded, or it has none).
[[nodiscard]] std::vector<std::pair<u64, std::string>> versions(Library library, u64 create_desc_type);
// `LARP_FSR_FG_VERSION`: the AMD frame-generation provider asked for, as set.
[[nodiscard]] std::optional<std::string> fg_version_wanted();
// The name of the provider behind `context`.
[[nodiscard]] std::optional<std::string> provider(Library library, Context* context);
// Loads the library once: what was loaded, as the log says it, or why not.
[[nodiscard]] std::expected<std::string, std::string> prepare(Library library);

namespace detail {

// What `resource` says of a texture with this description.
[[nodiscard]] ResourceDescription description_of(u32 dimension, u32 dxgi_format, u32 flags, u64 width, u32 height,
                                                 u16 depth_or_array_size, u16 mip_levels) noexcept;
// The library's DLL: `folder` what its variable names (none: not set or
// blank), `beside` the folder of that name beside the executable (or why
// there is none), `is_file` whether a path is a file.
[[nodiscard]] std::expected<std::string, std::string> library_path(Library library, std::optional<std::string> folder,
                                                                  std::expected<std::string, std::string> beside,
                                                                  bool (*is_file)(const std::string&));
// prepare's text for a loaded library.
[[nodiscard]] std::string loaded_text(Library library, std::string_view path, const std::vector<std::string>& upscaler,
                                      const std::vector<std::string>& framegeneration);
// For tests: `api` as the library's, as if loaded (null: not loaded).
void set_api(Library library, const Api* api) noexcept;

}  // namespace detail

}  // namespace larp::gpu::ffx
