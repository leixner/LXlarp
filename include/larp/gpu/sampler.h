// Samplers as the host describes them, from the console's sampler description
// (CreateSamplerX), which names the hardware's sampler fields (port of
// larp-gpu sampler.rs). Immediate samplers in shader code come decoded with
// the translation.
#pragma once

#include <array>

#include "larp/core/base.h"

namespace larp::gpu::sampler {

// D3D12_SAMPLER_DESC, field for field (sampler_win.cpp checks the layout
// against d3d12.h), so this header needs no Windows headers.
struct HostDesc {
  i32 filter;
  i32 address_u, address_v, address_w;
  f32 mip_lod_bias;
  u32 max_anisotropy;
  i32 comparison_func;
  f32 border_color[4];
  f32 min_lod;
  f32 max_lod;
};
static_assert(sizeof(HostDesc) == 52);

// Only ordinary wrap/wrap trilinear or anisotropic samplers with a mip range.
// Preserve point, comparison, reduction, clamped and fixed-level sampling.
constexpr bool detail_filter(i32 filter, i32 u, i32 v, f32 low, f32 high, u32 ratio) noexcept {
  return (filter == 0x15 || filter == 0x55) && u == 1 && v == 1 && high > low &&
         (filter != 0x55 || ratio < 4);
}

// The console's sampler description (27 words): flags, magnification,
// minification, mip and depth filters, filter mode, three address modes,
// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias and
// threshold, comparison, border color, then tuning words.
[[nodiscard]] HostDesc console(const std::array<u32, 27>& words) noexcept;

}  // namespace larp::gpu::sampler
