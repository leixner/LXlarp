// larp-gpu leaf modules on known values (the refdiff covers the rest).
#include <bit>
#include <cmath>
#include <cstring>
#include <vector>

#include "check.h"
#include "larp/gpu/primitive.h"
#include "larp/gpu/sampler.h"

using namespace larp;
namespace pr = larp::gpu::primitive;

TEST(gpu_half_float_known_values) {
  CHECK(pr::f32_to_half(1.0f) == 0x3c00);
  CHECK(pr::f32_to_half(-2.0f) == 0xc000);
  CHECK(pr::f32_to_half(65504.0f) == 0x7bff);
  CHECK(pr::f32_to_half(65520.0f) == 0x7c00);   // rounds up to infinity
  CHECK(pr::f32_to_half(5.9604645e-8f) == 0x0001);  // smallest subnormal
  CHECK(pr::f32_to_half(1e-9f) == 0x0000);
  CHECK(pr::half_to_f32(0x3555) == std::bit_cast<f32>(0x3eaa'a000u));
  CHECK(pr::half_to_f32(0x0001) == 5.9604644775390625e-8f);
  CHECK(std::isinf(pr::half_to_f32(0xfc00)) && pr::half_to_f32(0xfc00) < 0);
  for (u32 h = 0; h < 0x7c00; ++h) CHECK(pr::f32_to_half(pr::half_to_f32(static_cast<u16>(h))) == h);
}

TEST(gpu_rect_list_fourth_corner) {
  // Position float2 at 0, colour unorm8x4 at 8: corners (0,0) (0,1) (1,1).
  struct V {
    f32 x, y;
    u8 c[4];
  };
  static_assert(sizeof(V) == 12);
  const V in[3] = {{0, 0, {0, 0, 0, 255}}, {0, 1, {100, 0, 0, 255}}, {1, 1, {200, 50, 0, 255}}};
  std::vector<u8> src(sizeof in), dst(6 * sizeof(V));
  std::memcpy(src.data(), in, sizeof in);
  const pr::Element el[] = {{0, 16}, {8, 28}};
  pr::expand_rects(src, dst, sizeof(V), el);
  V out[6];
  std::memcpy(out, dst.data(), sizeof out);
  CHECK(out[0].y == 0 && out[1].y == 1 && out[2].x == 1 && out[3].x == 0 && out[4].x == 1);
  CHECK(out[5].x == 1 && out[5].y == 0);  // v0 + v2 - v1
  CHECK(out[5].c[0] == 100 && out[5].c[1] == 50 && out[5].c[3] == 255);
}

TEST(gpu_sampler_detail_filter_respects_specialized_samplers) {
  using gpu::sampler::detail_filter;
  CHECK(detail_filter(0x15, 1, 1, 0, 8, 1));
  CHECK(detail_filter(0x55, 1, 1, 0, 8, 2));
  CHECK(!detail_filter(0x55, 1, 1, 0, 8, 8));
  CHECK(!detail_filter(0x15, 1, 3, 0, 8, 1));
  CHECK(!detail_filter(0x15, 1, 1, 0, 0, 1));
  CHECK(!detail_filter(0x95, 1, 1, 0, 8, 1));
  CHECK(!detail_filter(0, 1, 1, 0, 8, 1));
}

TEST(gpu_sampler_from_console_words) {
  std::array<u32, 27> w{};
  w[1] = 1;  // bilinear magnification
  w[2] = 1;  // and minification
  w[3] = 2;  // linear mips
  w[6] = w[7] = w[8] = 3;  // clamp
  w[9] = std::bit_cast<u32>(0.0f);
  w[10] = std::bit_cast<u32>(13.0f);
  w[16] = 4;  // less-equal: a comparison sampler
  const auto d = gpu::sampler::console(w);
  CHECK(d.filter == (1 << 7 | 0x15));  // comparison min/mag/mip linear
  CHECK(d.address_u == 3 && d.max_anisotropy == 1 && d.comparison_func == 4 && d.max_lod == 13.0f);
  w[3] = 0;  // no mip filter: mip 0 only
  w[2] = 3;  // anisotropic
  w[13] = 64;
  const auto a = gpu::sampler::console(w);
  CHECK(a.filter == (1 << 7 | 0x55) && a.max_anisotropy == 16 && a.max_lod == 0.0f);
}
