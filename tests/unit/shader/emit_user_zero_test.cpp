// Upstream #2811 (lower.rs int_image_load_tests: user_data_rows_add_the_host_zero,
// an_nvidia_pixel_program_adds_the_host_zero_to_each_row, user_zero_is_for_nvidia_graphics_stages_only): on
// NVIDIA, the user-data reads of a graphics stage add a dword the host sets to 0 to their row, so the driver cannot
// see the row (stale root constants made objects black or flickering in mesh-shader pipelines).
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/shader/emit/container.h"
#include "larp/shader/emit/emit.h"
#include "larp/shader/emit/lower.h"
#include "larp/shader/emit/shader.h"
#include "larp/shader/io.h"
#include "larp/shader/ir.h"
#include "larp/shader/native.h"
#include "larp/shader/resource.h"
#include "larp/shader/structure.h"

using namespace larp;
namespace sh = larp::shader;
namespace em = larp::shader::emit;

namespace {

constexpr u32 S_ENDPGM = 0xBF81'0000;
constexpr u32 s_mov_b32(u8 sdst, u8 src0) { return 0xBE80'0000u | u32{sdst} << 16 | 0x03u << 8 | src0; }
constexpr std::array<u32, 2> s_load_dwordx4(u8 dst, u8 base) {
  return {0x3Du << 26 | 0x02u << 18 | u32{dst} << 6 | (u32{base} >> 1), 125u << 25};
}
constexpr std::array<u32, 2> s_load_dwordx8(u8 dst, u8 base) {
  return {0x3Du << 26 | 0x03u << 18 | u32{dst} << 6 | (u32{base} >> 1), 125u << 25};
}
constexpr u32 vop1(u16 op, u8 vdst, u16 src0) { return 0x7E00'0000u | u32{vdst} << 17 | u32{op} << 9 | (src0 & 0x1FFu); }
constexpr std::array<u32, 2> image_load_2d(u8 vdata, u8 vaddr, u8 srsrc, u8 dmask) {
  return {0x3Cu << 26 | (dmask & 0xFu) << 8 | 1u << 3, ((u32{srsrc} >> 2) & 0x1F) << 16 | u32{vdata} << 8 | vaddr};
}
constexpr std::array<u32, 2> buffer_store_dword(u8 vdata, u8 srsrc, u16 byte_off) {
  return {0x38u << 26 | 0x1Cu << 18 | (byte_off & 0xFFFu), 0x80u << 24 | ((u32{srsrc} >> 2) & 0x1F) << 16 | u32{vdata} << 8};
}
void put(std::vector<u32>& w, std::span<const u32> more) { w.insert(w.end(), more.begin(), more.end()); }
std::vector<u8> bytes_of(const std::vector<u32>& words) {
  std::vector<u8> b(words.size() * 4);
  std::memcpy(b.data(), words.data(), b.size());
  return b;
}

std::optional<em::lower::Lowered> lowered(const sh::NativeProgram& native, std::vector<em::container::SigElement> outputs) {
  const auto p = sh::ir::build(native.code, native.wave64, native.vgprs);
  if (!p) return std::nullopt;
  const auto st = sh::structure::structure(*p);
  if (!st) return std::nullopt;
  const auto res = sh::resource::track(*p, native.layout, native.stage, &*st);
  if (!res) return std::nullopt;
  const auto stage_io = sh::io::raise(*p, native);
  if (!stage_io) return std::nullopt;
  const em::lower::Parts parts{native, *p, *st, *stage_io, *res, {}, std::move(outputs), {}, 0};
  auto out = em::lower::lower(parts);
  if (!out) return std::nullopt;
  return std::move(*out);
}

// A compute program: s0..s3 root constants to v1..v4, an image load from the SRV table at s6, v0 stored to the UAV
// table at s4 (the Rust's lower_image_load_cs_with).
std::optional<em::lower::Lowered> image_load_cs() {
  std::vector<u32> words{s_mov_b32(5, 0x80), s_mov_b32(7, 0x80)};
  put(words, s_load_dwordx4(8, 4));
  put(words, s_load_dwordx8(16, 6));
  for (u8 i = 0; i < 4; ++i) words.push_back(vop1(0x001, static_cast<u8>(i + 1), i));
  put(words, image_load_2d(5, 1, 16, 1));
  words.push_back(vop1(0x006, 0, 256 + 5));
  put(words, buffer_store_dword(0, 8, 0));
  words.push_back(S_ENDPGM);
  sh::NativeProgram native;
  native.stage = sh::HwStage::Cs;
  native.vgprs = 8;
  native.layout = {
      {sh::RootType::Constants, 0, 4, 0, 0, 0},
      {sh::RootType::Table, 0, 1, 0, 4, 1},
      {sh::RootType::Table, 0, 1, 0, 6, 2},
  };
  native.used = {
      {sh::ResourceType::Uav, sh::RootType::Table, 0, 0, 0, 4, 4, 1},
      {sh::ResourceType::Srv, sh::RootType::Table, 0, 0, 0, 8, 6, 2},
  };
  sh::ComputeIo cs;
  cs.rsrc2 = 7 << 1;
  cs.threads = {1, 1, 1};
  native.io = cs;
  native.code = bytes_of(words);
  return lowered(native, {});
}

// A pixel program that reads its four root constants (s0..s3) and writes them to its target.
std::optional<em::lower::Lowered> user_data_ps() {
  std::vector<u32> words;
  for (u8 i = 0; i < 4; ++i) words.push_back(vop1(0x001, static_cast<u8>(4 + i), i));
  put(words, std::array<u32, 3>{0xF800'180F, 0x0706'0504, S_ENDPGM});
  sh::NativeProgram native;
  native.stage = sh::HwStage::Ps;
  native.vgprs = 8;
  native.layout = {{sh::RootType::Constants, 0, 4, 0, 0, 0}};
  native.io = sh::PsIo{};
  native.code = bytes_of(words);
  em::container::SigElement target;
  target.name = "SV_Target";
  target.kind = 16;
  target.comp = 9;
  target.row = 0;
  target.cols = 4;
  target.usage = 15;
  return lowered(native, {target});
}

constexpr auto kZero = static_cast<sh::RootType>(em::shader::kUserZero);

usize zeros(const em::lower::Lowered& l) {
  return static_cast<usize>(std::ranges::count_if(l.user_data, [](const em::UserData& u) { return u.root == kZero; }));
}

}  // namespace

TEST(shader_user_data_rows_add_the_host_zero) {
  // When wanted, the program asks for the zero dword once, beside its other user data.
  em::detail::test_user_zero = true;
  const auto on = image_load_cs();
  em::detail::test_user_zero = false;
  const auto off = image_load_cs();
  em::detail::test_user_zero.reset();
  REQUIRE(on.has_value() && off.has_value());
  CHECK(zeros(*on) == 1);
  CHECK(std::ranges::any_of(on->user_data, [](const em::UserData& u) { return u.root != kZero; }));
  CHECK(on->dxil != off->dxil);
  // Otherwise the translation is the one without it: the host's own choice for a compute program (never wanted).
  CHECK(zeros(*off) == 0);
  const auto plain = image_load_cs();
  REQUIRE(plain.has_value());
  CHECK(off->dxil == plain->dxil);
}

TEST(shader_an_nvidia_pixel_program_adds_the_host_zero) {
  em::detail::test_host_nvidia = true;
  const auto nv = user_data_ps();
  const auto cs = image_load_cs();
  em::detail::test_host_nvidia = false;
  const auto other = user_data_ps();
  em::detail::test_host_nvidia.reset();
  REQUIRE(nv.has_value() && other.has_value() && cs.has_value());
  CHECK(zeros(*nv) == 1);
  CHECK(zeros(*other) == 0);
  CHECK(nv->dxil != other->dxil);
  // The vendor alone does not turn it on for compute.
  CHECK(zeros(*cs) == 0);
}

TEST(shader_user_zero_is_for_nvidia_graphics_stages_only) {
  struct Case {
    bool nvidia;
    sh::HwStage stage;
    bool wanted;
  };
  for (const Case c : {Case{true, sh::HwStage::Ps, true}, Case{true, sh::HwStage::Ms, true},
                       Case{true, sh::HwStage::Vs, true}, Case{true, sh::HwStage::Cs, false},
                       Case{false, sh::HwStage::Ps, false}, Case{false, sh::HwStage::Ms, false},
                       Case{false, sh::HwStage::Cs, false}})
    CHECK(em::user_zero_for(c.nvidia, c.stage) == c.wanted);
}
