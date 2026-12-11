// Upstream #3251 (lower.rs rcp_tests and a_reciprocal_is_corrected_only_where_a_rounding_reads_it_soon):
// the reciprocal a rounding to a whole number reads soon after is corrected to the rounded
// reciprocal, so the title's screen-space reflections stop resolving in 4x4 squares.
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
#include "larp/shader/emit/lower.h"
#include "larp/shader/io.h"
#include "larp/shader/ir.h"
#include "larp/shader/native.h"
#include "larp/shader/resource.h"
#include "larp/shader/structure.h"
#include "../../../src/shader/emit/lower_impl.h"

using namespace larp;
namespace sh = larp::shader;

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
constexpr u32 vop2(u8 op, u8 vdst, u8 vsrc1, u16 src0) {
  return u32{op} << 25 | u32{vdst} << 17 | u32{vsrc1} << 9 | (src0 & 0x1FFu);
}
constexpr std::array<u32, 2> vop3(u16 op, u8 vdst, u16 src0, u16 src1, u16 src2) {
  return {0x35u << 26 | (op & 0x3FFu) << 16 | vdst, (src2 & 0x1FFu) << 18 | (src1 & 0x1FFu) << 9 | (src0 & 0x1FFu)};
}
constexpr u32 s_cmp_eq_u32(u8 src0, u8 src1) { return 0xBF00'0000u | 0x06u << 16 | u32{src1} << 8 | src0; }
constexpr u32 s_cbranch_scc0(i16 rel_dwords) { return 0xBF80'0000u | 0x04u << 16 | static_cast<u16>(rel_dwords); }
constexpr std::array<u32, 2> image_load_2d(u8 vdata, u8 vaddr, u8 srsrc, u8 dmask) {
  return {0x3Cu << 26 | (dmask & 0xFu) << 8 | 1u << 3, ((u32{srsrc} >> 2) & 0x1F) << 16 | u32{vdata} << 8 | vaddr};
}
constexpr std::array<u32, 2> image_load_mip_2d(u8 vdata, u8 vaddr, u8 srsrc, u8 dmask) {
  return {0x3Cu << 26 | 1u << 18 | (dmask & 0xFu) << 8 | 1u << 3,
          ((u32{srsrc} >> 2) & 0x1F) << 16 | u32{vdata} << 8 | vaddr};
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

// Lowers `native`; empty (and a failed check) when a step refuses it.
std::vector<u8> lowered(const sh::NativeProgram& native, std::vector<sh::emit::container::SigElement> outputs) {
#define LOWER_STEP(x) \
  if (!(x).has_value()) {  \
    CHECK((x).has_value()); \
    return {};              \
  }
  const auto p = sh::ir::build(native.code, native.wave64, native.vgprs);
  LOWER_STEP(p);
  const auto st = sh::structure::structure(*p);
  LOWER_STEP(st);
  const auto res = sh::resource::track(*p, native.layout, native.stage, &*st);
  LOWER_STEP(res);
  const auto stage_io = sh::io::raise(*p, native);
  LOWER_STEP(stage_io);
  const sh::emit::lower::Parts parts{native, *p, *st, *stage_io, *res, {}, std::move(outputs), {}, 0};
  const auto out = sh::emit::lower::lower(parts);
  LOWER_STEP(out);
#undef LOWER_STEP
  return out->dxil;
}

// s0..s3: root constants -> v1..v4 (v1, v2 the 2D coordinates, v3 the mip
// or other, v4 other); s4: the UAV output table -> s[8:11]; s6: the SRV
// image table -> s[16:23]; the load, `body`, then v0 stored.
std::vector<u8> emit_image_load_cs_with(std::array<u32, 2> load, std::span<const u32> body) {
  std::vector<u32> words{s_mov_b32(5, 0x80), s_mov_b32(7, 0x80)};
  put(words, s_load_dwordx4(8, 4));
  put(words, s_load_dwordx8(16, 6));
  for (u8 i = 0; i < 4; ++i) words.push_back(vop1(0x001, static_cast<u8>(i + 1), i));
  put(words, load);
  put(words, body);
  put(words, buffer_store_dword(0, 8, 0));
  words.push_back(S_ENDPGM);

  sh::NativeProgram native;
  native.stage = sh::HwStage::Cs;
  native.wave64 = false;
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

std::vector<u8> emit_image_load_cs(std::span<const u32> body) {
  return emit_image_load_cs_with(image_load_2d(5, 1, 16, 1), body);
}

// Calls `record` with the enclosing block's id, the code and the operands of
// every record of the DXIL part's bitcode (unabbreviated LLVM 3.7 records, as
// emit/bitcode writes them).
template <class F>
void dxil_records(const std::vector<u8>& dxil, F&& record) {
  static constexpr u8 kMagic[] = {'B', 'C', 0xC0, 0xDE};
  const auto at = std::search(dxil.begin(), dxil.end(), std::begin(kMagic), std::end(kMagic));
  if (at == dxil.end()) return;
  const std::span<const u8> bc(&*(at + 4), static_cast<usize>(dxil.end() - (at + 4)));
  usize pos = 0;
  const auto read = [&](usize n) {
    u64 v = 0;
    for (usize i = 0; i < n; ++i, ++pos) v |= u64{static_cast<u8>(bc[pos / 8] >> (pos % 8) & 1)} << i;
    return v;
  };
  const auto vbr = [&](usize width) {
    const u64 mask = (u64{1} << (width - 1)) - 1;
    u64 v = 0;
    for (usize shift = 0;; shift += width - 1) {
      const u64 chunk = read(width);
      v |= (chunk & mask) << shift;
      if (chunk >> (width - 1) == 0) return v;
    }
  };
  const auto align32 = [&] { pos = (pos + 31) / 32 * 32; };
  std::vector<std::pair<u64, usize>> stack;
  while (pos + 2 <= bc.size() * 8) {
    const usize width = stack.empty() ? 2 : stack.back().second;
    const u64 abbrev = read(width);
    if (abbrev == 0) {
      align32();
      if (stack.empty()) break;
      stack.pop_back();
    } else if (abbrev == 1) {
      const u64 id = vbr(8);
      const auto new_width = static_cast<usize>(vbr(4));
      align32();
      (void)read(32);
      stack.emplace_back(id, new_width);
    } else if (abbrev == 3) {
      const u64 code = vbr(6);
      const auto n = static_cast<usize>(vbr(6));
      std::vector<u64> ops;
      for (usize i = 0; i < n; ++i) ops.push_back(vbr(6));
      record(stack.empty() ? std::optional<u64>() : std::optional<u64>(stack.back().first), code, ops);
    } else {
      break;
    }
  }
}

// Binary operations in the emitted function (FUNCTION_BLOCK `INST_BINOP` records): the
// reciprocal correction adds about twenty (its compares, casts and selects are other records).
usize binops(const std::vector<u8>& dxil) {
  usize n = 0;
  dxil_records(dxil, [&](std::optional<u64> blk, u64 code, const std::vector<u64>&) {
    n += blk == std::optional<u64>(12) && code == 2 ? 1 : 0;
  });
  return n;
}

// The rounded reciprocal, through f64: rounding twice is exact here (53 bits are more than
// twice 24 and two).
u32 rounded(f32 a) { return std::bit_cast<u32>(static_cast<f32>(1.0 / static_cast<f64>(a))); }

}  // namespace

using sh::emit::lower::rcp_rounded_bits;

TEST(emit_rcp_a_quotient_a_few_ulps_off_is_moved_to_the_rounded_reciprocal) {
  // The widths that went wrong (984: a 1968 wide render) and their neighbours, powers of two
  // and their neighbours (where the reciprocal's ULP changes), the ends of the range, and a
  // spread of others.
  std::vector<f32> values = {984.0f, 992.0f, 1000.0f, 1.0f, 2.0f, 0.5f, 3.0f, 0.1f, -7.3f};
  values.push_back(std::nextafter(1.0f, 2.0f));
  values.push_back(std::nextafter(2.0f, 0.0f));
  values.push_back(std::nextafter(2.0f, 4.0f));
  values.push_back(std::numeric_limits<f32>::min());
  values.push_back(std::numeric_limits<f32>::min() * 1.5f);
  values.push_back(std::ldexp(1.7f, 124));
  u32 x = 0x1234'5678;
  for (u32 n = 0; n < 20'000; ++n) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    const u32 e = 1 + x % 251;
    values.push_back(std::bit_cast<f32>((x & 0x807F'FFFF) | e << 23));
  }
  usize wrong = 0;
  for (const f32 a : values) {
    const u32 want = rounded(a);
    // Every normal quotient within 2.5 ULP of `1 / a`, the ULP taken at `1 / a` (below a
    // power of two that is half the one above, so up to 5 bit steps).
    const f64 exact = 1.0 / static_cast<f64>(a);
    const f64 ulp = std::bit_cast<f64>(std::bit_cast<u64>(std::fabs(exact)) >> 52 << 52) / static_cast<f64>(1 << 23);
    for (i32 off = -6; off <= 6; ++off) {
      const u32 r = want + static_cast<u32>(off);
      const f64 err = std::fabs(static_cast<f64>(std::bit_cast<f32>(r)) - exact);
      if ((r & 0x7F80'0000) != 0 && err <= 2.5 * ulp && rcp_rounded_bits(std::bit_cast<u32>(a), r) != want &&
          wrong++ < 8)
        std::printf("  1/%g, %d off\n", static_cast<f64>(a), off);
    }
  }
  CHECK(wrong == 0);
  CHECK(rcp_rounded_bits(std::bit_cast<u32>(984.0f), 0x3A85'3409) == 0x3A85'3408);
  CHECK(rcp_rounded_bits(std::bit_cast<u32>(2.0f), 0x3EFF'FFFB) == 0x3F00'0000);
}

TEST(emit_rcp_zero_denormals_infinities_and_nans_keep_the_quotient) {
  for (const f32 a : {0.0f, -0.0f, 1e-40f, std::numeric_limits<f32>::infinity(), std::numeric_limits<f32>::quiet_NaN(),
                      std::ldexp(1.0f, 125), std::numeric_limits<f32>::max()}) {
    const u32 r = std::bit_cast<u32>(1.0f / a);
    CHECK(rcp_rounded_bits(std::bit_cast<u32>(a), r) == r);
  }
  // Just past the gate a quotient a step off stays off (its reciprocal is inexact).
  const f32 a = 1.5f * std::ldexp(1.0f, 125);
  const u32 r = rounded(a) + 1;
  CHECK(rcp_rounded_bits(std::bit_cast<u32>(a), r) == r);
}

TEST(emit_rcp_a_reciprocal_is_corrected_only_where_a_rounding_reads_it_soon) {
  constexpr u16 V = 256;
  const auto rcp = [](u16 op) { return vop1(op, 6, V + 1); };  // v6 = rcp(v1)
  const u32 mul = vop2(0x08, 6, 2, V + 6);                     // v6 = v6 * v2
  const u32 ceil = vop1(0x22, 0, V + 6);                       // v0 = ceil(v6)
  const u32 mov = vop1(0x01, 0, V + 6);                        // v0 = v6
  const auto count = [](std::initializer_list<u32> body) {
    const std::vector<u32> w(body);
    return binops(emit_image_load_cs(w));
  };
  const usize ceiled = count({rcp(0x2A), mul, ceil});
  const usize plain = count({rcp(0x2A), mul, mov});
  const usize far = count({rcp(0x2A), mul, mul, ceil});
  const usize iflag = count({rcp(0x2B), mul, ceil});
  // v6 = v6 * v2 + 0.5 (the literal follows the instruction)
  const u32 mk = vop2(0x21, 6, 2, V + 6);
  const usize madak = count({rcp(0x2A), mk, 0x3F00'0000, ceil});
  const usize madak_plain = count({rcp(0x2A), mk, 0x3F00'0000, mov});
  // vcc = v1 > v2; v6 = vcc ? v7 : v6 around the multiply: the shape at the bug site
  const u32 cmp = 0x7C00'0000u | 0x04u << 17 | 2u << 9 | (V + 1);
  const u32 sel = vop2(0x01, 6, 7, V + 6);
  const usize selected = count({cmp, rcp(0x2A), sel, mul, sel, ceil});
  const usize sel_plain = count({cmp, rcp(0x2A), sel, mul, sel, mov});
  // The correction's own binary operations: the estimate and the check.
  constexpr usize kCorrection = 21;
  std::printf("  binops: ceiled %zu plain %zu far %zu iflag %zu madak %zu/%zu selected %zu/%zu\n", ceiled, plain, far,
              iflag, madak, madak_plain, selected, sel_plain);
  CHECK(plain > 0);
  CHECK(ceiled - plain == kCorrection);
  CHECK(selected - sel_plain == kCorrection);
  CHECK(far <= plain + 2);
  CHECK(iflag <= plain + 2);
  CHECK(madak - madak_plain == kCorrection);
}
