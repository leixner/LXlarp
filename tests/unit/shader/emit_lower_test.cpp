// Port of larp-shader emit/lower.rs's tests: small console programs lowered
// to DXIL, read back for the names of the dx.op functions they call and the
// `and`s they do (int_image_load_tests: an image load whose result is used
// as an integer becomes textureLoad.i32, one used as a float stays .f32; a
// wave32 pixel program's lane number is masked to the console's wave), and
// `Walked`, the subset test of the walks back from joins (walked_tests).
#include <algorithm>
#include <array>
#include <cstring>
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

// The symbol and named-struct strings of the bitcode.
std::vector<std::string> dxil_names(const std::vector<u8>& dxil) {
  std::vector<std::string> names;
  dxil_records(dxil, [&](std::optional<u64> blk, u64 code, const std::vector<u64>& ops) {
    if (blk == 14u && code == 1 && ops.size() > 1) {  // VALUE_SYMTAB_BLOCK: [val_id, chars...]
      std::string s;
      for (usize i = 1; i < ops.size(); ++i) s += static_cast<char>(ops[i]);
      names.push_back(s);
    } else if (blk == 17u && code == 19 && !ops.empty()) {  // TYPE_BLOCK STRUCT_NAME
      std::string s;
      for (const u64 c : ops) s += static_cast<char>(c);
      names.push_back(s);
    }
  });
  return names;
}

// The `and` instructions of the emitted function.
usize dxil_ands(const std::vector<u8>& dxil) {
  usize ands = 0;
  dxil_records(dxil, [&](std::optional<u64> blk, u64 code, const std::vector<u64>& ops) {
    // FUNCTION_BLOCK INST_BINOP: [lhs, rhs, opcode(, flags)], opcode 10 = and.
    if (blk == 12u && code == 2 && ops.size() > 2 && ops[2] == 10) ++ands;
  });
  return ands;
}

bool has(const std::vector<std::string>& names, std::string_view n) {
  return std::find(names.begin(), names.end(), n) != names.end();
}

// Integer: textureLoad.i32, and no .f32.
bool loads_int(const std::vector<u8>& dxil) {
  const auto names = dxil_names(dxil);
  return has(names, "dx.op.textureLoad.i32") && !has(names, "dx.op.textureLoad.f32");
}
bool loads_float(const std::vector<u8>& dxil) {
  const auto names = dxil_names(dxil);
  return has(names, "dx.op.textureLoad.f32") && !has(names, "dx.op.textureLoad.i32");
}

// A pixel program that writes its lane's own number to its target, as a
// console wave of 32 or of 64 lanes: the count of the lanes below it in the
// wave's low half (`lo`), in its high half (`hi`), or both.
std::vector<u8> emit_lane_number_ps(bool wave64, bool lo, bool hi) {
  // (v_mbcnt_lo_u32_b32 v4, -1, 0;) (v_mbcnt_hi_u32_b32 v4, -1, 0 or v4;)
  // v_cvt_f32_u32 v4, v4; exp mrt0 v4, v4, v4, v4 done vm
  std::vector<u32> words;
  if (lo) put(words, vop3(0x365, 4, 193, 128, 128));
  if (hi) put(words, vop3(0x366, 4, 193, lo ? 256 + 4 : 128, 128));
  for (const u32 w : {vop1(0x006, 4, 256 + 4), 0xF800'180Fu, 0x0404'0404u, S_ENDPGM}) words.push_back(w);
  sh::NativeProgram native;
  native.stage = sh::HwStage::Ps;
  native.wave64 = wave64;
  native.vgprs = 8;
  native.io = sh::PsIo{};
  native.code = bytes_of(words);
  sh::emit::container::SigElement target;
  target.name = "SV_Target";
  target.index = 0;
  target.kind = 16;
  target.comp = 9;
  target.interp = 0;
  target.row = 0;
  target.col = 0;
  target.cols = 4;
  target.usage = 15;
  target.half = false;
  return lowered(native, {target});
}

}  // namespace

TEST(emit_lower_wave32_pixel_lane_number_stays_in_the_console_wave) {
  // A pixel program cannot declare its wave size, and the host may run a
  // wave32 one in waves of 64 lanes: its lane number (0 to 31 on the console)
  // is masked to the console's wave, one `and` more than as wave64; the high
  // half's count too, and the pair takes the one masked lane.
  const auto ands = [](bool wave64, bool lo, bool hi) { return dxil_ands(emit_lane_number_ps(wave64, lo, hi)); };
  CHECK(ands(false, true, false) == ands(true, true, false) + 1);
  CHECK(ands(false, false, true) == ands(true, false, true) + 1);
  CHECK(ands(false, true, true) == ands(true, true, true) + 1);
}

TEST(emit_lower_int_image_load_emits_texture_load_i32) {
  // v_cvt_f32_u32 v0, v5
  const u32 body[] = {vop1(0x006, 0, 256 + 5)};
  const auto dxil = emit_image_load_cs(body);
  CHECK(loads_int(dxil));
  CHECK(has(dxil_names(dxil), "dx.types.ResRet.i32"));
}

TEST(emit_lower_int_image_load_signed_cvt_emits_texture_load_i32) {
  // v_cvt_f32_i32 v0, v5
  const u32 body[] = {vop1(0x005, 0, 256 + 5)};
  CHECK(loads_int(emit_image_load_cs(body)));
}

TEST(emit_lower_int_image_load_mip_emits_texture_load_i32) {
  // image_load_mip v5, v[1:3], s[16:23] dmask:0x1; v_cvt_f32_u32 v0, v5
  const u32 body[] = {vop1(0x006, 0, 256 + 5)};
  CHECK(loads_int(emit_image_load_cs_with(image_load_mip_2d(5, 1, 16, 1), body)));
}

TEST(emit_lower_int_image_load_sparse_dmask_emits_texture_load_i32) {
  // image_load v[5:6], v[1:2], s[16:23] dmask:0xA (G, A); v_add_nc_u32 v0, v5, v6
  const u32 body[] = {vop2(0x25, 0, 6, 256 + 5)};
  CHECK(loads_int(emit_image_load_cs_with(image_load_2d(5, 1, 16, 0xA), body)));
}

TEST(emit_lower_int_image_load_through_bitwise_mask_emits_texture_load_i32) {
  // v_and_b32 v6, 0xff, v5 (literal); v_cvt_f32_u32 v0, v6
  const u32 body[] = {vop2(0x1b, 6, 5, 255), 0xff, vop1(0x006, 0, 256 + 6)};
  CHECK(loads_int(emit_image_load_cs(body)));
}

TEST(emit_lower_int_image_load_through_permlanex16_wave_or_emits_texture_load_i32) {
  // As the deferred PBR 3D light grid's bitmask reduction:
  // v_or_b32 v6, v5, v3; v_permlanex16_b32 v7, v6, 0, 0; v_or_b32 v6, v7, v6;
  // v_readlane_b32 s2, v6, 0; s_cmp_eq_u32 s2, 0; v_cvt_f32_u32 v0, s2
  std::vector<u32> body{vop2(0x1c, 6, 3, 256 + 5)};
  put(body, vop3(0x378, 7, 256 + 6, 128, 128));
  body.push_back(vop2(0x1c, 6, 6, 256 + 7));
  put(body, vop3(0x360, 2, 256 + 6, 128, 0));
  body.push_back(s_cmp_eq_u32(2, 128));
  body.push_back(vop1(0x006, 0, 2));
  CHECK(loads_int(emit_image_load_cs(body)));
}

TEST(emit_lower_int_image_load_through_branch_phi_emits_texture_load_i32) {
  // s_cmp_eq_u32 s0, 0; s_cbranch_scc0 +1; v_mov_b32 v5, v3; (a phi on v5) v_cvt_f32_u32 v0, v5
  const u32 body[] = {s_cmp_eq_u32(0, 128), s_cbranch_scc0(1), vop1(0x001, 5, 256 + 3), vop1(0x006, 0, 256 + 5)};
  CHECK(loads_int(emit_image_load_cs(body)));
}

TEST(emit_lower_float_image_load_stays_texture_load_f32) {
  // v_add_f32 v0, v5, v3
  const u32 body[] = {vop2(0x03, 0, 3, 256 + 5)};
  CHECK(loads_float(emit_image_load_cs(body)));
}

TEST(emit_lower_float_abs_bit_hack_stays_texture_load_f32) {
  // v_and_b32 v6, 0x7fffffff, v5; v_add_f32 v0, v6, v3
  const u32 body[] = {vop2(0x1b, 6, 5, 255), 0x7fff'ffff, vop2(0x03, 0, 3, 256 + 6)};
  CHECK(loads_float(emit_image_load_cs(body)));
}

TEST(emit_lower_float_bfi_and_or_sign_ops_stay_texture_load_f32) {
  // copysign: v_bfi_b32 v6, 0x7fffffff, v5, v3; v_add_f32 v0, v6, v4
  std::vector<u32> bfi;
  put(bfi, vop3(0x14a, 6, 255, 256 + 5, 256 + 3));
  bfi.push_back(0x7fff'ffff);
  bfi.push_back(vop2(0x03, 0, 4, 256 + 6));
  CHECK(loads_float(emit_image_load_cs(bfi)));
  // The sign bit put in: v_and_or_b32 v6, v5, 0x7fffffff, v3; v_add_f32 v0, v6, v4
  std::vector<u32> and_or;
  put(and_or, vop3(0x371, 6, 256 + 5, 255, 256 + 3));
  and_or.push_back(0x7fff'ffff);
  and_or.push_back(vop2(0x03, 0, 4, 256 + 6));
  CHECK(loads_float(emit_image_load_cs(and_or)));
}

TEST(emit_lower_mixed_shift_and_float_stays_texture_load_f32) {
  // v_lshrrev_b32 v6, 16, v5; v_add_f32 v0, v5, v6
  const u32 body[] = {vop2(0x16, 6, 5, 128 + 16), vop2(0x03, 0, 6, 256 + 5)};
  CHECK(loads_float(emit_image_load_cs(body)));
}

namespace {
using Cond = std::pair<u32, bool>;
using Walked = sh::emit::lower::Walked<Cond>;
using sh::emit::lower::kMaxKnown;

u64 next(u64& state) {
  state ^= state << 13;
  state ^= state >> 7;
  state ^= state << 17;
  return state;
}
}  // namespace

// Walked answers as the lists it replaced: a walk is old when every
// condition of a list walked from its join before is among its own, repeats
// and order aside.
TEST(emit_lower_walked_is_the_subset_test_of_every_list_kept) {
  u64 state = 0x2545'F491'4F6C'DD1Dull;
  Walked walked;
  std::map<u32, std::vector<std::vector<Cond>>> lists;
  usize fresh = 0, old = 0, wrong = 0;
  for (usize i = 0; i < 20'000; ++i) {
    const sh::ir::Value v{static_cast<u32>(next(state)) % 64};
    // (now and then no condition at all, which every later walk from the join is under)
    const auto r = static_cast<usize>(next(state));
    const usize len = r % 64 == 0 ? 0 : 1 + r % kMaxKnown;
    std::vector<Cond> known;
    for (usize k = 0; k < len; ++k) {
      const u64 c = next(state);
      known.emplace_back(static_cast<u32>(c) % 8, (c >> 32 & 1) != 0);
    }
    auto& done = lists[v.id];
    const bool expected = !std::any_of(done.begin(), done.end(), [&](const std::vector<Cond>& d) {
      return std::all_of(d.begin(), d.end(), [&](const Cond& c) { return std::find(known.begin(), known.end(), c) != known.end(); });
    });
    if (expected) {
      done.push_back(known);
      ++fresh;
    } else {
      ++old;
    }
    if (walked.first(v, known) != expected) ++wrong;
  }
  CHECK(wrong == 0);
  // (both answers came up often)
  CHECK(fresh > 100 && old > 100);
}

TEST(emit_lower_walked_takes_a_set) {
  Walked walked;
  const auto first = [&](u32 v, std::initializer_list<Cond> known) {
    return walked.first(sh::ir::Value{v}, std::span<const Cond>(known.begin(), known.size()));
  };
  CHECK(first(1, {{3, true}, {1, false}}));
  // The same conditions in another order, and with a repeat: walked.
  CHECK(!first(1, {{1, false}, {3, true}, {1, false}}));
  // More conditions (fewer lanes): walked; another join: not.
  CHECK(!first(1, {{1, false}, {2, true}, {3, true}}));
  CHECK(first(2, {{1, false}, {3, true}}));
  // Fewer conditions (more lanes): new, and then it covers what it is part of.
  CHECK(first(1, {{3, true}}));
  CHECK(!first(1, {{3, true}, {0, true}}));
  // No condition: new once, then every walk from that join is old.
  CHECK(first(1, {}));
  CHECK(!first(1, {{0, false}}));
}
