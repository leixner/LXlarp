// Port of larp-shader emit/alike.rs's tests: which branches the whole
// console wave takes together, and where a value is alike in every lane,
// on two small wave64 programs (a first-lane read behind a branch on a lane
// mask; a ballot, a mask operation's SCC and a first-lane read followed
// through a plain and a DPP move).
#include <algorithm>
#include <cstring>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "check.h"
#include "larp/shader/emit/alike.h"
#include "larp/shader/gfx10.h"
#include "larp/shader/gfx10_sp3.h"
#include "larp/shader/ir.h"
#include "larp/shader/structure.h"

using namespace larp;
namespace sh = larp::shader;
namespace ir = larp::shader::ir;
namespace alike = larp::shader::emit::alike;

namespace {

// Synthetic GFX10 words. Scalar operand codes: s0-s105, vcc 106, exec 126,
// the integers 0-64 from 128; a VGPR as a VALU source from 256.
constexpr u32 sop1(u32 op, u32 sdst, u32 ssrc0) { return 0xBE80'0000 | sdst << 16 | op << 8 | ssrc0; }
constexpr u32 sop2(u32 op, u32 sdst, u32 ssrc0, u32 ssrc1) { return 0x8000'0000 | op << 23 | sdst << 16 | ssrc1 << 8 | ssrc0; }
constexpr u32 sopc(u32 op, u32 ssrc0, u32 ssrc1) { return 0xBF00'0000 | op << 16 | ssrc1 << 8 | ssrc0; }
// A branch from `at` to `to` (byte offsets).
constexpr u32 sopp_branch(u32 op, u32 at, u32 to) { return 0xBF80'0000 | op << 16 | ((to - at - 4) / 4); }
constexpr u32 vop1(u32 op, u32 vdst, u32 src0) { return 0x7E00'0000 | vdst << 17 | op << 9 | src0; }
constexpr u32 vopc(u32 op, u32 src0, u32 vsrc1) { return 0x7C00'0000 | op << 17 | vsrc1 << 9 | src0; }
constexpr u32 VCC = 106;
constexpr u32 EXEC_LO = 126;
// src0 of a VOP1 word followed by a DPP word.
constexpr u32 DPP = 0xFA;
constexpr u32 integer(u32 n) { return 128 + n; }
constexpr u32 v(u32 n) { return 256 + n; }
constexpr u32 S_MOV_B32 = 0x03;
constexpr u32 S_BCNT1_I32_B64 = 0x10;
constexpr u32 S_AND_SAVEEXEC_B64 = 0x24;
constexpr u32 S_AND_B64 = 0x0f;
constexpr u32 S_OR_B64 = 0x11;
constexpr u32 S_CMP_EQ_U32 = 0x06;
constexpr u32 S_ENDPGM = 0xBF81'0000;
constexpr u32 S_CBRANCH_SCC1 = 0x05;
constexpr u32 S_CBRANCH_EXECZ = 0x08;
constexpr u32 V_MOV_B32 = 0x01;
constexpr u32 V_READFIRSTLANE_B32 = 0x02;
constexpr u32 V_CMP_EQ_U32 = 0xc2;
constexpr u32 V_CMP_GT_U32 = 0xc4;

struct Analysed {
  ir::Program p;
  sh::structure::Structured st;
  alike::Alike a;
};

// `words` (checked to decode as `listing`) as a wave64 program, structured
// and analysed; `own` the program's own first-lane reads.
template <class Own>
std::optional<Analysed> analysed(const std::vector<u32>& words, const std::vector<std::string>& listing, Own&& own) {
  std::vector<u8> code(words.size() * 4);
  std::memcpy(code.data(), words.data(), code.size());
  const auto decoded = sh::gfx10::decode(code);
  if (!decoded) return std::nullopt;
  std::vector<std::string> text;
  for (const auto& i : *decoded) text.push_back(sh::gfx10::text(i, true));
  if (text != listing) {
    for (const auto& t : text) std::printf("  %s\n", t.c_str());
    return std::nullopt;
  }
  auto p = ir::build(code, true, 8);
  if (!p) return std::nullopt;
  auto st = sh::structure::structure(*p);
  if (!st) return std::nullopt;
  const std::vector<ir::Value> owned = own(*p);
  auto a = alike::find(*p, *st, owned);
  if (!a) return std::nullopt;
  return Analysed{std::move(*p), std::move(*st), std::move(*a)};
}

// The block that starts at `offset`. A miss fails the test, as the Rust's unwrap() does, instead of handing a
// sentinel on to checks that might pass with it.
usize block_at(const ir::Program& p, usize offset) {
  for (usize b = 0; b < p.blocks.size(); ++b)
    if (p.blocks[b].offset == offset) return b;
  std::printf("  no block starts at %#zx\n", static_cast<size_t>(offset));
  CHECK(!"block_at: no such block");
  return ~usize{0};
}

// The value the instruction at `offset` writes to `reg`.
ir::Value written(const ir::Program& p, usize offset, ir::Reg reg) {
  for (const auto& b : p.blocks)
    for (const auto& i : b.insts)
      if (i.machine.offset == offset)
        if (const auto w = i.write(reg)) return *w;
  // As block_at: a miss fails the test.
  std::printf("  nothing at %#zx writes the register\n", static_cast<size_t>(offset));
  CHECK(!"written: no such write");
  return ir::Value{~0u};
}

std::vector<ir::Value> none(const ir::Program&) { return {}; }

}  // namespace

// A first-lane read behind a branch on a lane mask makes the scalar that a
// later branch (around a block where the halves must meet) goes by: the
// halves cannot vote on that scalar branch, so the lane-mask branch around
// the read is the one to take by the whole wave. Where every lane runs the
// read, the scalar branch is the wave's already.
TEST(emit_alike_branches_around_widen_the_lane_branch_around_a_scalar_branch_maker) {
  const auto behind = analysed(
      {sop1(S_MOV_B32, 4, integer(0)), vopc(V_CMP_GT_U32, integer(4), 0), sop1(S_AND_SAVEEXEC_B64, 0, VCC),
       sopp_branch(S_CBRANCH_EXECZ, 0x0c, 0x14), vop1(V_READFIRSTLANE_B32, 4, v(0)), sop2(S_OR_B64, EXEC_LO, EXEC_LO, 0),
       sopc(S_CMP_EQ_U32, 4, integer(0)), sopp_branch(S_CBRANCH_SCC1, 0x1c, 0x24), vop1(V_MOV_B32, 1, integer(0)),
       S_ENDPGM},
      {"s_mov_b32 s4, 0", "v_cmp_gt_u32 vcc, 4, v0", "s_and_saveexec_b64 s[0:1], vcc", "s_cbranch_execz label_0014",
       "v_readfirstlane_b32 s4, v0", "s_or_b64 exec, exec, s[0:1]", "s_cmp_eq_u32 s4, 0", "s_cbranch_scc1 label_0024",
       "v_mov_b32 v1, 0", "s_endpgm"},
      none);
  REQUIRE(behind.has_value());
  {
    const auto& [p, st, a] = *behind;
    const usize lanes = block_at(p, 0), read = block_at(p, 0x10), scalar = block_at(p, 0x14), need = block_at(p, 0x20);
    // (the shape the test is about: a lane-mask branch around the read, and
    // a branch on a scalar the lanes do not hold alike around `need`)
    CHECK(st.wave_any[lanes].has_value() && !a.together[lanes] && !a.all[read]);
    CHECK(!st.wave_any[scalar].has_value() && !a.together[scalar]);
    CHECK(!a.holds(written(p, 0x10, ir::Reg::s(4)), read));
    const usize needs[] = {need};
    CHECK(a.branches_around(p, st, needs) == std::optional<std::vector<usize>>(std::vector<usize>{lanes}));
  }
  const auto together = analysed(
      {vop1(V_READFIRSTLANE_B32, 4, v(0)), vopc(V_CMP_GT_U32, integer(4), 0), sop1(S_AND_SAVEEXEC_B64, 0, VCC),
       sopp_branch(S_CBRANCH_EXECZ, 0x0c, 0x14), vop1(V_MOV_B32, 2, integer(1)), sop2(S_OR_B64, EXEC_LO, EXEC_LO, 0),
       sopc(S_CMP_EQ_U32, 4, integer(0)), sopp_branch(S_CBRANCH_SCC1, 0x1c, 0x24), vop1(V_MOV_B32, 1, integer(0)),
       S_ENDPGM},
      {"v_readfirstlane_b32 s4, v0", "v_cmp_gt_u32 vcc, 4, v0", "s_and_saveexec_b64 s[0:1], vcc",
       "s_cbranch_execz label_0014", "v_mov_b32 v2, 1", "s_or_b64 exec, exec, s[0:1]", "s_cmp_eq_u32 s4, 0",
       "s_cbranch_scc1 label_0024", "v_mov_b32 v1, 0", "s_endpgm"},
      none);
  REQUIRE(together.has_value());
  const auto& [p, st, a] = *together;
  CHECK(a.together[block_at(p, 0x14)]);
  const usize needs[] = {block_at(p, 0x20)};
  CHECK(a.branches_around(p, st, needs) == std::optional<std::vector<usize>>(std::vector<usize>{}));
}

// The other values `rule` takes as alike only where every lane stands: a
// ballot (at the writer of the mask it counts) and the SCC of a mask
// operation; a first-lane read followed through a plain VALU operation of
// it, but not through a DPP one, which (as a lane's own first-lane read) is
// alike nowhere and marks nothing.
TEST(emit_alike_makers_are_where_rule_needs_the_wave_together) {
  const std::vector<u32> words = {
      vopc(V_CMP_GT_U32, integer(4), 0), sop1(S_AND_SAVEEXEC_B64, 0, VCC), sopp_branch(S_CBRANCH_EXECZ, 0x08, 0x28),
      vopc(V_CMP_EQ_U32, integer(0), 1), sop1(S_BCNT1_I32_B64, 4, VCC), sop2(S_AND_B64, 6, VCC, EXEC_LO),
      vop1(V_READFIRSTLANE_B32, 5, v(0)), vop1(V_MOV_B32, 3, 5),
      // (DPP: row_shr:1 of v3, every row and bank)
      vop1(V_MOV_B32, 2, DPP), 0xFF01'1103, sop2(S_OR_B64, EXEC_LO, EXEC_LO, 0), S_ENDPGM};
  const std::vector<std::string> listing = {
      "v_cmp_gt_u32 vcc, 4, v0",     "s_and_saveexec_b64 s[0:1], vcc", "s_cbranch_execz label_0028",
      "v_cmp_eq_u32 vcc, 0, v1",     "s_bcnt1_i32_b64 s4, vcc",        "s_and_b64 s[6:7], vcc, exec",
      "v_readfirstlane_b32 s5, v0",  "v_mov_b32 v3, s5",               "v_mov_b32 v2, v3 row_shr:1",
      "s_or_b64 exec, exec, s[0:1]", "s_endpgm"};
  const auto makers = [](const Analysed& x, ir::Value val) {
    std::vector<bool> made(x.p.blocks.size(), false);
    std::set<ir::Value> seen;
    x.a.makers(x.p, x.st, val, made, seen);
    std::vector<usize> out;
    for (usize b = 0; b < made.size(); ++b)
      if (made[b]) out.push_back(b);
    return out;
  };
  const auto x = analysed(words, listing, none);
  REQUIRE(x.has_value());
  const usize inside = block_at(x->p, 0x0c);
  CHECK(!x->a.all[inside]);
  const ir::Value count = written(x->p, 0x10, ir::Reg::s(4));
  const ir::Value scc = written(x->p, 0x14, ir::Reg::scc());
  const ir::Value first = written(x->p, 0x18, ir::Reg::s(5));
  const ir::Value copy = written(x->p, 0x1c, ir::Reg::v(3));
  for (const ir::Value val : {count, scc, first, copy}) {
    CHECK(!x->a.holds(val, inside));
    CHECK(makers(*x, val) == std::vector<usize>{inside});
  }
  const ir::Value shifted = written(x->p, 0x20, ir::Reg::v(2));
  CHECK(!x->a.holds(shifted, inside));
  CHECK(makers(*x, shifted).empty());
  // The first-lane read as the program's own: alike nowhere, marking nothing.
  const auto y = analysed(words, listing,
                          [](const ir::Program& p) { return std::vector<ir::Value>{written(p, 0x18, ir::Reg::s(5))}; });
  REQUIRE(y.has_value());
  CHECK(makers(*y, written(y->p, 0x18, ir::Reg::s(5))).empty());
}
