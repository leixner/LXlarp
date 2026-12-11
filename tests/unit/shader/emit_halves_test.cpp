// Port of larp-shader emit/halves.rs's test: read_only_as_halves_with and
// computed_with_readers, which look values' readers up in Readers, answer
// as the full scans of every block they replaced, on a synthetic program
// whose values are read as halves, as floats, by compares and through moves.
#include <algorithm>
#include <cstring>
#include <set>
#include <string_view>
#include <variant>
#include <vector>

#include "check.h"
#include "larp/shader/emit/lower.h"
#include "larp/shader/gfx10_fields.h"
#include "larp/shader/ir.h"
#include "../../../src/shader/emit/lower_ext.h"
#include "../../../src/shader/emit/lower_impl.h"

using namespace larp;
namespace ir = larp::shader::ir;
namespace lw = larp::shader::emit::lower;
using larp::shader::gfx10::Operand;
using larp::shader::gfx10::Valu;

namespace {

bool reads_value(const ir::Inst& i, ir::Value v) {
  return std::any_of(i.reads.begin(), i.reads.end(), [&](const auto& r) { return r.second == v; });
}

// The scan before Readers: every use of `value` (through phis) reads one
// half of it as a half float.
bool old_read_only_as_halves(const ir::Program& p, ir::Value value) {
  bool used = false;
  std::set<ir::Value> seen{value};
  std::vector<ir::Value> todo{value};
  while (!todo.empty()) {
    const ir::Value v = todo.back();
    todo.pop_back();
    for (const auto& b : p.blocks) {
      for (const auto& phi : b.phis)
        if (std::find(phi.args.begin(), phi.args.end(), v) != phi.args.end() && seen.insert(phi.value).second)
          todo.push_back(phi.value);
      for (const auto& i : b.insts) {
        if (!reads_value(i, v)) continue;
        const auto ops = ir::operand_reads(p, i);
        std::vector<ir::Reg> regs;
        for (const auto& [reg, val] : i.reads)
          if (val == v && std::find(ops.begin(), ops.end(), reg) != ops.end()) regs.push_back(reg);
        if (regs.empty()) continue;
        used = true;
        const auto* valu = std::get_if<Valu>(&i.fields);
        if (valu == nullptr) return false;
        const std::string_view name = i.name();
        if (name == "v_cvt_f32_f16") continue;
        if (name == "v_fma_mix_f32" || name == "v_fma_mixlo_f16" || name == "v_fma_mixhi_f16") {
          for (usize k = 0; k < valu->src.size(); ++k) {
            const Operand& op = valu->src[k];
            if (op.kind == Operand::Vector &&
                std::find(regs.begin(), regs.end(), ir::Reg::v(op.code)) != regs.end() && (valu->opsel_hi >> k & 1) == 0)
              return false;
          }
          continue;
        }
        return false;
      }
    }
  }
  return used;
}

// The scan before Readers: `v` is computed with (not only moved or compared),
// through up to `depth` moves.
bool old_computed_with(const ir::Program& p, ir::Value v, u32 depth) {
  for (const auto& b : p.blocks) {
    for (const auto& i : b.insts) {
      if (!reads_value(i, v)) continue;
      const std::string_view name = i.name();
      const bool moves = name == "s_mov_b32" || name == "s_mov_b64" || name == "v_mov_b32" ||
                         name == "v_readfirstlane_b32" || name == "v_readlane_b32" || name == "v_writelane_b32" ||
                         name == "v_cndmask_b32";
      const bool sop_or_valu =
          std::holds_alternative<larp::shader::gfx10::fields::Sop>(i.fields) || std::holds_alternative<Valu>(i.fields);
      if (!sop_or_valu) continue;
      if (moves) {
        if (depth > 0 && std::any_of(i.writes.begin(), i.writes.end(),
                                     [&](const auto& w) { return old_computed_with(p, w.second, depth - 1); }))
          return true;
        continue;
      }
      if (!(name.starts_with("v_cmp") || name.starts_with("s_cmp"))) return true;
    }
  }
  return false;
}

ir::Program synthetic_program(usize groups) {
  std::vector<u32> words;
  for (usize g = 0; g < groups; ++g) {
    const u32 r = static_cast<u32>((g * 3) % 28), vr = 256 + r;
    words.push_back((0x3Fu << 25) | (r << 17) | (0x01 << 9));             // v_mov_b32 v[r], s0
    words.push_back((0x3Fu << 25) | ((r + 1) << 17) | (0x0B << 9) | vr);  // v_cvt_f32_f16 v[r+1], v[r]
    words.push_back((0x3Fu << 25) | (r << 17) | (0x01 << 9) | 1);         // v_mov_b32 v[r], s1
    words.push_back((0x03u << 25) | ((r + 2) << 17) | (r << 9) | vr);     // v_add_f32 v[r+2], v[r], v[r]
    words.push_back((0x3Fu << 25) | (r << 17) | (0x01 << 9) | 2);         // v_mov_b32 v[r], s2
    words.push_back((0x3Eu << 25) | (0x82u << 17) | (r << 9) | vr);       // v_cmp_eq_u32 v[r], v[r]
  }
  words.push_back(0xBF81'0000);
  std::vector<u8> code(words.size() * 4);
  std::memcpy(code.data(), words.data(), code.size());
  auto p = ir::build(code, false, 64);
  return p ? std::move(*p) : ir::Program{};
}

}  // namespace

TEST(emit_halves_readers_indexed_halves_and_computed_with_match_full_scan) {
  const ir::Program p = synthetic_program(24);
  REQUIRE(!p.blocks.empty());
  const auto readers = lw::Readers::from_program(p);
  bool ht = false, hf = false, ct = false, cf = false;
  usize wrong = 0;
  for (const auto& b : p.blocks) {
    for (const auto& inst : b.insts) {
      for (const auto& [reg, v] : inst.writes) {
        const bool oh = old_read_only_as_halves(p, v), nh = lw::read_only_as_halves_with(p, readers, v);
        if (oh != nh && wrong++ < 8) std::printf("  halves of value %u: %d, scan %d\n", v.id, nh, oh);
        ht |= nh, hf |= !nh;
        const bool oc = old_computed_with(p, v, 6), nc = lw::computed_with_readers(p, readers, v, 6);
        if (oc != nc && wrong++ < 8) std::printf("  computed_with value %u: %d, scan %d\n", v.id, nc, oc);
        ct |= nc, cf |= !nc;
      }
    }
  }
  CHECK(wrong == 0);
  CHECK(ht && hf && ct && cf);
}
