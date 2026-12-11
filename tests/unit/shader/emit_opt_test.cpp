// Port of larp-shader emit/bitcode/opt.rs's
// optimise_usage_and_write_are_deterministic_across_random_modules: 50
// seeded modules (both arms of a branch full of redundant arithmetic, casts,
// selects, loads and wave reads, duplicate phis, a loop, now and then a
// constant branch), each built twice, optimised with every pass, written:
// the same usage and the same bytes both times, and the unused function and
// constant table dropped. (The InstSet test reads opt.cpp's own table, which
// the C++ keeps inside it.)
#include <algorithm>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "larp/shader/emit/bitcode.h"
#include "larp/shader/emit/shader.h"

using namespace larp;
namespace bc = larp::shader::emit::bitcode;
using bc::Bin;
using bc::Cast;
using bc::Term;
using bc::V;

namespace {

bc::Module build_random_module(u64 seed) {
  u64 rng = seed ^ 0x517c'c1b7'2722'0a95ull;
  const auto next = [&] {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
  };
  bc::Module m;
  const auto void_t = m.void_ty();
  const auto i1t = m.int_ty(1);
  const auto i8t = m.int_ty(8);
  const auto i32t = m.int_ty(32);
  const auto f32t = m.float_ty();
  const auto bind_ty = m.named_struct("dx.types.ResBind", {i32t, i32t, i32t, i8t});
  const auto props_ty = m.named_struct("dx.types.ResourceProperties", {i32t, i32t});
  const auto ptr_i8 = m.ptr(i8t);
  const auto handle_ty = m.named_struct("dx.types.Handle", {ptr_i8});
  const auto res_ret = m.named_struct("dx.types.ResRet.i32", {i32t, i32t, i32t, i32t, i32t});

  const auto main_ty = m.func_ty(void_t, {});
  m.ptr(main_ty);
  (void)m.function("main", main_ty, std::nullopt, true);
  const auto fn = [&](const char* name, bc::Ty ty, bc::Attr attr) {
    m.ptr(ty);
    return m.function(name, ty, attr, false);
  };
  const V f_bind = fn("dx.op.createHandleFromBinding", m.func_ty(handle_ty, {i32t, bind_ty, i32t, i1t}), bc::Attr::ReadNone);
  const V f_ann = fn("dx.op.annotateHandle", m.func_ty(handle_ty, {i32t, handle_ty, props_ty}), bc::Attr::ReadNone);
  const V f_load = fn("dx.op.rawBufferLoad.i32", m.func_ty(res_ret, {i32t, handle_ty, i32t, i32t, i8t, i32t}), bc::Attr::ReadOnly);
  const V f_store = fn("dx.op.rawBufferStore.i32",
                       m.func_ty(void_t, {i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t}),
                       bc::Attr::NoUnwind);
  const V f_bin = fn("dx.op.binary.i32", m.func_ty(i32t, {i32t, i32t, i32t}), bc::Attr::ReadNone);
  const V f_wave = fn("dx.op.waveReadLaneFirst.i32", m.func_ty(i32t, {i32t, i32t}), bc::Attr::ReadOnly);
  // An unused function and an unused constant table, for the dead clean-up.
  (void)fn("dx.op.unusedHelper", m.func_ty(i32t, {i32t}), bc::Attr::ReadNone);
  const auto arr_ty = m.array(4, i32t);
  const V c0 = m.i32_const(0), c1 = m.i32_const(1), c2 = m.i32_const(2), c3 = m.i32_const(3);
  const V init[] = {c0, c1, c2, c3};
  const V tbl_init = m.aggregate(arr_ty, init);
  const V live_tbl = m.constant_global("live_tbl", tbl_init);
  (void)m.constant_global("dead_tbl", tbl_init);
  const V lds = m.global("lds", arr_ty, 3);

  const usize b_entry = m.new_block(), b_then = m.new_block(), b_else = m.new_block(), b_join = m.new_block(),
              b_loop = m.new_block(), b_exit = m.new_block();

  const V slot = m.i32_const(larp::shader::emit::shader::kSlotTables);
  const V space = m.i32_const(larp::shader::emit::shader::kRootCbvSpace);
  const V srv_cls = m.i8_const(0), uav_cls = m.i8_const(1);
  const V bind_srv_f[] = {slot, slot, space, srv_cls};
  const V bind_srv = m.aggregate(bind_ty, bind_srv_f);
  const V bind_uav_f[] = {c1, c1, space, uav_cls};
  const V bind_uav = m.aggregate(bind_ty, bind_uav_f);
  const V c11 = m.i32_const(11), c16 = m.i32_const(16);
  const V op_bind = m.i32_const(217), op_ann = m.i32_const(216), op_load = m.i32_const(139), op_store = m.i32_const(140),
          op_bin = m.i32_const(40), op_wave = m.i32_const(118);
  const V b_false = m.bool_const(false);
  const V props_f[] = {c11, c0};
  const V props = m.aggregate(props_ty, props_f);
  const V h_raw = m.call(b_entry, f_bind, {op_bind, bind_srv, slot, b_false});
  const V h_srv = m.call(b_entry, f_ann, {op_ann, h_raw, props});
  const V h_uav_raw = m.call(b_entry, f_bind, {op_bind, bind_uav, c1, b_false});
  const V h_uav = m.call(b_entry, f_ann, {op_ann, h_uav_raw, props});

  const V undef = m.undef(i32t);
  const V mask15 = m.i8_const(15);
  const V four = m.i32_const(4);
  std::vector<V> pool = {c0, c1, c2, c3};

  // Entry: fixed loads, arithmetic, branch facts (and, compares).
  for (u32 k = 0; k < 8; ++k) {
    const V off = m.i32_const(static_cast<u32>(next() % 4) * 4);
    const V r = m.call(b_entry, f_load, {op_load, h_srv, off, undef, mask15, four});
    pool.push_back(m.extract(b_entry, r, k % 4));
  }
  const V cmp_a = m.cmp(b_entry, bc::pred::kIult, pool[4], pool[5]);
  const V cmp_b = m.cmp(b_entry, bc::pred::kNe, pool[6], c0);
  const V cond = m.bin(b_entry, Bin::And, cmp_a, cmp_b);
  m.terminate(b_entry, Term::cond_br(cond, b_then, b_else));

  // Both arms: redundant arithmetic, opposite compares, selects, casts,
  // element reads, loads, wave reads.
  V branch_out[2] = {c0, c0};
  const usize arms[] = {b_then, b_else};
  for (usize bi = 0; bi < 2; ++bi) {
    const usize blk = arms[bi];
    std::vector<V> local = pool;
    for (u32 n = 0; n < 24; ++n) {
      const V a = local[next() % local.size()];
      const V b = local[next() % local.size()];
      V v{};
      switch (next() % 8) {
        case 0: v = m.bin(blk, Bin::Add, a, b); break;
        case 1: v = m.bin(blk, Bin::Xor, a, b); break;
        case 2: v = m.bin(blk, Bin::And, a, b); break;
        case 3: {
          const V f = m.cast(blk, Cast::Bitcast, a, f32t);
          v = m.cast(blk, Cast::Bitcast, f, i32t);
          break;
        }
        case 4: {
          const V c = m.cmp(blk, bc::pred::kIuge, pool[4], pool[5]);
          v = m.select(blk, c, a, b);
          break;
        }
        case 5: {
          const V off = m.i32_const(static_cast<u32>(next() % 4) * 4);
          const V r = m.call(blk, f_load, {op_load, h_srv, off, undef, mask15, four});
          v = m.extract(blk, r, 0);
          break;
        }
        case 6: v = m.call(blk, f_bin, {op_bin, a, b}); break;
        default: {
          const V p = m.element(blk, live_tbl, c1);
          v = m.load(blk, p);
          break;
        }
      }
      local.push_back(v);
    }
    const V last_v = local.back();
    const V w1 = m.call(blk, f_wave, {op_wave, last_v});
    const V w2 = m.call(blk, f_wave, {op_wave, last_v});
    const V sum = m.bin(blk, Bin::Add, w1, w2);
    if (bi == 0 && seed % 2 == 0) {
      const V p = m.element(blk, lds, c0);
      m.store(blk, p, sum);
    }
    branch_out[bi] = sum;
    m.terminate(blk, Term::br(b_join));
  }

  // Duplicate phis in the join, for the reuse pass.
  const V p1 = m.phi(b_join, i32t);
  const V p2 = m.phi(b_join, i32t);
  m.set_phi(p1, {{branch_out[0], b_then}, {branch_out[1], b_else}});
  m.set_phi(p2, {{branch_out[1], b_else}, {branch_out[0], b_then}});
  const V joined = m.bin(b_join, Bin::Add, p1, p2);
  // A constant branch on some seeds, for the pruning.
  if (seed % 3 == 0) {
    const V always = m.bool_const(true);
    m.terminate(b_join, Term::cond_br(always, b_loop, b_exit));
  } else {
    m.terminate(b_join, Term::br(b_loop));
  }

  // A loop: an induction phi and a read the loop does not change.
  const V l_phi = m.phi(b_loop, i32t);
  const V inv_r = m.call(b_loop, f_load, {op_load, h_srv, c0, undef, mask15, four});
  const V inv_v = m.extract(b_loop, inv_r, 0);
  const V l_next = m.bin(b_loop, Bin::Add, l_phi, inv_v);
  const V l_cmp = m.cmp(b_loop, bc::pred::kIult, l_next, c16);
  m.set_phi(l_phi, {{joined, b_join}, {l_next, b_loop}});
  m.terminate(b_loop, Term::cond_br(l_cmp, b_loop, b_exit));

  const V exit_phi = m.phi(b_exit, i32t);
  if (seed % 3 == 0)
    m.set_phi(exit_phi, {{joined, b_join}, {l_next, b_loop}});
  else
    m.set_phi(exit_phi, {{l_next, b_loop}});
  m.call(b_exit, f_store, {op_store, h_uav, c0, undef, exit_phi, exit_phi, exit_phi, exit_phi, mask15, four});
  m.terminate(b_exit, Term::ret());
  return m;
}

// The names of the bitcode's symbol table (VALUE_SYMTAB records, written
// unabbreviated).
std::vector<std::string> symbols(const std::vector<u8>& bc) {
  std::vector<std::string> names;
  if (bc.size() < 4) return names;
  usize pos = 32;  // past the magic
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
  std::vector<std::pair<u64, usize>> stack;
  while (pos + 2 <= bc.size() * 8) {
    const usize width = stack.empty() ? 2 : stack.back().second;
    const u64 abbrev = read(width);
    if (abbrev == 0) {
      pos = (pos + 31) / 32 * 32;
      if (stack.empty()) break;
      stack.pop_back();
    } else if (abbrev == 1) {
      const u64 id = vbr(8);
      const auto w = static_cast<usize>(vbr(4));
      pos = (pos + 31) / 32 * 32;
      (void)read(32);
      stack.emplace_back(id, w);
    } else if (abbrev == 3) {
      const u64 code = vbr(6);
      const auto n = static_cast<usize>(vbr(6));
      std::string s;
      for (usize i = 0; i < n; ++i) {
        const u64 op = vbr(6);
        if (i > 0) s += static_cast<char>(op);
      }
      if (!stack.empty() && stack.back().first == 14 && code == 1) names.push_back(s);
    } else {
      break;
    }
  }
  return names;
}

}  // namespace

TEST(emit_opt_optimise_usage_and_write_are_deterministic_across_random_modules) {
  usize wrong = 0;
  for (u64 seed = 0; seed < 50; ++seed) {
    bc::Module m1 = build_random_module(seed), m2 = build_random_module(seed);
    m1.optimise(bc::opt::kAll);
    m2.optimise(bc::opt::kAll);
    const bool same_usage = m1.usage() == m2.usage();
    m1.single_latches();
    m2.single_latches();
    const auto b1 = m1.write(), b2 = m2.write();
    const bool written = b1.has_value() && b2.has_value() && !m1.failed();
    const bool same = written && *b1 == *b2;
    const bool magic = written && b1->size() >= 4 && (*b1)[0] == 'B' && (*b1)[1] == 'C' && (*b1)[2] == 0xC0 &&
                       (*b1)[3] == 0xDE;
    bool dropped = false;
    if (written) {
      const auto names = symbols(*b1);
      // (the symbol table is read: the used functions are in it)
      dropped = std::ranges::find(names, "dx.op.rawBufferStore.i32") != names.end() &&
                std::ranges::find(names, "dx.op.unusedHelper") == names.end() &&
                std::ranges::find(names, "dead_tbl") == names.end();
    }
    if (!(same_usage && same && magic && dropped) && wrong++ < 8)
      std::printf("  seed %llu: usage %d, bytes %d, magic %d, dropped %d\n", static_cast<unsigned long long>(seed),
                  same_usage, same, magic, dropped);
  }
  CHECK(wrong == 0);
}
