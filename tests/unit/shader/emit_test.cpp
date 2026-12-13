// The emit leaf modules on small inputs: a module's bitcode and the calls
// that fail where the Rust panics, a sampler's words, an empty container. The
// modules as a whole are checked against the Rust by `refdiff emit`.
#include <array>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "check.h"
#include "larp/core/hash.h"
#include "larp/shader/emit/bitcode.h"
#include "larp/shader/emit/container.h"
#include "larp/shader/emit/emit.h"
#include "larp/shader/emit/exchange.h"
#include "larp/shader/emit/sampler.h"
#include "larp/shader/emit/mesh_link.h"

using namespace larp;
namespace bc = larp::shader::emit::bitcode;
namespace ct = larp::shader::emit::container;

namespace {
std::string_view hash_of(std::span<const u8> b, std::array<char, 32>& hex) {
  hex = to_hex(blake3_128(b));
  return {hex.data(), hex.size()};
}
}  // namespace

// Independent forward propagation of all banks that could be live on
// entry. Include cycles, diamonds and paths through empty blocks.
TEST(emit_exchange_schedule) {
  using shader::emit::exchange::schedule;
  usize checked = 0;
  for (unsigned edges = 0; edges < 512; ++edges) {
    std::vector<std::vector<usize>> preds(3);
    for (usize j = 0; j < 9; ++j) {
      if (edges & (1u << j)) preds[j / 3].push_back(j % 3);
    }
    for (unsigned code = 0; code < 27; ++code) {
      std::array<usize, 3> counts{code % 3, (code / 3) % 3, code / 9};
      const auto plan = schedule(preds, counts);
      std::array<unsigned, 3> live{};
      for (unsigned round = 0; round < 4; ++round) {
        for (usize i = 0; i < 3; ++i) {
          for (const auto b : preds[i]) {
            if (!counts[b]) live[i] |= live[b];
            else live[i] |= 1u << (plan[b].first ^ ((counts[b] - 1) & 1));
          }
        }
      }
      for (usize i = 0; i < 3; ++i) {
        if (!counts[i]) continue;
        CHECK(plan[i].first < 2);
        CHECK(plan[i].fence == ((live[i] & (1u << plan[i].first)) != 0));
      }
      ++checked;
    }
  }
  CHECK(checked == 13824);
  const std::array<usize, 4> counts{1, 1, 2, 3};
  const auto straight = schedule({{}, {0}, {1}, {2}}, counts);
  for (const auto c : straight) CHECK(!c.fence);
  const auto invalid = schedule({{}, {0}, {4}, {2}}, counts);
  for (const auto c : invalid) CHECK(c.fence);
}

TEST(emit_constant_pages) {
  namespace p = shader::emit::constant_pages;
  CHECK(shader::emit::parse_shader_opt("pages") == (shader::emit::parse_shader_opt("combined") | shader::emit::kOptPages));
  CHECK(!(shader::emit::parse_shader_opt("combined") & shader::emit::kOptPages));
  CHECK(p::count(65535) == 0 && p::count(65536) == 1 && p::count(98304) == 2);
  CHECK(p::count(174ull << 20) == 5567 && p::count(~u64{0}) == p::kCount);
  CHECK(p::mark(0, 0) == 0 && p::mark(2047, 1) == (p::kTag | 2047));
  CHECK(p::mark(2048, 1) == 2048 && p::mark(2048, 2) == (p::kTag | 2048));
  CHECK(p::mark(1u << 24, p::kCount) == (1u << 24));
}

TEST(emit_bitcode_module) {
  bc::Module m;
  const bc::Ty i32t = m.int_ty(32);
  CHECK(m.int_ty(32) == i32t && m.int_ty(1) != i32t);
  const bc::Ty fn = m.func_ty(m.void_ty(), {});
  const bc::V main = m.function("main", fn, std::nullopt, true);
  CHECK(m.function("main", i32t, bc::Attr::ReadNone, false) == main);
  const bc::V one = m.i32_const(1);
  CHECK(m.i32_const(1) == one && m.int_value(one) == std::optional<i64>(1));
  CHECK(m.int_value(m.i32_const(0xffff'ffffu)) == std::optional<i64>(-1));
  CHECK(m.int_value(m.bool_const(true)) == std::optional<i64>(-1) && !m.int_value(m.f32_const(0)));
  const usize entry = m.new_block();
  const usize exit = m.new_block();
  const bc::V sum = m.bin(entry, bc::Bin::Add, one, one);
  CHECK(sum == bc::V::inst(0) && m.type_of(sum) == i32t);
  const bc::V phi = m.phi(exit, i32t);
  m.set_phi(phi, {{sum, entry}});
  m.bin(exit, bc::Bin::Xor, phi, sum);
  CHECK(!m.term(entry));
  // Unterminated: nothing is written.
  CHECK(!m.write() && !m.failed());
  m.terminate(entry, bc::Term::br(exit));
  m.terminate(exit, bc::Term::ret());
  CHECK(m.term(entry) == std::optional(bc::Term::br(exit)));
  const auto bytes = m.write();
  REQUIRE(bytes.has_value());
  CHECK(bytes->size() % 4 == 0 && bytes->size() > 4);
  CHECK((*bytes)[0] == 'B' && (*bytes)[1] == 'C' && (*bytes)[2] == 0xC0 && (*bytes)[3] == 0xDE);
  m.single_latches();
  CHECK(m.write() == bytes);

  CHECK(bc::signed_vbr(0) == 0 && bc::signed_vbr(3) == 6 && bc::signed_vbr(-3) == 7);
  CHECK(bc::signed_vbr(std::numeric_limits<i64>::min()) == 1);
}

TEST(emit_bitcode_failures) {
  // A value read before it is made, outside a phi.
  bc::Module m;
  const bc::Ty i32t = m.int_ty(32);
  m.function("main", m.func_ty(m.void_ty(), {}), std::nullopt, true);
  const usize a = m.new_block();
  const usize b = m.new_block();
  const bc::V later = m.bin(b, bc::Bin::Add, m.i32_const(1), m.i32_const(2));
  m.bin(a, bc::Bin::Add, later, later);
  m.terminate(a, bc::Term::br(b));
  m.terminate(b, bc::Term::ret());
  CHECK(!m.failed() && !m.write());

  // Calls the Rust panics on.
  bc::Module n;
  const usize block = n.new_block();
  CHECK(!n.failed());
  n.load(block, n.i32_const(0));
  CHECK(n.failed() && !n.write());
  bc::Module o;
  o.aggregate(i32t, std::array{bc::V::inst(0)});
  CHECK(o.failed());
  bc::Module p;
  p.terminate(3, bc::Term::ret());
  CHECK(p.failed());
  // No blocks at all.
  CHECK(!bc::Module().write());
}

TEST(emit_sampler_words) {
  using shader::emit::StaticSampler;
  const StaticSampler s = StaticSampler::from_words({0, 0, 0, 0});
  CHECK(s.filter == 0 && s.address == (std::array<u32, 3>{1, 1, 1}) && s.max_anisotropy == 1 && s.comparison == 1);
  CHECK(s.border == 0 && s.mip_lod_bias == 0.0f && s.min_lod == 0.0f && s.max_lod == 0.0f);
  // Linear everywhere with a linear mip filter, clamp, LODs 1 to 2.5, bias -0.5, opaque white.
  const StaticSampler t = StaticSampler::from_words(
      {2u | 2u << 3 | 2u << 6 | 7u << 9, 0x100u | 0x280u << 12, 0x3f80u | 1u << 20 | 1u << 22 | 2u << 26, 2u << 30});
  CHECK(t.filter == 0x15 && t.address == (std::array<u32, 3>{3, 3, 3}) && t.max_anisotropy == 16);
  CHECK(t.min_lod == 1.0f && t.max_lod == 2.5f && t.mip_lod_bias == -0.5f && t.border == 2);
  CHECK(s != t && t == t);
  // Anisotropic, maximum reduction.
  CHECK(StaticSampler::from_words({2u << 29, 0, 2u << 20, 3u << 30}).filter == (0x55u | 3u << 7));
}

TEST(emit_pairs) {
  bc::Module m;
  const bc::Ty i32t = m.int_ty(32);
  const bc::Ty void_t = m.void_ty();
  m.function("main", m.func_ty(void_t, {}), std::nullopt, true);
  const bc::Ty lane_ty = m.func_ty(i32t, {i32t});
  m.ptr(lane_ty);
  const bc::V lane_fn = m.function("dx.op.waveGetLaneIndex", lane_ty, bc::Attr::ReadOnly, false);
  const bc::Ty store_ty = m.func_ty(void_t, {i32t, i32t});
  m.ptr(store_ty);
  const bc::V store_fn = m.function("dx.op.bufferStore.i32", store_ty, std::nullopt, false);
  const usize entry = m.new_block();
  const bc::V lane = m.call(entry, lane_fn, {m.i32_const(111)});
  const bc::V twice = m.bin(entry, bc::Bin::Add, lane, lane);
  m.call(entry, store_fn, {m.i32_const(69), twice});
  m.terminate(entry, bc::Term::ret());
  CHECK(m.dx_code(lane.index) == std::optional<i64>(111) && !m.dx_code(twice.index));
  const auto before = m.write();
  REQUIRE(before.has_value());
  // Every lane stores for itself: the sum and the store are made twice.
  bc::Module paired = m;
  CHECK(paired.pair_lanes(std::nullopt) == nullptr && !paired.failed());
  const auto after = paired.write();
  REQUIRE(after.has_value());
  CHECK(after->size() > before->size());

  // Group memory other than the counter's is refused, the module untouched.
  bc::Module shared = m;
  const bc::V lds = shared.global("lds", shared.array(4, i32t), 3);
  const auto with_lds = shared.write();
  const char* why = shared.pair_lanes(std::nullopt);
  REQUIRE(why != nullptr);
  CHECK(std::string_view(why) == "lane pairs: thread-group memory" && !shared.failed());
  CHECK(shared.write() == with_lds);
  CHECK(shared.pair_lanes(bc::Module::Counter{lds, 1, 2}) == nullptr && !shared.failed());
  CHECK(shared.write().has_value());

  // Where the Rust panics: a counter that is no value of the module.
  bc::Module bad = m;
  CHECK(std::string_view(bad.pair_lanes(bc::Module::Counter{bc::V::global(9), 0, 0})) == bc::kPairsPanicked);
  CHECK(bad.failed() && !bad.write());

  bc::Func f{"dx.op.waveActiveBallot", {}, bc::Attr::NoUnwind, false};
  CHECK(bc::effect(f) == bc::Effect::Lanes);
  f.name = "dx.op.cbufferLoadLegacy.f32";
  f.attr = bc::Attr::ReadOnly;
  CHECK(bc::effect(f) == bc::Effect::Pure);
  f.name = "dx.op.bufferLoad.i32";
  CHECK(bc::effect(f) == bc::Effect::Reads);
  f.attr = std::nullopt;
  CHECK(bc::effect(f) == bc::Effect::Writes);
}

TEST(emit_container_sdk_layout) {
  // A scalar followed by a triple sharing row 0, in declaration order.
  const std::array<ct::SigElement, 2> fields{{
      {"TEXCOORD", 4, 0, 9, 2, 0, 3, 1, 1},
      {"TEXCOORD", 1, 0, 9, 2, 0, 0, 3, 7},
  }};
  const auto sig = ct::signature(fields, true, true);
  REQUIRE(sig.size() >= 72);
  CHECK(sig[16] == 4 && sig[32] == 8 && sig[48] == 1 && sig[64] == 7);
  ct::Psv p{};
  p.inputs = fields;
  const auto bytes = ct::psv(p, true);
  // Runtime info, no bindings, 20 bytes of strings, two indices.
  REQUIRE(bytes.size() == 128);
  CHECK(bytes[56] == 20 && bytes[61] == 'T' && bytes[70] == 'T');
  CHECK(bytes[96] == 1 && bytes[112] == 10);
}

TEST(emit_container_empty) {
  std::array<char, 32> hex{};
  // The Rust's bytes (refdiff-rs `emit container`).
  const auto dxbc = ct::build({});
  CHECK(dxbc.size() == 32 && hash_of(dxbc, hex) == "4986a51e679d513dec55b1a35245c0e0");
  const auto sig = ct::signature({}, true);
  CHECK(sig.size() == 8 && hash_of(sig, hex) == "359b3a33700aa9a3ceefc8e09343d242");
  ct::SigElement e;
  e.cols = 3;
  CHECK(ct::mesh_output_bytes(std::array{e}, {}, 33, 0) == 4 * 3 * 64);
}

// Module::existing_dx_op (bitcode.rs at 06c7b857): a `dx.op.` function already
// declared with exactly that signature, and nothing made when there is none.
TEST(emit_bitcode_existing_dx_op) {
  bc::Module m;
  const bc::Ty i32t = m.int_ty(32);
  const bc::Ty f32t = m.float_ty();
  const bc::V one = m.i32_const(1);
  const bc::V half = m.f32_const(0x3f00'0000);
  const bc::V args[] = {one, half};
  CHECK(!m.existing_dx_op("thing", f32t, i32t, args));
  const bc::V made = m.function("dx.op.thing", m.func_ty(f32t, {i32t, i32t, f32t}), bc::Attr::ReadNone, false);
  CHECK(m.existing_dx_op("thing", f32t, i32t, args) == std::optional<bc::V>(made));
  // Another return type, opcode type, argument count or argument type: none.
  CHECK(!m.existing_dx_op("thing", i32t, i32t, args));
  CHECK(!m.existing_dx_op("thing", f32t, f32t, args));
  CHECK(!m.existing_dx_op("thing", f32t, i32t, std::span<const bc::V>(args, 1)));
  const bc::V swapped[] = {half, one};
  CHECK(!m.existing_dx_op("thing", f32t, i32t, swapped));
  CHECK(!m.existing_dx_op("other", f32t, i32t, args));
  // A name past the Rust's 64-byte buffer goes the same way.
  const std::string name(80, 'n');
  CHECK(!m.existing_dx_op(name, f32t, i32t, args));
  const bc::V far = m.function("dx.op." + name, m.func_ty(f32t, {i32t, i32t, f32t}), std::nullopt, false);
  CHECK(m.existing_dx_op(name, f32t, i32t, args) == std::optional<bc::V>(far));
}

TEST(emit_fuse_consecutive_branches) {
  for (int mode = 0; mode < 5; ++mode) {
    bc::Module m;
    const auto word = m.int_ty(32);
    const auto empty = m.void_ty();
    m.function("main", m.func_ty(empty, {}), std::nullopt, true);
    const auto input = m.function("input", m.func_ty(word, {}), bc::Attr::ReadNone, false);
    const auto output = m.function("output", m.func_ty(empty, {word}), bc::Attr::NoUnwind, false);
    for (usize i = 0; i < 7; ++i) m.new_block();
    const auto x = m.call(0, input, {});
    const auto one = m.i32_const(1);
    const auto pred = m.cmp(0, bc::pred::kSgt, x, one);
    m.terminate(0, bc::Term::cond_br(pred, 1, 2));
    const auto left = m.bin(1, bc::Bin::Add, x, one);
    m.terminate(1, bc::Term::br(3));
    m.terminate(2, bc::Term::br(3));
    const auto joined = m.phi(3, word);
    m.set_phi(joined, {{left, 1}, {one, 2}});
    if (mode == 1) m.call(3, output, {joined});
    const auto y = m.bin(3, bc::Bin::Xor, mode == 2 ? joined : x, one);
    m.terminate(3, bc::Term::cond_br(mode == 3 ? m.cmp(3, bc::pred::kSlt, x, one) : pred, 4, 5));
    const auto result = m.bin(4, bc::Bin::Add, y, one);
    m.terminate(4, bc::Term::br(6));
    m.terminate(5, bc::Term::br(6));
    const auto last = m.phi(6, word);
    m.set_phi(last, {{result, 4}, {one, 5}});
    m.call(6, output, {m.bin(6, bc::Bin::Add, joined, last)});
    m.terminate(6, bc::Term::ret());
    m.optimise(bc::opt::kModule | (mode == 4 ? 0u : larp::shader::emit::kOptFuse));
    CHECK(!m.failed());
    CHECK(m.term(1) == bc::Term::br(mode == 0 ? 6 : 3));
    CHECK(m.write().has_value());
  }
}

TEST(emit_mesh_column_packing) {
  const auto build = [](bool pixel, u8 col, bool pack, bool skip) {
    bc::Module m;
    const auto word = m.int_ty(32);
    const auto empty = m.void_ty();
    m.function("main", m.func_ty(empty, {}), std::nullopt, true);
    const auto fn = m.function(pixel ? "dx.op.loadInput.i32" : "dx.op.storeVertexOutput.i32",
                               m.func_ty(pixel ? word : empty, {word, word, word, m.int_ty(8)}),
                               bc::Attr::NoUnwind, false);
    m.new_block();
    const auto code = m.i32_const(pixel ? 4 : 171);
    const auto zero = m.i32_const(0);
    for (u8 i = 0; i < 4; ++i) (void)m.i8_const(i);
    if (!skip) m.call(0, fn, {code, zero, zero, m.i8_const(col)});
    m.terminate(0, bc::Term::ret());
    if (pack && !bc::remap_signature(m, std::array{0u}, pixel, std::array<u8, 1>{11})) return std::vector<u8>{};
    m.optimise(bc::opt::kModule);
    return m.write().value();
  };
  CHECK(build(true, 2, true, false).empty());
  CHECK(build(false, 2, true, false) == build(false, 2, false, true));
  for (bool pixel : {false, true}) {
    CHECK(!build(pixel, 3, true, false).empty());
    CHECK(build(pixel, 3, true, false) == build(pixel, 2, false, false));
    CHECK(build(pixel, 1, true, false) == build(pixel, 1, false, false));
  }
}

TEST(emit_defer_values) {
  const auto build = [](int mode, bool enabled, bool expected) {
    bc::Module m;
    const auto word = m.int_ty(32);
    const auto empty = m.void_ty();
    m.function("main", m.func_ty(empty, {}), std::nullopt, true);
    const auto input = m.function("input", m.func_ty(word, {}), bc::Attr::ReadNone, false);
    const auto output = m.function("output", m.func_ty(empty, {word}), bc::Attr::NoUnwind, false);
    const auto wave = m.function("dx.op.waveReadLaneFirst.i32", m.func_ty(word, {word}), bc::Attr::NoUnwind, false);
    for (int i = 0; i < 4; ++i) m.new_block();
    const auto x = m.call(0, input, {});
    const auto one = m.i32_const(1);
    const auto test = m.cmp(0, bc::pred::kSgt, x, one);
    const usize at = expected ? 1 : 0;
    // Moving this sum would keep two inputs live instead of one result.
    const auto rhs = mode == 5
        ? m.call(0, m.function("second", m.func_ty(word, {}), bc::Attr::ReadNone, false), {})
        : one;
    const auto y = m.bin(at, bc::Bin::Add, x, rhs);
    const auto z = mode == 2 ? m.call(at, wave, {y}) : m.bin(at, bc::Bin::Xor, y, one);
    m.terminate(0, bc::Term::cond_br(test, 1, 2));
    m.call(1, output, {z});
    if (mode == 3) m.terminate(1, bc::Term::cond_br(m.cmp(1, bc::pred::kEq, z, x), 1, 3));
    else m.terminate(1, bc::Term::br(3));
    if (mode == 1) m.call(2, output, {z});
    m.terminate(2, bc::Term::br(3));
    if (mode == 4) {
      const auto joined = m.phi(3, word);
      m.set_phi(joined, {{one, 1}, {z, 2}});
      m.call(3, output, {joined});
    }
    m.terminate(3, bc::Term::ret());
    m.optimise(bc::opt::kModule | (enabled ? larp::shader::emit::kOptDefer : 0u));
    return m.write();
  };
  for (int mode = 0; mode <= 5; ++mode) {
    const auto actual = build(mode, true, false);
    REQUIRE(actual.has_value());
    CHECK(actual == build(mode, false, mode == 0));
    if (mode == 0) CHECK(actual != build(mode, false, false));
  }
}

TEST(emit_dynamic_smem_ranges) {
  const auto build = [](u32 stride, bool bounded, bool enabled, bool expected) {
    bc::Module m;
    const auto word = m.int_ty(32);
    const auto empty = m.void_ty();
    const auto result = m.named_struct("words", {word, word, word, word});
    m.function("main", m.func_ty(empty, {}), std::nullopt, true);
    const auto input = m.function("input", m.func_ty(word, {}), bc::Attr::ReadNone, false);
    const auto read = m.function("dx.op.rawBufferLoad.f32",
        m.func_ty(result, {word, word, word, word, m.int_ty(8), word}), bc::Attr::ReadOnly, false);
    const auto output = m.function("output", m.func_ty(empty, {word}), bc::Attr::NoUnwind, false);
    m.new_block();
    const auto x = m.call(0, input, {});
    const auto index = bounded ? m.bin(0, bc::Bin::LShr, x, m.i32_const(16)) : x;
    const auto base = m.bin(0, bc::Bin::Mul, index, m.i32_const(stride));
    bc::V values[4]{}, first{};
    for (u32 k = 0; k < 4; ++k) {
      const auto address = m.bin(0, bc::Bin::Add, base, m.i32_const(k * 4));
      const auto r = m.call(0, read, {m.i32_const(139), x, address, m.undef(word),
                                     m.i8_const(expected && k == 0 ? 15 : 1), m.i32_const(4)});
      if (k == 0) first = r;
      values[k] = m.extract(0, expected ? first : r, expected ? k : 0);
      if (enabled) m.note_smem(base, k, r, values[k]);
    }
    for (auto v : values) m.call(0, output, {v});
    m.terminate(0, bc::Term::ret());
    m.optimise(bc::opt::kModule | (enabled ? larp::shader::emit::kOptDynamicSmem : 0u));
    return m.write();
  };
  const auto packed = build(1580, true, true, false);
  REQUIRE(packed.has_value());
  CHECK(packed->size() < build(1580, true, false, false).value().size());
  CHECK(build(1580, false, true, false) == build(1580, false, false, false));
  CHECK(build(1581, true, true, false) == build(1581, true, false, false));
  CHECK(build(65536, true, true, false) == build(65536, true, false, false));
}

TEST(emit_loop_table_preheader) {
  const auto build = [](int mode, bool enabled, bool expected) {
    bc::Module m;
    const auto word = m.int_ty(32);
    const auto empty = m.void_ty();
    const auto binding = m.named_struct("binding", {word, word, word, word});
    m.function("main", m.func_ty(empty, {}), std::nullopt, true);
    const auto input = m.function("input", m.func_ty(word, {}), bc::Attr::ReadNone, false);
    const auto make = m.function("dx.op.createHandleFromBinding", m.func_ty(word, {word, binding}), bc::Attr::ReadNone, false);
    const auto tag = m.function("dx.op.annotateHandle", m.func_ty(word, {word, word}), bc::Attr::ReadNone, false);
    const auto read = m.function("dx.op.rawBufferLoad.f32", m.func_ty(word, {word, word, word}), bc::Attr::ReadOnly, false);
    const auto output = m.function("output", m.func_ty(empty, {word}), bc::Attr::NoUnwind, false);
    for (int i = 0; i < 3; ++i) m.new_block();
    const auto x = m.call(0, input, {});
    const auto one = m.i32_const(1);
    const auto slot = m.i32_const(mode == 1 ? 17 : 253);
    const bc::V fields[] = {slot, slot, one, m.i32_const(0)};
    const auto handle = m.call(0, tag, {one, m.call(0, make, {one, m.aggregate(binding, fields)})});
    if (mode == 2) m.terminate(0, bc::Term::cond_br(m.cmp(0, bc::pred::kEq, x, one), 1, 2));
    else m.terminate(0, bc::Term::br(1));
    const auto count = m.phi(1, word);
    const auto next = m.bin(1, bc::Bin::Add, count, one);
    m.set_phi(count, {{one, 0}, {next, 1}});
    const auto at = expected ? 0u : 1u;
    const auto offset = m.bin(at, bc::Bin::Shl, mode == 3 ? count : x, one);
    const auto data = m.call(at, read, {one, handle, offset});
    m.call(1, output, {data});
    m.terminate(1, bc::Term::cond_br(m.cmp(1, bc::pred::kSlt, next, x), 1, 2));
    m.terminate(2, bc::Term::ret());
    m.optimise(bc::opt::kModule | (enabled ? larp::shader::emit::kOptLoopTables : 0u));
    return m.write();
  };
  for (int mode = 0; mode < 4; ++mode) {
    const auto result = build(mode, true, false);
    REQUIRE(result.has_value());
    CHECK(result == build(mode, false, mode == 0));
    if (mode == 0) CHECK(result != build(mode, false, false));
  }
}

TEST(emit_share_masked_guards) {
  // Both positions of the inner select and both choices of its shared arm.
  for (const bool on_true : {false, true}) {
    for (const bool common_true : {false, true}) {
      const auto make = [&](bool expected, bool enabled, bool other_use) {
        bc::Module m;
        const auto word = m.int_ty(32);
        const auto empty = m.void_ty();
        m.function("main", m.func_ty(empty, {}), std::nullopt, true);
        const auto input = m.function("input", m.func_ty(word, {}), bc::Attr::ReadNone, false);
        const auto output = m.function("output", m.func_ty(empty, {word}), bc::Attr::NoUnwind, false);
        const auto b = m.new_block();
        const auto n = m.call(b, input, {});
        const auto gate = m.cmp(b, bc::pred::kSgt, n, m.i32_const(1));
        const auto test = m.cmp(b, bc::pred::kSlt, n, m.i32_const(16));
        const auto fallback = m.bool_const(common_true);
        for (u32 j = 0; j < 12; ++j) {
          const auto x = m.i32_const(100 + j), y = m.i32_const(200 + j);
          const auto common = common_true ? x : y;
          bc::V result;
          if (expected) {
            const auto pred = on_true ? m.select(b, gate, test, fallback) : m.select(b, gate, fallback, test);
            result = m.select(b, pred, x, y);
          } else {
            const auto child = m.select(b, test, x, y);
            if (other_use) m.call(b, output, {child});
            result = on_true ? m.select(b, gate, child, common) : m.select(b, gate, common, child);
          }
          m.call(b, output, {result});
        }
        m.terminate(b, bc::Term::ret());
        m.optimise(bc::opt::kModule | (enabled ? larp::shader::emit::kOptGuards : 0u));
        return m.write();
      };
      const auto actual = make(false, true, false);
      REQUIRE(actual.has_value());
      CHECK(actual == make(true, false, false));
      CHECK(actual->size() < make(false, false, false).value().size());
      CHECK(make(false, true, true) == make(false, false, true));
    }
  }
}

TEST(emit_legacy_zero_pairs) {
  const auto build = [](u32 bits, int escape, bool enabled, bool omit) {
    bc::Module m;
    const auto fp = m.float_ty(), empty = m.void_ty();
    m.function("main", m.func_ty(empty, {}), std::nullopt, true);
    const auto input = m.function("input", m.func_ty(fp, {}), bc::Attr::NoUnwind, false);
    const auto output = m.function("output", m.func_ty(empty, {fp}), bc::Attr::NoUnwind, false);
    const auto b = m.new_block();
    const auto x = m.call(b, input, {}), y = m.call(b, input, {});
    const auto zero = m.f32_const(0), k = m.f32_const(bits);
    const auto eq = [&](bc::V v) { return m.cmp(b, bc::pred::kOeq, v, zero); };
    const auto a = m.bin(b, bc::Bin::Mul, k, x);
    const auto p = omit ? a : m.select(b, eq(x), zero, a);
    if (!omit) m.bin(b, bc::Bin::Add, p, y);  // Unused register write.
    const auto q = m.bin(b, bc::Bin::Mul, p, y);
    const auto either = m.bin(b, bc::Bin::Or, eq(escape == 3 ? x : p), eq(y));
    if (escape == 1) m.call(b, output, {p});
    if (escape == 2) m.call(b, output, {q});
    m.call(b, output, {m.select(b, either, zero, q)});
    m.terminate(b, bc::Term::ret());
    m.optimise(bc::opt::kModule | (enabled ? larp::shader::emit::kOptZeroPair : 0u));
    return m.write();
  };
  for (u32 k : {0x3e000000u, 0xc0200000u}) {
    const auto result = build(k, 0, true, false);
    REQUIRE(result.has_value());
    CHECK(result == build(k, 0, false, true));
    CHECK(result != build(k, 0, false, false));
    for (int escape : {1, 2, 3}) CHECK(build(k, escape, true, false) == build(k, escape, false, false));
  }
  for (u32 k : {0u, 1u, 0x80000000u, 0x7f800000u, 0x7fc00000u})
    CHECK(build(k, 0, true, false) == build(k, 0, false, false));
}
