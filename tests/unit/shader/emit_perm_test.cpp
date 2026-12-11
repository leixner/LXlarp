// v_perm_b32 and v_movrels_b32 as the translator lowers them (port of
// larp-shader emit/lower/perm.rs's tests): which result byte each selector
// code picks; and, on Windows, v_perm_b32 with dynamic, literal and scalar
// selectors, and v_movrels_b32 over ranges of every size and past them, run
// on the host GPU and on WARP (those there are with shader model 6.6) and
// compared with the RDNA 2 instructions' model.
#ifdef _WIN32
#include <d3d12.h>
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstring>
#include <expected>
#include <span>
#include <vector>

#include "check.h"
#include "../../../src/shader/emit/lower_ext.h"

#ifdef _WIN32
#include <chrono>
#include <format>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>

#include "larp/shader/dxbc.h"
#include "larp/shader/emit/emit.h"
#include "larp/shader/emit/host.h"
#include "larp/shader/emit/lower.h"
#include "larp/shader/emit/shader.h"
#include "larp/shader/emit/validator.h"
#include "larp/shader/io.h"
#include "larp/shader/ir.h"
#include "larp/shader/native.h"
#include "larp/shader/resource.h"
#include "larp/shader/structure.h"
#endif

using namespace larp;

TEST(shader_perm_byte_classification_covers_all_selector_codes) {
  using larp::shader::emit::lower::Byte;
  using larp::shader::emit::lower::byte;
  const auto data = [](bool src, u32 j) { return Byte{Byte::Data, src, j, false}; };
  const auto sign = [](bool src, bool high) { return Byte{Byte::Sign, src, 0, high}; };
  for (u32 j = 0; j < 4; ++j) {
    CHECK(byte(j) == data(false, j));
    CHECK(byte(4 + j) == data(true, j));
  }
  CHECK(byte(8) == sign(false, false));
  CHECK(byte(9) == sign(false, true));
  CHECK(byte(10) == sign(true, false));
  CHECK(byte(11) == sign(true, true));
  CHECK(byte(12) == Byte{Byte::Zero});
  usize ones = 0;
  for (u32 p = 13; p <= 255; ++p) ones += byte(p) == Byte{Byte::Ones} ? 1 : 0;
  CHECK(ones == 243);
}

#ifdef _WIN32

namespace {

using larp::shader::ComputeIo;
using larp::shader::HwStage;
using larp::shader::NativeProgram;
using larp::shader::ResourceType;
using larp::shader::RootParam;
using larp::shader::RootType;
using larp::shader::UsedResource;
using larp::shader::emit::HostShader;
namespace host = larp::shader::emit::host;
namespace lower = larp::shader::emit::lower;
namespace ir = larp::shader::ir;

constexpr u32 kSEndpgm = 0xBF81'0000;

constexpr u32 s_mov_b32(u32 sdst, u32 src0) { return 0xBE80'0000 | sdst << 16 | 0x03 << 8 | src0; }
constexpr std::array<u32, 2> s_load_dwordx4(u32 dst, u32 base) {
  return {0x3Du << 26 | 0x02 << 18 | dst << 6 | (base >> 1), 125u << 25};
}
constexpr u32 vop1(u32 op, u32 vdst, u32 src0) { return 0x7E00'0000 | vdst << 17 | op << 9 | (src0 & 0x1FF); }
// VOP2 op vdst, src0, vsrc1.
constexpr u32 vop2(u32 op, u32 vdst, u32 src0, u32 vsrc1) {
  return (op & 0x3F) << 25 | vdst << 17 | vsrc1 << 9 | (src0 & 0x1FF);
}
constexpr std::array<u32, 2> vop3(u32 op, u32 vdst, u32 src0, u32 src1, u32 src2) {
  return {0x35u << 26 | (op & 0x3FF) << 16 | vdst, (src0 & 0x1FF) | (src1 & 0x1FF) << 9 | (src2 & 0x1FF) << 18};
}
constexpr std::array<u32, 2> buffer_store_dword(u32 vdata, u32 srsrc, u32 byte_off) {
  return {0x38u << 26 | 0x1C << 18 | (byte_off & 0xFFF), 0x80u << 24 | ((srsrc >> 2) & 0x1F) << 16 | vdata << 8};
}
constexpr u32 sgpr(u32 n) { return n; }
constexpr u32 vgpr(u32 n) { return 256 + n; }

void add(std::vector<u32>& v, std::span<const u32> words) { v.insert(v.end(), words.begin(), words.end()); }

// Root constants (4 dwords) in s0..s3, a raw buffer's table (user data s4)
// at root slot `table_slot`; `threads` lanes.
NativeProgram native_cs(const std::vector<u32>& words, u16 vgprs, u32 threads, u8 table_slot) {
  NativeProgram native;
  native.stage = HwStage::Cs;
  native.vgprs = vgprs;
  native.layout = {RootParam{RootType::Constants, 0, 4, 0, 0, 0}, RootParam{RootType::Table, 0, 1, 0, 4, table_slot}};
  native.used = {UsedResource{ResourceType::Uav, RootType::Table, 0, 0, 0, 4, 4, table_slot}};
  native.io = ComputeIo{5 << 1, {threads, 1, 1}};
  for (const u32 w : words)
    for (u32 b = 0; b < 4; ++b) native.code.push_back(static_cast<u8>(w >> (8 * b)));
  return native;
}

// Lowers `p` (built from `native`), validated where dxil.dll is.
std::optional<HostShader> lower_ir(const NativeProgram& native, const ir::Program& p) {
  const auto st = larp::shader::structure::structure(p);
  if (!st) return std::nullopt;
  const auto res = larp::shader::resource::track(p, native.layout, native.stage, &*st);
  if (!res) return std::nullopt;
  const auto io = larp::shader::io::raise(p, native);
  if (!io) return std::nullopt;
  auto l = lower::lower(lower::Parts{native, p, *st, *io, *res, {}, {}, {}, 0});
  if (!l) return std::nullopt;
  HostShader shader;
  shader.stage = HwStage::Cs;
  shader.dxil = std::move(l->dxil);
  shader.user_data = std::move(l->user_data);
  shader.samplers = std::move(l->samplers);
  shader.root_cbvs = std::move(l->root_cbvs);
  shader.root_srvs = std::move(l->root_srvs);
  shader.root_uavs = std::move(l->root_uavs);
  shader.root_indexed_views = res->root_indexed_views;
  shader.half_views = std::move(l->half_views);
  shader.half_accesses = l->half_accesses;
  shader.lds_meetings = l->lds_meetings;
  shader.constant_reads = std::move(l->constant_reads);
  shader.slot_views = std::move(l->slot_views);
  if (auto v = larp::shader::emit::Validator::load(larp::shader::emit::Validator::default_path())) {
    auto copy = shader.dxil;
    if (const auto ok = v->validate(copy); !ok) {
      std::printf("  DXIL validation failed: %s\n", ok.error().c_str());
      return std::nullopt;
    }
  }
  return shader;
}

std::optional<HostShader> lower_validated(const NativeProgram& native) {
  const auto p = ir::build(native.code, native.wave64, native.vgprs);
  if (!p) return std::nullopt;
  return lower_ir(native, *p);
}

// One thread: v1..v4 the root constants, `body`, then v0 stored to byte 0.
std::optional<HostShader> build_cs(std::span<const u32> body) {
  std::vector<u32> words{s_mov_b32(5, 0x80)};
  add(words, s_load_dwordx4(8, 4));
  for (u32 i = 0; i < 4; ++i) words.push_back(vop1(0x001, i + 1, sgpr(i)));
  add(words, body);
  add(words, buffer_store_dword(0, 8, 0));
  words.push_back(kSEndpgm);
  return lower_validated(native_cs(words, 8, 1, 1));
}

// The DXIL container's shader feature flags (SFI0).
u64 sfi0_flags(const std::vector<u8>& dxil) {
  const auto c = larp::shader::Container::parse(dxil);
  if (!c) return ~u64{0};
  const auto* part = c->part(larp::shader::fourcc::kSfi0);
  if (part == nullptr || part->data.size() != 8) return ~u64{0};
  u64 v = 0;
  std::memcpy(&v, part->data.data(), 8);
  return v;
}

template <typename T>
struct Com {
  T* p = nullptr;
  Com() = default;
  Com(const Com&) = delete;
  Com& operator=(const Com&) = delete;
  Com(Com&& o) noexcept : p(std::exchange(o.p, nullptr)) {}
  Com& operator=(Com&&) = delete;
  ~Com() {
    if (p != nullptr) p->Release();
  }
  T** put() { return &p; }
  T* operator->() const { return p; }
};

Com<ID3D12Resource> buffer(ID3D12Device* device, u64 bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state) {
  D3D12_HEAP_PROPERTIES props{};
  props.Type = heap;
  D3D12_RESOURCE_DESC desc{};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = bytes;
  desc.Height = 1;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.SampleDesc.Count = 1;
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  desc.Flags = heap == D3D12_HEAP_TYPE_DEFAULT ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
  Com<ID3D12Resource> r;
  device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, __uuidof(ID3D12Resource),
                                  reinterpret_cast<void**>(r.put()));
  return r;
}

D3D12_RESOURCE_BARRIER transition(ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  b.Transition.pResource = r;
  b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  b.Transition.StateBefore = from;
  b.Transition.StateAfter = to;
  return b;
}

using Case = std::array<u32, 4>;

// Runs `shader` once per case (the case in its root constants) on `h`, one
// group each; the first `dwords` dwords of the buffer, per case.
std::expected<std::vector<std::vector<u32>>, std::string> run(const host::Host& h, const HostShader& shader,
                                                              std::span<const Case> cases, usize dwords) {
  auto pipeline = h.compute_pipeline(shader);
  if (!pipeline) return std::unexpected(pipeline.error());
  ID3D12Device* device = h.device();
  const u64 n = cases.size();
  const u64 case_bytes = 4 * dwords;
  const u64 target_bytes = std::max<u64>(case_bytes, 256);
  const auto failed = [](const char* what, HRESULT hr) {
    return std::unexpected(std::format("{} failed: {:#010x}", what, static_cast<u32>(hr)));
  };
  D3D12_COMMAND_QUEUE_DESC qd{};
  qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  Com<ID3D12CommandQueue> queue;
  Com<ID3D12CommandAllocator> alloc;
  Com<ID3D12GraphicsCommandList> list;
  if (HRESULT hr = device->CreateCommandQueue(&qd, __uuidof(ID3D12CommandQueue), reinterpret_cast<void**>(queue.put()));
      FAILED(hr))
    return failed("CreateCommandQueue", hr);
  if (HRESULT hr = device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, __uuidof(ID3D12CommandAllocator),
                                                  reinterpret_cast<void**>(alloc.put()));
      FAILED(hr))
    return failed("CreateCommandAllocator", hr);
  if (HRESULT hr = device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.p, nullptr,
                                             __uuidof(ID3D12GraphicsCommandList), reinterpret_cast<void**>(list.put()));
      FAILED(hr))
    return failed("CreateCommandList", hr);
  auto target = buffer(device, target_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  auto zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
  auto back = buffer(device, std::max<u64>(case_bytes * n, 256), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
  if (target.p == nullptr || zeros.p == nullptr || back.p == nullptr) return std::unexpected("a buffer could not be made");
  D3D12_DESCRIPTOR_HEAP_DESC hd{};
  hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
  hd.NumDescriptors = 16;
  hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
  Com<ID3D12DescriptorHeap> heap;
  if (HRESULT hr = device->CreateDescriptorHeap(&hd, __uuidof(ID3D12DescriptorHeap), reinterpret_cast<void**>(heap.put()));
      FAILED(hr))
    return failed("CreateDescriptorHeap", hr);
  D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
  uav.Format = DXGI_FORMAT_R32_TYPELESS;
  uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
  uav.Buffer.NumElements = static_cast<UINT>(target_bytes / 4);
  uav.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
  const usize step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  const D3D12_CPU_DESCRIPTOR_HANDLE cpu = heap->GetCPUDescriptorHandleForHeapStart();
  for (usize k = 0; k < 16; ++k) device->CreateUnorderedAccessView(target.p, nullptr, &uav, {cpu.ptr + k * step});
  ID3D12DescriptorHeap* heaps[] = {heap.p};
  list->SetDescriptorHeaps(1, heaps);
  list->SetComputeRootSignature(pipeline->first.get());
  list->SetPipelineState(pipeline->second.get());
  // Root views after the user data, by slot then kind, as the host's root
  // signature declares them; each reads zeros.
  std::vector<std::pair<u8, u8>> views;
  for (const u8 r : shader.root_cbvs) views.emplace_back(r, 0);
  for (const u8 r : shader.root_srvs) views.emplace_back(r, 1);
  for (const u8 r : shader.root_uavs) views.emplace_back(r, 2);
  std::ranges::sort(views);
  views.erase(std::unique(views.begin(), views.end()), views.end());
  const u64 zero_va = zeros->GetGPUVirtualAddress();
  std::vector<Com<ID3D12Resource>> scratch;
  for (usize k = 0; k < views.size(); ++k) {
    const u32 param = 1 + static_cast<u32>(k);
    if (views[k].second == 0) {
      list->SetComputeRootConstantBufferView(param, zero_va);
    } else if (views[k].second == 1) {
      list->SetComputeRootShaderResourceView(param, zero_va);
    } else {
      scratch.push_back(buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
      list->SetComputeRootUnorderedAccessView(param, scratch.back()->GetGPUVirtualAddress());
    }
  }
  const usize ud_dwords = std::max<u32>(shader.user_data_dwords(), 1);
  for (usize i = 0; i < cases.size(); ++i) {
    std::vector<u32> ud(ud_dwords, 0);
    for (const auto& u : shader.user_data) {
      if (u.root == RootType::Constants)
        ud[u.index] = cases[i][u.dword];
      else if (u.root != RootType::Table)
        return std::unexpected(std::format("unexpected user data (root {}, slot {})", static_cast<u32>(u.root), u.slot));
    }
    list->SetComputeRoot32BitConstants(0, static_cast<u32>(ud.size()), ud.data(), 0);
    list->Dispatch(1, 1, 1);
    auto to_copy = transition(target.p, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->ResourceBarrier(1, &to_copy);
    list->CopyBufferRegion(back.p, case_bytes * i, target.p, 0, case_bytes);
    auto to_uav = transition(target.p, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    list->ResourceBarrier(1, &to_uav);
  }
  if (HRESULT hr = list->Close(); FAILED(hr)) return failed("Close", hr);
  ID3D12CommandList* lists[] = {list.p};
  queue->ExecuteCommandLists(1, lists);
  Com<ID3D12Fence> fence;
  if (HRESULT hr = device->CreateFence(0, D3D12_FENCE_FLAG_NONE, __uuidof(ID3D12Fence), reinterpret_cast<void**>(fence.put()));
      FAILED(hr))
    return failed("CreateFence", hr);
  queue->Signal(fence.p, 1);
  const auto start = std::chrono::steady_clock::now();
  while (fence->GetCompletedValue() < 1) {
    if (HRESULT hr = device->GetDeviceRemovedReason(); FAILED(hr)) return failed("the device (removed)", hr);
    if (std::chrono::steady_clock::now() - start > std::chrono::seconds(60))
      return std::unexpected("the dispatches did not complete");
    std::this_thread::yield();
  }
  void* out = nullptr;
  if (HRESULT hr = back->Map(0, nullptr, &out); FAILED(hr)) return failed("Map", hr);
  const auto* flat = static_cast<const u32*>(out);
  std::vector<std::vector<u32>> got;
  for (usize i = 0; i < n; ++i) got.emplace_back(flat + i * dwords, flat + (i + 1) * dwords);
  back->Unmap(0, nullptr);
  return got;
}

using Check = std::function<void(std::string_view backend, usize i, const std::vector<u32>& got)>;

// On the hardware adapter and WARP (those there are with SM 6.6).
void run_cases(const HostShader& shader, std::span<const Case> cases, usize dwords, const Check& check) {
  const std::lock_guard one(host::gpu_test_lock());
  for (const auto& [label, warp] : {std::pair{"hardware", false}, std::pair{"warp", true}}) {
    auto h = host::Host::create(warp);
    if (!h) {
      std::printf("  (no SM 6.6 %s device: %s; skipped)\n", label, h.error().c_str());
      continue;
    }
    const auto got = run(*h, shader, cases, dwords);
    if (!got) {
      std::printf("  %s: %s\n", label, got.error().c_str());
      CHECK(false);
      continue;
    }
    for (usize i = 0; i < cases.size(); ++i) check(label, i, (*got)[i]);
  }
}

// RDNA 2's v_perm_b32: each result byte a byte of {a, b} (b the low dword)
// picked by the selector's byte; 8-11 the sign of bit 15 or 31 of b, then a;
// 12 zero; higher 0xFF.
u32 perm_model(u32 a, u32 b, u32 sel) {
  u32 out = 0;
  for (u32 i = 0; i < 4; ++i) {
    const u32 s = sel >> (8 * i) & 0xFF;
    u32 byte = 0xFF;
    if (s <= 3) {
      byte = b >> (8 * s) & 0xFF;
    } else if (s <= 7) {
      byte = a >> (8 * (s - 4)) & 0xFF;
    } else if (s <= 11) {
      const u32 src = s < 10 ? b : a;
      const u32 bit = s % 2 == 0 ? 15 : 31;
      byte = (src >> bit & 1) != 0 ? 0xFF : 0;
    } else if (s == 12) {
      byte = 0;
    }
    out |= byte << (8 * i);
  }
  return out;
}

// A program of `threads` lanes, each storing v[last] at its own dword.
NativeProgram indexed_program(const std::vector<u32>& words, u16 vgprs) { return native_cs(words, vgprs, 64, 0); }

}  // namespace

TEST(shader_perm_b32_constant_and_dynamic_selectors_match_rdna2) {
  constexpr u64 kInt64 = 0x8000;
  const auto dyn = build_cs(vop3(0x344, 0, vgpr(1), vgpr(2), vgpr(3)));
  REQUIRE(dyn.has_value());
  CHECK((sfi0_flags(dyn->dxil) & kInt64) == 0);  // no INT64 for a dynamic selector

  constexpr u32 a = 0x8142'F304, b = 0x1199'22FF;
  const std::array<u32, 9> sels = {0x0405'0607, 0x0504'0100, 0x0302'0100, 0x0A0A'0504, 0x0A0A'0A0A,
                                   0x0B09'080C, 0x0C0C'0C0C, 0x0C0D'0E0F, 0x80FF'0C03};
  std::vector<Case> inputs;
  for (const u32 s : sels) inputs.push_back({a, b, s, 0});
  usize wrong = 0;
  run_cases(*dyn, inputs, 1, [&](std::string_view backend, usize i, const std::vector<u32>& got) {
    if (got[0] != perm_model(a, b, sels[i]) && wrong++ < 8)
      std::printf("  %.*s dyn %#010x: %#010x\n", static_cast<int>(backend.size()), backend.data(), sels[i], got[0]);
  });
  for (const u32 sel : sels) {
    std::vector<u32> lit;
    add(lit, vop3(0x344, 0, vgpr(1), vgpr(2), 0xFF));
    lit.push_back(sel);
    const auto lit_shader = build_cs(lit);
    REQUIRE(lit_shader.has_value());
    CHECK((sfi0_flags(lit_shader->dxil) & kInt64) == 0);
    const Case one[] = {{a, b, 0, 0}};
    run_cases(*lit_shader, one, 1, [&](std::string_view backend, usize, const std::vector<u32>& got) {
      if (got[0] != perm_model(a, b, sel) && wrong++ < 8)
        std::printf("  %.*s lit %#010x: %#010x\n", static_cast<int>(backend.size()), backend.data(), sel, got[0]);
    });
    std::vector<u32> by_sgpr{0xBE8C'03FF, sel};  // s_mov_b32 s12, sel
    add(by_sgpr, vop3(0x344, 0, vgpr(1), vgpr(2), sgpr(12)));
    const auto sgpr_shader = build_cs(by_sgpr);
    REQUIRE(sgpr_shader.has_value());
    CHECK((sfi0_flags(sgpr_shader->dxil) & kInt64) == 0);
    run_cases(*sgpr_shader, one, 1, [&](std::string_view backend, usize, const std::vector<u32>& got) {
      if (got[0] != perm_model(a, b, sel) && wrong++ < 8)
        std::printf("  %.*s sgpr %#010x: %#010x\n", static_cast<int>(backend.size()), backend.data(), sel, got[0]);
    });
  }
  CHECK(wrong == 0);
}

TEST(shader_perm_indexed_read_handles_non_power_of_two_ranges_and_oob) {
  for (const u32 vgprs : {10u, 20u, 130u}) {
    const u32 last = vgprs - 1;
    std::vector<u32> words{s_mov_b32(5, 0x80)};
    add(words, s_load_dwordx4(8, 4));
    // v[r] = v0 + r (the thread id plus r), for r in 1..last
    for (u32 r = 1; r < last; ++r) {
      if (r <= 64) {
        words.push_back(vop2(0x25, r, 128 + r, 0));
      } else {
        words.push_back(vop2(0x25, r, 255, 0));
        words.push_back(r);
      }
    }
    for (const u32 w : {vop1(0x01, last, 255), 7777u,
                        0xBE80'0300u | (124u << 16) | 1,  // s_mov_b32 m0, s1
                        vop1(0x43, last, vgpr(1)),        // v_movrels_b32 v[last], v[1 + m0]
                        vop2(0x1A, 1, 130, 0),            // v_lshlrev_b32 v1, 2, v0
                        0xE070'1000u, 0x8002'0000u | last << 8 | 1,  // buffer_store_dword v[last], v1, s[8:11] offen
                        kSEndpgm})
      words.push_back(w);
    const auto shader = lower_validated(indexed_program(words, static_cast<u16>(vgprs)));
    REQUIRE(shader.has_value());
    const u32 pow2 = std::bit_ceil(vgprs - 1);
    const std::array<u32, 7> m0s = {0, 1, vgprs - 3, vgprs - 2, vgprs - 1, pow2, ~0u};
    std::vector<Case> cases;
    for (const u32 m : m0s) cases.push_back({0, m, 0, 0});
    usize wrong = 0;
    run_cases(*shader, cases, 64, [&](std::string_view backend, usize i, const std::vector<u32>& got) {
      const u32 m0 = m0s[i];
      for (u32 t = 0; t < 64; ++t) {
        const u32 want = m0 < vgprs - 2 ? t + 1 + m0 : m0 == vgprs - 2 ? 7777 : 0;
        if (got[t] != want && wrong++ < 8)
          std::printf("  %.*s %u vgprs, m0=%#x, lane %u: %u, not %u\n", static_cast<int>(backend.size()), backend.data(),
                      vgprs, m0, t, got[t], want);
      }
    });
    CHECK(wrong == 0);
  }
}

TEST(shader_perm_indexed_read_empty_range_for_unavailable_base_vgpr_returns_zero) {
  const auto program = [](u32 src, u16 vgprs) {
    std::vector<u32> words{s_mov_b32(5, 0x80)};
    add(words, s_load_dwordx4(8, 4));
    for (const u32 w : {vop1(0x01, 2, 255), 7777u,
                        0xBE80'0300u | (124u << 16) | 1,  // s_mov_b32 m0, s1
                        vop1(0x43, 3, vgpr(src)),         // v_movrels_b32 v3, v[src]
                        vop2(0x1A, 1, 130, 0), 0xE070'1000u, 0x8002'0000u | (3u << 8) | 1, kSEndpgm})
      words.push_back(w);
    return indexed_program(words, vgprs);
  };
  // A base past the program's VGPRs is not code.
  const auto oob = program(4, 4);
  const auto refused = ir::build(oob.code, oob.wave64, oob.vgprs);
  CHECK(!refused.has_value() && refused.error().kind == larp::shader::ShaderError::Isa);

  // The read's VGPRs dropped: a range of none, which reads 0 whatever m0.
  const auto native = program(2, 4);
  auto p = ir::build(native.code, native.wave64, native.vgprs);
  REQUIRE(p.has_value());
  for (auto& block : p->blocks) {
    for (auto& inst : block.insts) {
      if (inst.name() == "v_movrels_b32") {
        std::erase_if(inst.reads, [](const auto& r) { return r.first.is_v(); });
        CHECK(!inst.read(ir::Reg::v(2)).has_value());
      }
    }
  }
  const auto shader = lower_ir(native, *p);
  REQUIRE(shader.has_value());
  const std::array<u32, 6> m0s = {0, 1, 2, 3, 4, ~0u};
  std::vector<Case> cases;
  for (const u32 m : m0s) cases.push_back({0, m, 0, 0});
  usize wrong = 0;
  run_cases(*shader, cases, 64, [&](std::string_view backend, usize i, const std::vector<u32>& got) {
    for (u32 t = 0; t < 64; ++t) {
      if (got[t] != 0 && wrong++ < 8)
        std::printf("  %.*s m0=%#x lane %u: %u\n", static_cast<int>(backend.size()), backend.data(), m0s[i], t, got[t]);
    }
  });
  CHECK(wrong == 0);
}

#endif
