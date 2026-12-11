// Typed buffer accesses as the console's buffer unit makes them (port of
// larp-shader emit/buffer_tests.rs, after cool_fox 9a6c829d6):
//
// - Normalized buffer codes load as the float nearest their quotient
//   (lower's `norm_quotient`, `exact_norm`). The method itself is checked
//   for every code of every width it takes, on the CPU, by a model of the
//   emitted arithmetic (u32 integers, conversions of integers below 2^24 to
//   f32).
// - d16 data through a typed view of an integer format the program picks
//   from the view heap keeps its 16 bits (`integer_view`, kViewInteger).
//
// On Windows, synthetic console programs are translated and run on the host
// GPU and on WARP (those there are with shader model 6.6), their results
// compared bit for bit.
//
// Not ported: the tests that read the translator's test hooks (the heap
// handles a translation makes, the branches it widened, the host wave size it
// takes, the typed accesses it lowered), which the C++ translator does not
// have.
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

#ifdef _WIN32
#include <chrono>
#include <format>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <utility>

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

namespace {

// (Q, r): Q = floor(a * 2^32 / d) as the translation computes it in 32 bits,
// d = 2^w - 1, and the remainder of a * (2^32 mod d) by d.
std::pair<u32, u32> quotient(u32 a, u32 w) {
  const u64 d = (u64{1} << w) - 1;
  const u64 kk = (u64{1} << 32) / d;
  const u64 r = (u64{1} << 32) % d;
  u32 q = a * static_cast<u32>(kk);
  u32 rem = a;
  if (r != 1) {
    const u32 t = a * static_cast<u32>(r);
    q += t / static_cast<u32>(d);
    rem = t % static_cast<u32>(d);
  }
  return {q, rem};
}

// A model of Lower::norm_quotient (widths but 11 and 12).
u32 model_quotient(u32 a, u32 w) {
  const u32 q = quotient(a, w).first;
  const u32 top = std::bit_cast<u32>(static_cast<float>(q >> 8));
  const u32 e = top >> 23;
  const u32 shift = q < (u32{1} << 24) ? 0 : e - (127 + 15);
  const u32 up = ((q << 1) >> shift) & 1;
  const u32 m = (q >> shift) + up;
  const float scale = std::bit_cast<float>((shift + 127 - 32) << 23);
  return std::bit_cast<u32>(static_cast<float>(m) * scale);
}

// A model of Lower::exact_norm.
u32 model_exact(u32 a, u32 w) {
  const u64 d = (u64{1} << w) - 1;
  const u64 kk = (u64{1} << 32) / d;
  auto [q, rem] = quotient(a, w);
  u32 bias = 127 + 23 - 32;
  if (kk < (u64{1} << 24) && q < (u32{1} << 24)) {
    const u32 t = rem << 8;
    q = (q << 8) | (t / static_cast<u32>(d));
    rem = t % static_cast<u32>(d);
    bias = 127 + 23 - 40;
  }
  u32 shift = 1;
  for (u32 bit = 25; bit < 32; ++bit) shift += q >= (u32{1} << bit) ? 1 : 0;
  u32 mant = q >> shift;
  const u32 half = (q >> (shift - 1)) & 1;
  const u32 rest = (q & ((u32{1} << (shift - 1)) - 1)) | rem;
  const u32 up = half & (rest != 0 ? 1 : (mant & 1));
  mant += up;
  const u32 carry = mant >> 24;
  mant >>= carry;
  const u32 bits = ((bias + shift + carry) << 23) | (mant & 0x7F'FFFF);
  return a == 0 ? 0 : bits;
}

// The bits of the float nearest to a / d, ties to even, by exact integer
// comparison of the candidates around the host's quotient.
u32 nearest(u32 a, u32 d) {
  if (a == 0) return 0;
  const float f = static_cast<float>(static_cast<double>(a) / static_cast<double>(d));
  // |m * 2^e * d - a| at a common scale (the floats here lie in (0, 1], and
  // both sides fit 64 bits for the widths here).
  const auto error = [&](u32 bits) -> u64 {
    const u32 exp = bits >> 23 & 0xFF;
    const u64 m = (bits & 0x7F'FFFF) | 0x80'0000;
    const u32 k = 150 - exp;
    const u64 lhs = m * d;
    const u64 rhs = u64{a} << k;
    return lhs > rhs ? lhs - rhs : rhs - lhs;
  };
  const u32 b = std::bit_cast<u32>(f);
  u32 best = b;
  for (const u32 c : {b - 1, b + 1}) {
    const u64 ec = error(c), eb = error(best);
    if (ec < eb || (ec == eb && (c & 1) == 0)) best = c;
  }
  return best;
}

}  // namespace

// Every code of every width from 2 to 16 gives the nearest float by the
// method norm_quotient takes for its width, and by exact_norm for any.
TEST(shader_emit_normalized_quotients_are_nearest_for_every_code) {
  u32 wrong = 0;
  for (u32 w = 2; w <= 16; ++w) {
    const u32 d = (u32{1} << w) - 1;
    for (u32 a = 0; a < d; ++a) {
      const u32 want = nearest(a, d);
      const u32 exact = model_exact(a, w);
      if (exact != want && wrong++ < 8)
        std::printf("  exact_norm: %u-bit code %u: %#010x, want %#010x\n", w, a, exact, want);
      if (w != 11 && w != 12) {
        const u32 got = model_quotient(a, w);
        if (got != want && wrong++ < 8)
          std::printf("  norm_quotient: %u-bit code %u: %#010x, want %#010x\n", w, a, got, want);
      }
    }
  }
  CHECK(wrong == 0);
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
namespace sh = larp::shader::emit::shader;

constexpr u32 kSEndpgm = 0xBF81'0000;

// SOP1 s_mov_b32 sdst, src0.
constexpr u32 s_mov_b32(u32 sdst, u32 src0) { return 0xBE80'0000 | sdst << 16 | 0x03 << 8 | src0; }

// SMEM s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0 (soffset = null).
constexpr std::array<u32, 2> s_load_dwordx4(u32 dst, u32 base) {
  return {0x3Du << 26 | 0x02 << 18 | dst << 6 | (base >> 1), 125u << 25};
}

// SMEM s_load_dwordx4 s[dst:dst+3], s[base:base+1], s<soffset>.
constexpr std::array<u32, 2> s_load_dwordx4_at(u32 dst, u32 base, u32 soffset) {
  return {0x3Du << 26 | 0x02 << 18 | dst << 6 | (base >> 1), soffset << 25};
}

// VOP1 op vdst, src0 (src0: 0..105 = SGPR, 256..511 = VGPR).
constexpr u32 vop1(u32 op, u32 vdst, u32 src0) { return 0x7E00'0000 | vdst << 17 | op << 9 | (src0 & 0x1FF); }

constexpr u32 vgpr(u32 n) { return 256 + n; }

// MUBUF buffer_store_dword vdata, off, s[srsrc:srsrc+3], 0 offset:byte_off.
constexpr std::array<u32, 2> buffer_store_dword(u32 vdata, u32 srsrc, u32 byte_off) {
  return {0x38u << 26 | 0x1C << 18 | (byte_off & 0xFFF), 0x80u << 24 | ((srsrc >> 2) & 0x1F) << 16 | vdata << 8};
}

// MTBUF op vdata, off, s[srsrc:srsrc+3], 0 format:format (at byte 0).
constexpr std::array<u32, 2> mtbuf(u32 op, u32 vdata, u32 srsrc, u32 format) {
  return {0x3Au << 26 | (format & 0x7F) << 19 | (op & 7) << 16,
          0x80u << 24 | (op >> 3 & 1) << 21 | (srsrc >> 2 & 0x1F) << 16 | vdata << 8};
}

// MUBUF op vdata, vaddr, s[srsrc:srsrc+3], 0 [idxen] offset:byte_off
// (soffset the inline constant 0).
constexpr std::array<u32, 2> mubuf(u32 op, u32 vdata, u32 vaddr, u32 srsrc, bool idxen, u32 byte_off) {
  return {0x38u << 26 | (op >> 7 & 1) << 25 | (op & 0x7F) << 18 | (idxen ? 1u : 0u) << 13 | (byte_off & 0xFFF),
          0x80u << 24 | ((srsrc >> 2) & 0x1F) << 16 | vdata << 8 | vaddr};
}

void add(std::vector<u32>& v, std::span<const u32> words) { v.insert(v.end(), words.begin(), words.end()); }

// A one-thread console compute program: 4 dwords of root constants in
// s0..s3 (copied to v1..v4), the descriptor of a raw buffer from a table
// (user data s4) in s[8:11]; runs `body`, then stores v0 to byte 0 of the
// buffer. With `heap` the view heap's address in s6 (a ResourceHeap
// parameter; the body sets s7), for descriptors the body picks from it.
// Lowered once, and validated where dxil.dll is.
std::optional<HostShader> build_cs(std::span<const u32> body, bool heap = false) {
  std::vector<u32> words{s_mov_b32(5, 0x80)};
  add(words, s_load_dwordx4(8, 4));
  for (u32 i = 0; i < 4; ++i) words.push_back(vop1(0x001, i + 1, i));
  add(words, body);
  add(words, buffer_store_dword(0, 8, 0));
  words.push_back(kSEndpgm);
  NativeProgram native;
  native.stage = HwStage::Cs;
  native.vgprs = 8;
  native.layout = {RootParam{RootType::Constants, 0, 4, 0, 0, 0}, RootParam{RootType::Table, 0, 1, 0, 4, 1}};
  native.used = {UsedResource{ResourceType::Uav, RootType::Table, 0, 0, 0, 4, 4, 1}};
  native.io = ComputeIo{5 << 1, {1, 1, 1}};  // 5 user SGPRs: s0..s4
  if (heap) {
    native.layout.push_back(RootParam{RootType::ResourceHeap, 0, 1, 0, 6, 2});
    native.io = ComputeIo{8 << 1, {1, 1, 1}};  // 8 user SGPRs: s0..s7
  }
  for (const u32 w : words)
    for (u32 b = 0; b < 4; ++b) native.code.push_back(static_cast<u8>(w >> (8 * b)));
  const auto p = larp::shader::ir::build(native.code, native.wave64, native.vgprs);
  if (!p) return std::nullopt;
  const auto st = larp::shader::structure::structure(*p);
  if (!st) return std::nullopt;
  const auto res = larp::shader::resource::track(*p, native.layout, native.stage, &*st);
  if (!res) return std::nullopt;
  const auto io = larp::shader::io::raise(*p, native);
  if (!io) return std::nullopt;
  auto l = lower::lower(lower::Parts{native, *p, *st, *io, *res, {}, {}, {}, 0});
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

// Stores v1 to the buffer, then reads it back into v0 with the tbuffer load
// `op` in buffer format `format`.
std::optional<HostShader> tbuffer_load_of_v1(u32 op, u32 format) {
  std::vector<u32> body;
  add(body, buffer_store_dword(1, 8, 0));
  add(body, mtbuf(op, 0, 8, format));
  return build_cs(body);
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

// What the view heap holds besides the raw view of the buffer at slot 0: at
// `slot`, a typed view of `format` of 4 elements, and the host's table of
// strides by slot (kSlotStrides) its `stride` there. An unordered view of the
// buffer from byte 64 (for stores), or with `read` a shader resource view of
// other memory whose first two dwords are those.
struct Typed {
  u32 slot = 0;
  DXGI_FORMAT format{};
  u32 stride = 0;
  std::optional<std::array<u32, 2>> read;
};

using Case = std::array<u32, 4>;

// Runs `shader` once per case (the case in its root constants) on `h`; the
// dword it stores, per case. Every root view the translation declares reads
// zeros (the table's descriptor is the raw view at heap slot 0), but the
// table of strides, which holds `typed`'s.
std::expected<std::vector<u32>, std::string> run(const host::Host& h, const HostShader& shader,
                                                 std::span<const Case> cases, std::optional<Typed> typed) {
  auto pipeline = h.compute_pipeline(shader);
  if (!pipeline) return std::unexpected(pipeline.error());
  ID3D12Device* device = h.device();
  const u64 n = cases.size();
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
  auto target = buffer(device, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  auto zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
  auto back = buffer(device, 4 * std::max<u64>(n, 1), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
  auto strides = buffer(device, 1 << 16, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
  if (target.p == nullptr || zeros.p == nullptr || back.p == nullptr || strides.p == nullptr)
    return std::unexpected("a buffer could not be made");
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
  uav.Buffer.NumElements = 64;
  uav.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
  const usize step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  const D3D12_CPU_DESCRIPTOR_HANDLE cpu = heap->GetCPUDescriptorHandleForHeapStart();
  for (usize k = 0; k < 16; ++k) device->CreateUnorderedAccessView(target.p, nullptr, &uav, {cpu.ptr + k * step});
  void* mapped = nullptr;
  if (HRESULT hr = strides->Map(0, nullptr, &mapped); FAILED(hr)) return failed("Map", hr);
  std::memset(mapped, 0, 1 << 16);
  Com<ID3D12Resource> source;
  if (typed) {
    static_cast<u32*>(mapped)[typed->slot] = typed->stride;
    const D3D12_CPU_DESCRIPTOR_HANDLE at{cpu.ptr + typed->slot * step};
    if (!typed->read) {
      D3D12_UNORDERED_ACCESS_VIEW_DESC view{};
      view.Format = typed->format;
      view.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
      view.Buffer.FirstElement = 8;
      view.Buffer.NumElements = 4;
      device->CreateUnorderedAccessView(target.p, nullptr, &view, at);
    } else {
      auto b = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
      void* q = nullptr;
      if (b.p == nullptr || FAILED(b->Map(0, nullptr, &q))) return std::unexpected("the read view's memory");
      std::memset(q, 0, 256);
      std::memcpy(q, typed->read->data(), 8);
      b->Unmap(0, nullptr);
      D3D12_SHADER_RESOURCE_VIEW_DESC view{};
      view.Format = typed->format;
      view.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
      view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      view.Buffer.NumElements = 4;
      device->CreateShaderResourceView(b.p, &view, at);
      std::swap(source.p, b.p);
    }
  }
  strides->Unmap(0, nullptr);
  ID3D12DescriptorHeap* heaps[] = {heap.p};
  list->SetDescriptorHeaps(1, heaps);
  list->SetComputeRootSignature(pipeline->first.get());
  list->SetPipelineState(pipeline->second.get());
  // Root views after the user data, by slot then kind, as the host's root
  // signature declares them.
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
    const auto [slot, kind] = views[k];
    if (kind == 0) {
      list->SetComputeRootConstantBufferView(param, zero_va);
    } else if (kind == 1) {
      list->SetComputeRootShaderResourceView(param,
                                             slot == sh::kSlotStrides ? strides->GetGPUVirtualAddress() : zero_va);
    } else {
      scratch.push_back(buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
      list->SetComputeRootUnorderedAccessView(param, scratch.back()->GetGPUVirtualAddress());
    }
  }
  const usize dwords = std::max<u32>(shader.user_data_dwords(), 1);
  for (usize i = 0; i < cases.size(); ++i) {
    std::vector<u32> ud(dwords, 0);
    for (const auto& u : shader.user_data) {
      if (u.root == RootType::Constants && u.slot == 0)
        ud[u.index] = cases[i][u.dword];
      else if (!((u.root == RootType::Table && u.slot == 1) || (u.root == RootType::ResourceHeap && u.slot == 2)))
        return std::unexpected(std::format("unexpected user data (root {}, slot {})", static_cast<u32>(u.root), u.slot));
    }
    list->SetComputeRoot32BitConstants(0, static_cast<u32>(ud.size()), ud.data(), 0);
    list->Dispatch(1, 1, 1);
    auto to_copy = transition(target.p, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->ResourceBarrier(1, &to_copy);
    list->CopyBufferRegion(back.p, 4 * i, target.p, 0, 4);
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
  std::vector<u32> got(static_cast<const u32*>(out), static_cast<const u32*>(out) + n);
  back->Unmap(0, nullptr);
  return got;
}

using Check = std::function<void(std::string_view backend, const Case& c, u32 got)>;

// run on the hardware adapter and WARP (those there are with SM 6.6),
// checking each result with `check`. Neither there: said, and nothing run.
void run_cases(const HostShader& shader, std::span<const Case> cases, std::optional<Typed> typed, const Check& check) {
  const std::lock_guard one(host::gpu_test_lock());
  for (const auto& [label, warp] : {std::pair{"hardware", false}, std::pair{"warp", true}}) {
    auto h = host::Host::create(warp);
    if (!h) {
      std::printf("  (no SM 6.6 %s device: %s; skipped)\n", label, h.error().c_str());
      continue;
    }
    const auto got = run(*h, shader, cases, typed);
    if (!got) {
      std::printf("  %s: %s\n", label, got.error().c_str());
      CHECK(false);
      continue;
    }
    for (usize i = 0; i < cases.size(); ++i) check(label, cases[i], (*got)[i]);
  }
}

// Codes of the normalized formats sampled: every code of up to 10 bits; for
// 16 bits a stride, the RX 6700 XT's division misses (257, 261, ...) and the
// ends.
std::vector<Case> normalized_cases(u32 bits) {
  std::vector<Case> cases;
  if (bits <= 10) {
    for (u32 a = 0; a < (u32{1} << bits); ++a) cases.push_back({a, 0, 0, 0});
    return cases;
  }
  for (u32 a = 0; a <= 0xFFFF; a += 257) cases.push_back({a, 0, 0, 0});
  for (const u32 a : {1, 2, 3, 255, 256, 257, 261, 265, 269, 511, 512, 1000, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF})
    cases.push_back({a, 0, 0, 0});
  return cases;
}

// A counter of wrong results, said up to a few.
struct Wrong {
  u32 count = 0;
  void operator()(const std::string& what) {
    if (count++ < 8) std::printf("  %s\n", what.c_str());
  }
};

}  // namespace

// A normalized format's ends load as exactly 1.0 and -1.0, the signed
// formats' two lowest codes both -1.0.
TEST(shader_emit_normalized_buffer_formats_load_their_ends_exactly) {
  // tbuffer_load_format_x; (format, dword stored, value loaded).
  const std::tuple<u32, u32, float> cases[] = {
      {1, 0xFF, 1.0f},     // 8_UNORM
      {7, 0xFFFF, 1.0f},   // 16_UNORM
      {2, 0x7F, 1.0f},     // 8_SNORM: the top, the one above the lowest, the lowest
      {2, 0x81, -1.0f},    //
      {2, 0x80, -1.0f},    //
      {8, 0x7FFF, 1.0f},   // 16_SNORM
      {8, 0x8001, -1.0f},  //
      {8, 0x8000, -1.0f},  //
  };
  Wrong wrong;
  for (const auto& [format, stored, want] : cases) {
    const auto shader = tbuffer_load_of_v1(0, format);
    REQUIRE(shader.has_value());
    const Case c{stored, 0, 0, 0};
    run_cases(*shader, {&c, 1}, std::nullopt, [&](std::string_view backend, const Case&, u32 got) {
      if (got != std::bit_cast<u32>(want))
        wrong(std::format("{}: format {} of {:#x} = {:#010x}, want {}", backend, format, stored, got, want));
    });
  }
  CHECK(wrong.count == 0);
}

// Every normalized code loads as the float nearest its exact quotient, as the
// console's buffer unit converts it, not as the host divides: unsigned and
// signed, 8, 10 (the x channel of 2_10_10_10) and 16 bits, the signed
// formats' two lowest codes -1.0.
TEST(shader_emit_normalized_buffer_formats_load_correctly_rounded_quotients) {
  // (format, bits, signed): 8_UNORM, 16_UNORM, 8_SNORM, 16_SNORM,
  // 2_10_10_10_UNORM and _SNORM.
  const std::tuple<u32, u32, bool> formats[] = {{1, 8, false}, {7, 16, false}, {2, 8, true},
                                                {8, 16, true}, {50, 10, false}, {51, 10, true}};
  Wrong wrong;
  for (const auto& [format, bits, is_signed] : formats) {
    const auto shader = tbuffer_load_of_v1(0, format);
    REQUIRE(shader.has_value());
    const auto cases = normalized_cases(bits);
    run_cases(*shader, cases, std::nullopt, [&](std::string_view backend, const Case& c, u32 got) {
      const u32 a = c[0];
      // The magnitude's nearest quotient, its sign; the ends 1.0 and -1.0
      // (and the lowest code -1.0 too).
      u32 m = a, d = (u32{1} << bits) - 1;
      bool negative = false;
      if (is_signed) {
        const i32 top = (i32{1} << (bits - 1)) - 1;
        const i32 s = std::max(static_cast<i32>(a << (32 - bits)) >> (32 - bits), -top);
        m = static_cast<u32>(s < 0 ? -s : s);
        d = static_cast<u32>(top);
        negative = s < 0;
      }
      const u32 q = m == d ? std::bit_cast<u32>(1.0f) : nearest(m, d);
      const u32 want = negative ? q | 0x8000'0000 : q;
      if (got != want)
        wrong(std::format("{}: {}-bit {} normalized {:#x} loads as {:#010x}, want {:#010x}", backend, bits,
                          is_signed ? "signed" : "unsigned", a, got, want));
    });
  }
  CHECK(wrong.count == 0);
}

// A title truncates x * (2^n - 1) back to the code it stored (a material
// index read from a vertex colour's alpha, as v_mul_legacy_f32 by 255.0 then
// v_cvt_u32_f32): every code comes back as itself, which a quotient one ulp
// low breaks.
TEST(shader_emit_normalized_codes_truncate_back_to_themselves) {
  Wrong wrong;
  for (const auto& [format, bits] : {std::pair<u32, u32>{1, 8}, std::pair<u32, u32>{7, 16}}) {
    const u32 scale = std::bit_cast<u32>(static_cast<float>((u32{1} << bits) - 1));
    std::vector<u32> body;
    add(body, buffer_store_dword(1, 8, 0));
    add(body, mtbuf(0, 0, 8, format));
    // v_mul_legacy_f32 v0, literal, v0; v_cvt_u32_f32 v0, v0.
    body.push_back(0x07u << 25 | 0xFF);
    body.push_back(scale);
    body.push_back(vop1(0x07, 0, vgpr(0)));
    const auto shader = build_cs(body);
    REQUIRE(shader.has_value());
    run_cases(*shader, normalized_cases(bits), std::nullopt, [&](std::string_view backend, const Case& c, u32 got) {
      if (got != c[0]) wrong(std::format("{}: {}-bit code {} comes back as {}", backend, bits, c[0], got));
    });
  }
  CHECK(wrong.count == 0);
}

// d16 data through a typed view the program picks from the view heap, as the
// face network keeps its tensors (R16G16B16A16_UINT): stored
// (buffer_store_format_d16_xyzw at element 0 of the unordered view at slot 1,
// then the memory read back raw) and loaded (buffer_load_format_d16_xyzw of
// the view at slot 2), each channel's 16 bits through a view of an integer
// format, unsigned or signed, as they are; through a float view
// (R16G16B16A16_FLOAT) halves, as before.
TEST(shader_emit_d16_data_of_integer_views_picked_from_the_heap_keeps_its_bits) {
  // s7 = 0, the heap address's high half; v_mov_b32 v5, 0: element 0;
  // s[12:15] the descriptor at byte s3 of the view heap.
  const auto program = [](std::array<u32, 2> access, std::array<u32, 2> out) {
    std::vector<u32> body{s_mov_b32(7, 0x80), vop1(0x001, 5, 128)};
    add(body, s_load_dwordx4_at(12, 6, 3));
    add(body, access);
    add(body, out);
    return build_cs(body, true);
  };
  // buffer_store_format_d16_xyzw v[1:2], v5, s[12:15] idxen, then
  // buffer_load_dword v0, off, s[8:11] offset:64 / 68.
  const auto store = mubuf(0x87, 1, 5, 12, true, 0);
  const std::array<std::array<u32, 2>, 2> stores{mubuf(0x0C, 0, 0, 8, false, 64), mubuf(0x0C, 0, 0, 8, false, 68)};
  // buffer_load_format_d16_xyzw v[6:7], v5, s[12:15] idxen, then v_mov_b32
  // v0, v6 / v7 (twice, for two words).
  const auto load = mubuf(0x83, 6, 5, 12, true, 0);
  const std::array<std::array<u32, 2>, 2> loads{std::array<u32, 2>{vop1(0x001, 0, vgpr(6)), vop1(0x001, 0, vgpr(6))},
                                                std::array<u32, 2>{vop1(0x001, 0, vgpr(7)), vop1(0x001, 0, vgpr(7))}};
  // (format, the table's dword, two dwords of data)
  const std::tuple<DXGI_FORMAT, u32, std::array<u32, 2>, const char*> views[] = {
      {DXGI_FORMAT_R16G16B16A16_UINT, 8 | sh::kViewInteger, {0xBEEF'1234, 0x8001'7FFF}, "R16G16B16A16_UINT"},
      {DXGI_FORMAT_R16G16B16A16_SINT, 8 | sh::kViewInteger | sh::kViewSigned, {0xBEEF'1234, 0x8001'7FFF},
       "R16G16B16A16_SINT"},
      {DXGI_FORMAT_R16G16B16A16_FLOAT, 8, {0x4000'3C00, 0x3555'C200}, "R16G16B16A16_FLOAT"},
  };
  Wrong wrong;
  for (const auto& [format, stride, data, name] : views) {
    for (usize k = 0; k < 2; ++k) {
      for (const bool loaded : {false, true}) {
        const u32 slot = loaded ? 2 : 1;
        const auto shader = loaded ? program(load, loads[k]) : program(store, stores[k]);
        REQUIRE(shader.has_value());
        Typed typed{slot, format, stride, loaded ? std::optional{data} : std::nullopt};
        const Case c{data[0], data[1], 0, 32 * slot};
        run_cases(*shader, {&c, 1}, typed, [&](std::string_view backend, const Case&, u32 got) {
          if (got != data[k])
            wrong(std::format("{}: {} ({:#x}), dword {} {}: {:#010x}, want {:#010x}", backend, name, stride, k,
                              loaded ? "loaded" : "stored", got, data[k]));
        });
      }
    }
  }
  CHECK(wrong.count == 0);
}

#endif
