#include "larp/gpu/scatter_win.h"

#include <windows.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

#include <cstring>

#include "larp/gpu/root.h"
#include "larp/gpu/scatter.h"

namespace larp::gpu::host {
namespace {
using Microsoft::WRL::ComPtr;

constexpr char kShader[] = R"(
ByteAddressBuffer inputData : register(t0);
ByteAddressBuffer commands : register(t1);
RWByteAddressBuffer outputData : register(u0);
[numthreads(128,1,1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
  uint3 r = commands.Load3(group.x * 16);
  uint end = r.z & ~15u;
  for (uint j = lane * 16; j < end; j += 2048)
    outputData.Store4(r.y + j, inputData.Load4(r.x + j));
  uint tail = end + lane * 4;
  if (tail < r.z) outputData.Store(r.y + tail, inputData.Load(r.x + tail));
}
)";

struct Program {
  ID3D12Device* owner;
  ComPtr<ID3D12RootSignature> root;
  ComPtr<ID3D12PipelineState> state;
  explicit Program(ID3D12Device* device) : owner(device) {
    static const HMODULE lib = LoadLibraryExW(L"d3dcompiler_47.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!lib) return;
    auto compile = reinterpret_cast<decltype(&D3DCompile)>(reinterpret_cast<void*>(GetProcAddress(lib, "D3DCompile")));
    ComPtr<ID3DBlob> code, desc;
    if (!compile || FAILED(compile(kShader, sizeof(kShader) - 1, nullptr, nullptr, nullptr, "main", "cs_5_0",
                                   D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, nullptr))) return;
    D3D12_ROOT_PARAMETER params[3]{};
    params[0].ParameterType = params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    params[1].Descriptor.ShaderRegister = 1;
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    D3D12_ROOT_SIGNATURE_DESC signature{};
    signature.NumParameters = 3;
    signature.pParameters = params;
    if (FAILED(root::serialize(reinterpret_cast<const root::Desc*>(&signature), D3D_ROOT_SIGNATURE_VERSION_1,
                               reinterpret_cast<void**>(desc.GetAddressOf()), nullptr))) return;
    if (FAILED(device->CreateRootSignature(0, desc->GetBufferPointer(), desc->GetBufferSize(),
                                           IID_PPV_ARGS(&root)))) return;
    D3D12_COMPUTE_PIPELINE_STATE_DESC pso{};
    pso.pRootSignature = root.Get();
    pso.CS = {code->GetBufferPointer(), code->GetBufferSize()};
    if (FAILED(device->CreateComputePipelineState(&pso, IID_PPV_ARGS(&state)))) state.Reset();
  }
};

struct Record { u32 from, to, bytes, pad; };
static_assert(sizeof(Record) == 16);
struct ScatterBatch { ID3D12Resource* src; u32 first, count; bool barrier; };
}  // namespace

struct ScatterScratch {
  ComPtr<ID3D12Resource> upload;
  u64 capacity = 0;
  void* mapped = nullptr;
  ~ScatterScratch() { if (mapped) upload->Unmap(0, nullptr); }
  bool reserve(ID3D12Device* device, u64 bytes) {
    if (capacity >= bytes) return true;
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = (bytes + 65535) & ~u64{65535};
    d.Height = d.SampleDesc.Count = d.DepthOrArraySize = d.MipLevels = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> next;
    if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d,
               D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&next)))) return false;
    D3D12_RANGE none{};
    void* address = nullptr;
    if (FAILED(next->Map(0, &none, &address))) return false;
    if (mapped) upload->Unmap(0, nullptr);
    upload = std::move(next);
    mapped = address;
    capacity = d.Width;
    return true;
  }
};

bool scatter_heap(ID3D12Device* device, Small& list, std::span<const CopyRef> copies,
                  const copy_stream::Runs& runs, u64& records, u64& bytes) {
  if (copies.size() < 64 || copies.size() > 65535 || runs.len() > 32) return false;
  auto* dst = copies.front().to;
  if (!dst) return false;
  std::vector<Record> data;
  std::vector<ScatterBatch> batches;
  data.reserve(copies.size());
  u64 total = 0;
  // Preserve the planner's disjoint sets. A source change within a set needs no barrier.
  for (usize k = 0; k < runs.len(); ++k) {
    const usize n = runs.direct ? *runs.direct : runs.indexed[k].size();
    for (usize j = 0; j < n; ++j) {
      const auto& c = copies[runs.direct ? j : runs.indexed[k][j]];
      if (c.class_ != CopyClass::Heap || c.to != dst || !c.from || c.from == dst ||
          !scatter::fits(c.offset, c.at, c.len)) return false;
      if (!j || c.from != batches.back().src)
        batches.push_back({c.from, static_cast<u32>(data.size()), 0, !j && k != 0});
      ++batches.back().count;
      data.push_back({static_cast<u32>(c.offset), static_cast<u32>(c.at), static_cast<u32>(c.len), 0});
      total += c.len;
    }
  }
  if (data.size() < 64 || batches.size() * 8 > data.size()) return false;
  static const Program program(device);
  if (!program.state || program.owner != device) return false;
  if (!list.scatter) list.scatter = std::make_shared<ScatterScratch>();
  const usize size = data.size() * sizeof(Record);
  if (!list.scatter->reserve(device, size)) return false;
  std::memcpy(list.scatter->mapped, data.data(), size);
  auto* cmd = list.list.get();
  cmd->SetComputeRootSignature(program.root.Get());
  cmd->SetPipelineState(program.state.Get());
  cmd->SetComputeRootUnorderedAccessView(2, dst->GetGPUVirtualAddress());
  for (const ScatterBatch& b : batches) {
    if (b.barrier) {
      D3D12_RESOURCE_BARRIER order{};
      order.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
      order.UAV.pResource = dst;
      cmd->ResourceBarrier(1, &order);
    }
    cmd->SetComputeRootShaderResourceView(0, b.src->GetGPUVirtualAddress());
    cmd->SetComputeRootShaderResourceView(1, list.scatter->upload->GetGPUVirtualAddress() + b.first * sizeof(Record));
    cmd->Dispatch(b.count, 1, 1);
  }
  records = data.size();
  bytes = total;
  return true;
}
}  // namespace larp::gpu::host
