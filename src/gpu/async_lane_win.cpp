#include "larp/gpu/async_lane.h"
#include "larp/gpu/async_route.h"

#include <d3d12.h>
#include <wrl/client.h>

#include <atomic>
#include <array>
#include <mutex>
#include <utility>

namespace larp::gpu::async_lane {
using Microsoft::WRL::ComPtr;

struct Lane {
  ComPtr<ID3D12CommandQueue> direct;
  ComPtr<ID3D12CommandQueue> compute;
  ComPtr<ID3D12Fence> bridge;
  UINT64 sequence = 0;
  bool on_direct = false;
  Counts stats{};
  std::mutex spare_mu;
  std::array<std::shared_ptr<Recording>, 64> spare;
  size_t available = 0;
};

std::shared_ptr<Lane> create(ID3D12Device* device, void*& secondary) {
  auto lane = std::make_shared<Lane>();
  D3D12_COMMAND_QUEUE_DESC desc{};
  desc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
  if (FAILED(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&lane->compute))) ||
      FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&lane->bridge)))) return {};
  lane->direct.Attach(static_cast<ID3D12CommandQueue*>(secondary));
  lane->compute->AddRef();
  secondary = lane->compute.Get();
  return lane;
}

ID3D12CommandQueue* active(const Lane& lane) noexcept {
  return lane.on_direct ? lane.direct.Get() : lane.compute.Get();
}

// A single ordered timeline, serialized by the host submission lock.
// Wait only when the next list actually needs the other engine. Every
// later bridge signal is downstream of the previous bridge wait, even
// when a submission also contains copy waits and intermediate marks.
long execute(Lane& lane, std::span<ID3D12CommandList* const> batch) {
  if (batch.empty()) return S_OK;
  const auto kind = batch.front()->GetType();
  for (auto* list : batch) if (list->GetType() != kind) return E_INVALIDARG;
  const bool direct = kind == D3D12_COMMAND_LIST_TYPE_DIRECT;
  if (!direct && kind != D3D12_COMMAND_LIST_TYPE_COMPUTE) return E_INVALIDARG;
  auto* next = direct ? lane.direct.Get() : lane.compute.Get();
  if (direct != lane.on_direct) {
    auto* fence = lane.bridge.Get();
    HRESULT hr = active(lane)->Signal(fence, ++lane.sequence);
    if (FAILED(hr)) return hr;
    hr = next->Wait(fence, lane.sequence);
    if (FAILED(hr)) return hr;
    lane.on_direct = direct;
  }
  next->ExecuteCommandLists(static_cast<UINT>(batch.size()), batch.data());
  if (direct) ++lane.stats.fallback;
  else ++lane.stats.native;
  return S_OK;
}

Counts counts(const Lane& lane) { return lane.stats; }

namespace {
// Deliberately narrow. In particular never reinterpret a graphics-only
// transition or split one barrier group across queues.
bool supported(UINT n, const D3D12_RESOURCE_BARRIER* barriers) {
  for (UINT i = 0; i < n; ++i) {
    if (barriers[i].Type != D3D12_RESOURCE_BARRIER_TYPE_UAV) return false;
  }
  return true;
}
bool supported(UINT n, const D3D12_BARRIER_GROUP* groups) {
  constexpr UINT sync = D3D12_BARRIER_SYNC_ALL | D3D12_BARRIER_SYNC_COMPUTE_SHADING |
                        D3D12_BARRIER_SYNC_COPY | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT;
  constexpr UINT access = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_SHADER_RESOURCE |
                          D3D12_BARRIER_ACCESS_COPY_DEST | D3D12_BARRIER_ACCESS_COPY_SOURCE |
                          D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER;
  for (UINT i = 0; i < n; ++i) {
    const auto& g = groups[i];
    if (g.Type != D3D12_BARRIER_TYPE_GLOBAL) return false;
    for (UINT j = 0; j < g.NumBarriers; ++j) {
      const auto& b = g.pGlobalBarriers[j];
      if (((b.SyncBefore | b.SyncAfter) & ~sync) || ((b.AccessBefore | b.AccessAfter) & ~access)) return false;
    }
  }
  return true;
}
}  // namespace

// A recording-only interface. No driver queue sees this object. All
// commands still reach the original list, including after a refusal.
struct Recording final : ID3D12GraphicsCommandList7 {
  std::atomic<ULONG> refs{1};
  ID3D12GraphicsCommandList* original = nullptr;
  ID3D12GraphicsCommandList7* direct = nullptr;
  ComPtr<ID3D12CommandAllocator> allocator;
  ComPtr<ID3D12GraphicsCommandList7> compute;
  ID3D12PipelineState* pending = nullptr;
  bool eligible = false;
  bool complete = false;
  bool work = false;

  HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** out) override {
    if (!out) return E_POINTER;
    if (iid == __uuidof(IUnknown) || iid == __uuidof(ID3D12Object) || iid == __uuidof(ID3D12DeviceChild) ||
        iid == __uuidof(ID3D12CommandList) || iid == __uuidof(ID3D12GraphicsCommandList) ||
        iid == __uuidof(ID3D12GraphicsCommandList1) || iid == __uuidof(ID3D12GraphicsCommandList2) ||
        iid == __uuidof(ID3D12GraphicsCommandList3) || iid == __uuidof(ID3D12GraphicsCommandList4) ||
        iid == __uuidof(ID3D12GraphicsCommandList5) || iid == __uuidof(ID3D12GraphicsCommandList6) ||
        iid == __uuidof(ID3D12GraphicsCommandList7)) {
      *out = static_cast<ID3D12GraphicsCommandList7*>(this);
      AddRef();
      return S_OK;
    }
    eligible = false;
    return direct->QueryInterface(iid, out);
  }
  ULONG STDMETHODCALLTYPE AddRef() override { return ++refs; }
  ULONG STDMETHODCALLTYPE Release() override {
    const ULONG left = --refs;
    if (!left) delete this;
    return left;
  }
  HRESULT STDMETHODCALLTYPE Close() override {
    const HRESULT hr = direct->Close();
    const HRESULT other = compute->Close();
    complete = SUCCEEDED(hr) && SUCCEEDED(other) && eligible && work;
    return hr;
  }
  HRESULT STDMETHODCALLTYPE GetPrivateData(REFGUID guid, UINT *pDataSize, void *pData) override {
    return direct->GetPrivateData(guid, pDataSize, pData);
  }
  HRESULT STDMETHODCALLTYPE SetPrivateData(REFGUID guid, UINT DataSize, const void *pData) override {
    return direct->SetPrivateData(guid, DataSize, pData);
  }
  HRESULT STDMETHODCALLTYPE SetPrivateDataInterface(REFGUID guid, const IUnknown *pData) override {
    return direct->SetPrivateDataInterface(guid, pData);
  }
  HRESULT STDMETHODCALLTYPE SetName(LPCWSTR Name) override {
    return direct->SetName(Name);
  }
  HRESULT STDMETHODCALLTYPE GetDevice(REFIID riid, void **ppvDevice) override {
    return direct->GetDevice(riid, ppvDevice);
  }
  D3D12_COMMAND_LIST_TYPE STDMETHODCALLTYPE GetType() override {
    return direct->GetType();
  }
  HRESULT STDMETHODCALLTYPE Reset(ID3D12CommandAllocator *pAllocator, ID3D12PipelineState *pInitialState) override {
    eligible = false;
    return direct->Reset(pAllocator, pInitialState);
  }
  void STDMETHODCALLTYPE ClearState(ID3D12PipelineState *pPipelineState) override {
    direct->ClearState(pPipelineState);
    eligible = false;
  }
  void STDMETHODCALLTYPE DrawInstanced(UINT VertexCountPerInstance, UINT InstanceCount, UINT StartVertexLocation,
      UINT StartInstanceLocation) override {
    direct->DrawInstanced(VertexCountPerInstance, InstanceCount, StartVertexLocation, StartInstanceLocation);
    eligible = false;
  }
  void STDMETHODCALLTYPE DrawIndexedInstanced(UINT IndexCountPerInstance, UINT InstanceCount, UINT
      StartIndexLocation, INT BaseVertexLocation, UINT StartInstanceLocation) override {
    direct->DrawIndexedInstanced(IndexCountPerInstance, InstanceCount, StartIndexLocation, BaseVertexLocation, StartInstanceLocation);
    eligible = false;
  }
  void STDMETHODCALLTYPE Dispatch(UINT ThreadGroupCountX, UINT ThreadGroupCountY, UINT ThreadGroupCountZ) override {
    direct->Dispatch(ThreadGroupCountX, ThreadGroupCountY, ThreadGroupCountZ);
    if (eligible && pending) {
      compute->SetPipelineState(pending);
      pending = nullptr;
    }
    work = true;
    if (eligible) compute->Dispatch(ThreadGroupCountX, ThreadGroupCountY, ThreadGroupCountZ);
  }
  void STDMETHODCALLTYPE CopyBufferRegion(ID3D12Resource *pDstBuffer, UINT64 DstOffset, ID3D12Resource *pSrcBuffer,
      UINT64 SrcOffset, UINT64 NumBytes) override {
    direct->CopyBufferRegion(pDstBuffer, DstOffset, pSrcBuffer, SrcOffset, NumBytes);
    if (eligible) compute->CopyBufferRegion(pDstBuffer, DstOffset, pSrcBuffer, SrcOffset, NumBytes);
  }
  void STDMETHODCALLTYPE CopyTextureRegion(const D3D12_TEXTURE_COPY_LOCATION *pDst, UINT DstX, UINT DstY, UINT DstZ,
      const D3D12_TEXTURE_COPY_LOCATION *pSrc, const D3D12_BOX *pSrcBox) override {
    direct->CopyTextureRegion(pDst, DstX, DstY, DstZ, pSrc, pSrcBox);
    eligible = false;
  }
  void STDMETHODCALLTYPE CopyResource(ID3D12Resource *pDstResource, ID3D12Resource *pSrcResource) override {
    direct->CopyResource(pDstResource, pSrcResource);
    eligible = false;
  }
  void STDMETHODCALLTYPE CopyTiles(ID3D12Resource *pTiledResource, const D3D12_TILED_RESOURCE_COORDINATE
      *pTileRegionStartCoordinate, const D3D12_TILE_REGION_SIZE *pTileRegionSize, ID3D12Resource *pBuffer, UINT64
      BufferStartOffsetInBytes, D3D12_TILE_COPY_FLAGS Flags) override {
    direct->CopyTiles(pTiledResource, pTileRegionStartCoordinate, pTileRegionSize, pBuffer, BufferStartOffsetInBytes, Flags);
    eligible = false;
  }
  void STDMETHODCALLTYPE ResolveSubresource(ID3D12Resource *pDstResource, UINT DstSubresource, ID3D12Resource
      *pSrcResource, UINT SrcSubresource, DXGI_FORMAT Format) override {
    direct->ResolveSubresource(pDstResource, DstSubresource, pSrcResource, SrcSubresource, Format);
    eligible = false;
  }
  void STDMETHODCALLTYPE IASetPrimitiveTopology(D3D12_PRIMITIVE_TOPOLOGY PrimitiveTopology) override {
    direct->IASetPrimitiveTopology(PrimitiveTopology);
    eligible = false;
  }
  void STDMETHODCALLTYPE RSSetViewports(UINT NumViewports, const D3D12_VIEWPORT *pViewports) override {
    direct->RSSetViewports(NumViewports, pViewports);
    eligible = false;
  }
  void STDMETHODCALLTYPE RSSetScissorRects(UINT NumRects, const D3D12_RECT *pRects) override {
    direct->RSSetScissorRects(NumRects, pRects);
    eligible = false;
  }
  void STDMETHODCALLTYPE OMSetBlendFactor(const FLOAT BlendFactor[4]) override {
    direct->OMSetBlendFactor(BlendFactor);
    eligible = false;
  }
  void STDMETHODCALLTYPE OMSetStencilRef(UINT StencilRef) override {
    direct->OMSetStencilRef(StencilRef);
    eligible = false;
  }
  void STDMETHODCALLTYPE SetPipelineState(ID3D12PipelineState *pPipelineState) override {
    direct->SetPipelineState(pPipelineState);
    pending = pPipelineState;
  }
  void STDMETHODCALLTYPE ResourceBarrier(UINT NumBarriers, const D3D12_RESOURCE_BARRIER *pBarriers) override {
    direct->ResourceBarrier(NumBarriers, pBarriers);
    if (eligible && !supported(NumBarriers, pBarriers)) eligible = false;
    if (eligible) compute->ResourceBarrier(NumBarriers, pBarriers);
  }
  void STDMETHODCALLTYPE ExecuteBundle(ID3D12GraphicsCommandList *pCommandList) override {
    direct->ExecuteBundle(pCommandList);
    eligible = false;
  }
  void STDMETHODCALLTYPE SetDescriptorHeaps(UINT NumDescriptorHeaps, ID3D12DescriptorHeap *const *ppDescriptorHeaps)
      override {
    direct->SetDescriptorHeaps(NumDescriptorHeaps, ppDescriptorHeaps);
    if (eligible) compute->SetDescriptorHeaps(NumDescriptorHeaps, ppDescriptorHeaps);
  }
  void STDMETHODCALLTYPE SetComputeRootSignature(ID3D12RootSignature *pRootSignature) override {
    direct->SetComputeRootSignature(pRootSignature);
    if (eligible) compute->SetComputeRootSignature(pRootSignature);
  }
  void STDMETHODCALLTYPE SetGraphicsRootSignature(ID3D12RootSignature *pRootSignature) override {
    direct->SetGraphicsRootSignature(pRootSignature);
    eligible = false;
  }
  void STDMETHODCALLTYPE SetComputeRootDescriptorTable(UINT RootParameterIndex, D3D12_GPU_DESCRIPTOR_HANDLE
      BaseDescriptor) override {
    direct->SetComputeRootDescriptorTable(RootParameterIndex, BaseDescriptor);
    if (eligible) compute->SetComputeRootDescriptorTable(RootParameterIndex, BaseDescriptor);
  }
  void STDMETHODCALLTYPE SetGraphicsRootDescriptorTable(UINT RootParameterIndex, D3D12_GPU_DESCRIPTOR_HANDLE
      BaseDescriptor) override {
    direct->SetGraphicsRootDescriptorTable(RootParameterIndex, BaseDescriptor);
    eligible = false;
  }
  void STDMETHODCALLTYPE SetComputeRoot32BitConstant(UINT RootParameterIndex, UINT SrcData, UINT
      DestOffsetIn32BitValues) override {
    direct->SetComputeRoot32BitConstant(RootParameterIndex, SrcData, DestOffsetIn32BitValues);
    if (eligible) compute->SetComputeRoot32BitConstant(RootParameterIndex, SrcData, DestOffsetIn32BitValues);
  }
  void STDMETHODCALLTYPE SetGraphicsRoot32BitConstant(UINT RootParameterIndex, UINT SrcData, UINT
      DestOffsetIn32BitValues) override {
    direct->SetGraphicsRoot32BitConstant(RootParameterIndex, SrcData, DestOffsetIn32BitValues);
    eligible = false;
  }
  void STDMETHODCALLTYPE SetComputeRoot32BitConstants(UINT RootParameterIndex, UINT Num32BitValuesToSet,
      const void *pSrcData, UINT DestOffsetIn32BitValues) override {
    direct->SetComputeRoot32BitConstants(RootParameterIndex, Num32BitValuesToSet, pSrcData, DestOffsetIn32BitValues);
    if (eligible) compute->SetComputeRoot32BitConstants(RootParameterIndex, Num32BitValuesToSet, pSrcData, DestOffsetIn32BitValues);
  }
  void STDMETHODCALLTYPE SetGraphicsRoot32BitConstants(UINT RootParameterIndex, UINT Num32BitValuesToSet,
      const void *pSrcData, UINT DestOffsetIn32BitValues) override {
    direct->SetGraphicsRoot32BitConstants(RootParameterIndex, Num32BitValuesToSet, pSrcData, DestOffsetIn32BitValues);
    eligible = false;
  }
  void STDMETHODCALLTYPE SetComputeRootConstantBufferView(UINT RootParameterIndex, D3D12_GPU_VIRTUAL_ADDRESS
      BufferLocation) override {
    direct->SetComputeRootConstantBufferView(RootParameterIndex, BufferLocation);
    if (eligible) compute->SetComputeRootConstantBufferView(RootParameterIndex, BufferLocation);
  }
  void STDMETHODCALLTYPE SetGraphicsRootConstantBufferView(UINT RootParameterIndex, D3D12_GPU_VIRTUAL_ADDRESS
      BufferLocation) override {
    direct->SetGraphicsRootConstantBufferView(RootParameterIndex, BufferLocation);
    eligible = false;
  }
  void STDMETHODCALLTYPE SetComputeRootShaderResourceView(UINT RootParameterIndex, D3D12_GPU_VIRTUAL_ADDRESS
      BufferLocation) override {
    direct->SetComputeRootShaderResourceView(RootParameterIndex, BufferLocation);
    if (eligible) compute->SetComputeRootShaderResourceView(RootParameterIndex, BufferLocation);
  }
  void STDMETHODCALLTYPE SetGraphicsRootShaderResourceView(UINT RootParameterIndex, D3D12_GPU_VIRTUAL_ADDRESS
      BufferLocation) override {
    direct->SetGraphicsRootShaderResourceView(RootParameterIndex, BufferLocation);
    eligible = false;
  }
  void STDMETHODCALLTYPE SetComputeRootUnorderedAccessView(UINT RootParameterIndex, D3D12_GPU_VIRTUAL_ADDRESS
      BufferLocation) override {
    direct->SetComputeRootUnorderedAccessView(RootParameterIndex, BufferLocation);
    if (eligible) compute->SetComputeRootUnorderedAccessView(RootParameterIndex, BufferLocation);
  }
  void STDMETHODCALLTYPE SetGraphicsRootUnorderedAccessView(UINT RootParameterIndex, D3D12_GPU_VIRTUAL_ADDRESS
      BufferLocation) override {
    direct->SetGraphicsRootUnorderedAccessView(RootParameterIndex, BufferLocation);
    eligible = false;
  }
  void STDMETHODCALLTYPE IASetIndexBuffer(const D3D12_INDEX_BUFFER_VIEW *pView) override {
    direct->IASetIndexBuffer(pView);
    eligible = false;
  }
  void STDMETHODCALLTYPE IASetVertexBuffers(UINT StartSlot, UINT NumViews, const D3D12_VERTEX_BUFFER_VIEW *pViews)
      override {
    direct->IASetVertexBuffers(StartSlot, NumViews, pViews);
    eligible = false;
  }
  void STDMETHODCALLTYPE SOSetTargets(UINT StartSlot, UINT NumViews, const D3D12_STREAM_OUTPUT_BUFFER_VIEW *pViews)
      override {
    direct->SOSetTargets(StartSlot, NumViews, pViews);
    eligible = false;
  }
  void STDMETHODCALLTYPE OMSetRenderTargets(UINT NumRenderTargetDescriptors, const D3D12_CPU_DESCRIPTOR_HANDLE
      *pRenderTargetDescriptors, BOOL RTsSingleHandleToDescriptorRange, const D3D12_CPU_DESCRIPTOR_HANDLE
      *pDepthStencilDescriptor) override {
    direct->OMSetRenderTargets(NumRenderTargetDescriptors, pRenderTargetDescriptors, RTsSingleHandleToDescriptorRange, pDepthStencilDescriptor);
    eligible = false;
  }
  void STDMETHODCALLTYPE ClearDepthStencilView(D3D12_CPU_DESCRIPTOR_HANDLE DepthStencilView, D3D12_CLEAR_FLAGS
      ClearFlags, FLOAT Depth, UINT8 Stencil, UINT NumRects, const D3D12_RECT *pRects) override {
    direct->ClearDepthStencilView(DepthStencilView, ClearFlags, Depth, Stencil, NumRects, pRects);
    eligible = false;
  }
  void STDMETHODCALLTYPE ClearRenderTargetView(D3D12_CPU_DESCRIPTOR_HANDLE RenderTargetView, const FLOAT
      ColorRGBA[4], UINT NumRects, const D3D12_RECT *pRects) override {
    direct->ClearRenderTargetView(RenderTargetView, ColorRGBA, NumRects, pRects);
    eligible = false;
  }
  void STDMETHODCALLTYPE ClearUnorderedAccessViewUint(D3D12_GPU_DESCRIPTOR_HANDLE ViewGPUHandleInCurrentHeap,
      D3D12_CPU_DESCRIPTOR_HANDLE ViewCPUHandle, ID3D12Resource *pResource, const UINT Values[4], UINT NumRects,
      const D3D12_RECT *pRects) override {
    direct->ClearUnorderedAccessViewUint(ViewGPUHandleInCurrentHeap, ViewCPUHandle, pResource, Values, NumRects, pRects);
    if (eligible) compute->ClearUnorderedAccessViewUint(ViewGPUHandleInCurrentHeap, ViewCPUHandle, pResource, Values, NumRects, pRects);
  }
  void STDMETHODCALLTYPE ClearUnorderedAccessViewFloat(D3D12_GPU_DESCRIPTOR_HANDLE ViewGPUHandleInCurrentHeap,
      D3D12_CPU_DESCRIPTOR_HANDLE ViewCPUHandle, ID3D12Resource *pResource, const FLOAT Values[4], UINT NumRects,
      const D3D12_RECT *pRects) override {
    direct->ClearUnorderedAccessViewFloat(ViewGPUHandleInCurrentHeap, ViewCPUHandle, pResource, Values, NumRects, pRects);
    if (eligible) compute->ClearUnorderedAccessViewFloat(ViewGPUHandleInCurrentHeap, ViewCPUHandle, pResource, Values, NumRects, pRects);
  }
  void STDMETHODCALLTYPE DiscardResource(ID3D12Resource *pResource, const D3D12_DISCARD_REGION *pRegion) override {
    direct->DiscardResource(pResource, pRegion);
    eligible = false;
  }
  void STDMETHODCALLTYPE BeginQuery(ID3D12QueryHeap *pQueryHeap, D3D12_QUERY_TYPE Type, UINT Index) override {
    direct->BeginQuery(pQueryHeap, Type, Index);
    eligible = false;
  }
  void STDMETHODCALLTYPE EndQuery(ID3D12QueryHeap *pQueryHeap, D3D12_QUERY_TYPE Type, UINT Index) override {
    direct->EndQuery(pQueryHeap, Type, Index);
    if (Type != D3D12_QUERY_TYPE_TIMESTAMP) eligible = false;
    if (eligible) compute->EndQuery(pQueryHeap, Type, Index);
  }
  void STDMETHODCALLTYPE ResolveQueryData(ID3D12QueryHeap *pQueryHeap, D3D12_QUERY_TYPE Type, UINT StartIndex, UINT
      NumQueries, ID3D12Resource *pDestinationBuffer, UINT64 AlignedDestinationBufferOffset) override {
    direct->ResolveQueryData(pQueryHeap, Type, StartIndex, NumQueries, pDestinationBuffer, AlignedDestinationBufferOffset);
    if (Type != D3D12_QUERY_TYPE_TIMESTAMP) eligible = false;
    if (eligible) compute->ResolveQueryData(pQueryHeap, Type, StartIndex, NumQueries, pDestinationBuffer, AlignedDestinationBufferOffset);
  }
  void STDMETHODCALLTYPE SetPredication(ID3D12Resource *pBuffer, UINT64 AlignedBufferOffset, D3D12_PREDICATION_OP
      Operation) override {
    direct->SetPredication(pBuffer, AlignedBufferOffset, Operation);
    eligible = false;
  }
  void STDMETHODCALLTYPE SetMarker(UINT Metadata, const void *pData, UINT Size) override {
    direct->SetMarker(Metadata, pData, Size);
    eligible = false;
  }
  void STDMETHODCALLTYPE BeginEvent(UINT Metadata, const void *pData, UINT Size) override {
    direct->BeginEvent(Metadata, pData, Size);
    eligible = false;
  }
  void STDMETHODCALLTYPE EndEvent() override {
    direct->EndEvent();
    eligible = false;
  }
  void STDMETHODCALLTYPE ExecuteIndirect(ID3D12CommandSignature *pCommandSignature, UINT MaxCommandCount,
      ID3D12Resource *pArgumentBuffer, UINT64 ArgumentBufferOffset, ID3D12Resource *pCountBuffer, UINT64
      CountBufferOffset) override {
    direct->ExecuteIndirect(pCommandSignature, MaxCommandCount, pArgumentBuffer, ArgumentBufferOffset, pCountBuffer, CountBufferOffset);
    eligible = false;
  }
  void STDMETHODCALLTYPE AtomicCopyBufferUINT(ID3D12Resource *pDstBuffer, UINT64 DstOffset, ID3D12Resource
      *pSrcBuffer, UINT64 SrcOffset, UINT Dependencies, ID3D12Resource *const *ppDependentResources, const
      D3D12_SUBRESOURCE_RANGE_UINT64 *pDependentSubresourceRanges) override {
    direct->AtomicCopyBufferUINT(pDstBuffer, DstOffset, pSrcBuffer, SrcOffset, Dependencies, ppDependentResources, pDependentSubresourceRanges);
    eligible = false;
  }
  void STDMETHODCALLTYPE AtomicCopyBufferUINT64(ID3D12Resource *pDstBuffer, UINT64 DstOffset, ID3D12Resource
      *pSrcBuffer, UINT64 SrcOffset, UINT Dependencies, ID3D12Resource *const *ppDependentResources, const
      D3D12_SUBRESOURCE_RANGE_UINT64 *pDependentSubresourceRanges) override {
    direct->AtomicCopyBufferUINT64(pDstBuffer, DstOffset, pSrcBuffer, SrcOffset, Dependencies, ppDependentResources, pDependentSubresourceRanges);
    eligible = false;
  }
  void STDMETHODCALLTYPE OMSetDepthBounds(FLOAT Min, FLOAT Max) override {
    direct->OMSetDepthBounds(Min, Max);
    eligible = false;
  }
  void STDMETHODCALLTYPE SetSamplePositions(UINT NumSamplesPerPixel, UINT NumPixels, D3D12_SAMPLE_POSITION
      *pSamplePositions) override {
    direct->SetSamplePositions(NumSamplesPerPixel, NumPixels, pSamplePositions);
    eligible = false;
  }
  void STDMETHODCALLTYPE ResolveSubresourceRegion(ID3D12Resource *pDstResource, UINT DstSubresource, UINT DstX, UINT
      DstY, ID3D12Resource *pSrcResource, UINT SrcSubresource, D3D12_RECT *pSrcRect, DXGI_FORMAT Format,
      D3D12_RESOLVE_MODE ResolveMode) override {
    direct->ResolveSubresourceRegion(pDstResource, DstSubresource, DstX, DstY, pSrcResource, SrcSubresource, pSrcRect, Format, ResolveMode);
    eligible = false;
  }
  void STDMETHODCALLTYPE SetViewInstanceMask(UINT Mask) override {
    direct->SetViewInstanceMask(Mask);
    eligible = false;
  }
  void STDMETHODCALLTYPE WriteBufferImmediate(UINT Count, const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER *pParams, const
      D3D12_WRITEBUFFERIMMEDIATE_MODE *pModes) override {
    direct->WriteBufferImmediate(Count, pParams, pModes);
    eligible = false;
  }
  void STDMETHODCALLTYPE SetProtectedResourceSession(ID3D12ProtectedResourceSession *pProtectedResourceSession)
      override {
    direct->SetProtectedResourceSession(pProtectedResourceSession);
    eligible = false;
  }
  void STDMETHODCALLTYPE BeginRenderPass(UINT NumRenderTargets, const D3D12_RENDER_PASS_RENDER_TARGET_DESC
      *pRenderTargets, const D3D12_RENDER_PASS_DEPTH_STENCIL_DESC *pDepthStencil, D3D12_RENDER_PASS_FLAGS Flags)
      override {
    direct->BeginRenderPass(NumRenderTargets, pRenderTargets, pDepthStencil, Flags);
    eligible = false;
  }
  void STDMETHODCALLTYPE EndRenderPass() override {
    direct->EndRenderPass();
    eligible = false;
  }
  void STDMETHODCALLTYPE InitializeMetaCommand(ID3D12MetaCommand *pMetaCommand, const void
      *pInitializationParametersData, SIZE_T InitializationParametersDataSizeInBytes) override {
    direct->InitializeMetaCommand(pMetaCommand, pInitializationParametersData, InitializationParametersDataSizeInBytes);
    eligible = false;
  }
  void STDMETHODCALLTYPE ExecuteMetaCommand(ID3D12MetaCommand *pMetaCommand, const void *pExecutionParametersData,
      SIZE_T ExecutionParametersDataSizeInBytes) override {
    direct->ExecuteMetaCommand(pMetaCommand, pExecutionParametersData, ExecutionParametersDataSizeInBytes);
    eligible = false;
  }
  void STDMETHODCALLTYPE BuildRaytracingAccelerationStructure(const
      D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC *pDesc, UINT NumPostbuildInfoDescs, const
      D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC *pPostbuildInfoDescs) override {
    direct->BuildRaytracingAccelerationStructure(pDesc, NumPostbuildInfoDescs, pPostbuildInfoDescs);
    eligible = false;
  }
  void STDMETHODCALLTYPE EmitRaytracingAccelerationStructurePostbuildInfo(const
      D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC *pDesc, UINT NumSourceAccelerationStructures,
      const D3D12_GPU_VIRTUAL_ADDRESS *pSourceAccelerationStructureData) override {
    direct->EmitRaytracingAccelerationStructurePostbuildInfo(pDesc, NumSourceAccelerationStructures, pSourceAccelerationStructureData);
    eligible = false;
  }
  void STDMETHODCALLTYPE CopyRaytracingAccelerationStructure(D3D12_GPU_VIRTUAL_ADDRESS
      DestAccelerationStructureData, D3D12_GPU_VIRTUAL_ADDRESS SourceAccelerationStructureData,
      D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE Mode) override {
    direct->CopyRaytracingAccelerationStructure(DestAccelerationStructureData, SourceAccelerationStructureData, Mode);
    eligible = false;
  }
  void STDMETHODCALLTYPE SetPipelineState1(ID3D12StateObject *pStateObject) override {
    direct->SetPipelineState1(pStateObject);
    eligible = false;
  }
  void STDMETHODCALLTYPE DispatchRays(const D3D12_DISPATCH_RAYS_DESC *pDesc) override {
    direct->DispatchRays(pDesc);
    eligible = false;
  }
  void STDMETHODCALLTYPE RSSetShadingRate(D3D12_SHADING_RATE baseShadingRate, const D3D12_SHADING_RATE_COMBINER
      *combiners) override {
    direct->RSSetShadingRate(baseShadingRate, combiners);
    eligible = false;
  }
  void STDMETHODCALLTYPE RSSetShadingRateImage(ID3D12Resource *shadingRateImage) override {
    direct->RSSetShadingRateImage(shadingRateImage);
    eligible = false;
  }
  void STDMETHODCALLTYPE DispatchMesh(UINT ThreadGroupCountX, UINT ThreadGroupCountY, UINT ThreadGroupCountZ)
      override {
    direct->DispatchMesh(ThreadGroupCountX, ThreadGroupCountY, ThreadGroupCountZ);
    eligible = false;
  }
  void STDMETHODCALLTYPE Barrier(UINT32 NumBarrierGroups, const D3D12_BARRIER_GROUP *pBarrierGroups) override {
    direct->Barrier(NumBarrierGroups, pBarrierGroups);
    if (eligible && !supported(NumBarrierGroups, pBarrierGroups)) eligible = false;
    if (eligible) compute->Barrier(NumBarrierGroups, pBarrierGroups);
  }
};

void recycle(Lane& lane, std::shared_ptr<Recording>& saved) {
  auto item = std::move(saved);
  if (!item || item.use_count() != 1 || item->refs.load() != 1) return;
  item->complete = false;
  item->direct = nullptr;
  item->original = nullptr;
  item->pending = nullptr;
  std::lock_guard lock(lane.spare_mu);
  if (lane.available < lane.spare.size()) lane.spare[lane.available++] = std::move(item);
}

void begin(Lane& lane, std::shared_ptr<Recording>& saved, ID3D12GraphicsCommandList*& list,
           ID3D12GraphicsCommandList7*& list7) {
  if (!list || !list7) {
    saved.reset();
    return;
  }
  if (!saved) {
    std::lock_guard lock(lane.spare_mu);
    if (lane.available) saved = std::move(lane.spare[--lane.available]);
  }
  if (!saved) {
    saved = std::shared_ptr<Recording>(new Recording(), [](Recording* p) { p->Release(); });
  }
  auto& r = *saved;
  r.complete = false;
  r.work = false;
  r.pending = nullptr;
  constexpr auto kind = D3D12_COMMAND_LIST_TYPE_COMPUTE;
  // A recording belongs to a single host list. Just as for the direct
  // allocator lease, re-opening it is legal only after the flight lands.
  if (r.compute) {
    if (FAILED(r.allocator->Reset()) || FAILED(r.compute->Reset(r.allocator.Get(), nullptr))) {
      saved.reset();
      return;
    }
  } else {
    ComPtr<ID3D12Device> device;
    if (FAILED(list->GetDevice(IID_PPV_ARGS(&device))) ||
        FAILED(device->CreateCommandAllocator(kind, IID_PPV_ARGS(&r.allocator))) ||
        FAILED(device->CreateCommandList(0, kind, r.allocator.Get(), nullptr, IID_PPV_ARGS(&r.compute)))) {
      saved.reset();
      return;
    }
  }
  r.original = list;
  r.direct = list7;
  r.eligible = true;
  list = &r;
  list7 = &r;
}

void restore(Recording& r, ID3D12GraphicsCommandList*& list, ID3D12GraphicsCommandList7*& list7) {
  if (list == &r) {
    list = r.original;
    list7 = r.direct;
  }
}

ID3D12CommandList* alternate(const Recording& r, ID3D12CommandList* original) {
  return r.complete && r.original == original ? r.compute.Get() : nullptr;
}

}  // namespace larp::gpu::async_lane
