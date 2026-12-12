#pragma once
#include "larp/core/base.h"

struct ID3D12Heap;
struct ID3D12Resource;

namespace larp::gpu::host {
struct Host;
struct FedBuffer {
  ID3D12Resource* buffer = nullptr;
  ID3D12Heap* heap = nullptr;
  u8* data = nullptr;
};
// The caller owns both references. The mapping remains valid while the buffer lives.
[[nodiscard]] FedBuffer mapped_fed_buffer(Host& host, u64 size, u64 lead);
}  // namespace larp::gpu::host
