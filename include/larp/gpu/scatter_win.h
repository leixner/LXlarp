#pragma once

#include "larp/gpu/host_copies.h"
#include "larp/gpu/host_lists.h"

namespace larp::gpu::host {
// Records all copies or none. Scratch belongs to the command list until its submission finishes.
bool scatter_heap(ID3D12Device* device, Small& list, std::span<const CopyRef> copies,
                  const copy_stream::Runs& runs, u64& records, u64& bytes);
}  // namespace larp::gpu::host
