#pragma once

#include "larp/shader/emit/bitcode.h"
#include "larp/shader/emit/container.h"
#include "larp/shader/emit/emit.h"

namespace larp::shader::emit {

// Offline pipeline specialization. Both stages belong to the same
// pipeline. Never install either as a generic translation for its hash.
struct MeshPair {
  HostShader mesh;
  HostShader pixel;
  usize removed = 0;
};
[[nodiscard]] std::optional<MeshPair> link_mesh(std::span<const u8> mesh, std::span<const u8> pixel,
                                                bool pack_columns = false);

namespace bitcode {
// Each entry maps an old signature element to its retained ID, or
// to kOmitted. A nonzero column mask packs the retained components in
// increasing order within the original row, preserving the starting column.
inline constexpr u32 kOmitted = ~u32{0};
bool remap_signature(Module& m, std::span<const u32> ids, bool pixel, std::span<const u8> masks = {});
}
}  // namespace larp::shader::emit
