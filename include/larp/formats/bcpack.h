// BCPack: lossless packing of BC1-BC7 block streams, as the console's
// DirectStorage hardware unpacks them. Decode only; BC2 is left out (no
// title data uses it).
//
// A packed stream has no header. It is 12 or 16 interleaved rANS *lanes*;
// each lane is a run of fragments (header byte, length, payload) coded with
// one of 128 static models, and a fixed schedule decides which lane takes
// the next input byte. The lanes' symbols form one record per block: two
// back references (to one of the last 256 blocks, or to a per-format
// dictionary that stands in for blocks -1 to -255) and the residuals of the
// endpoints and indices against them. The models, the index rank tables,
// the BC7 control codes and the dictionaries are constants of the format,
// kept in `bcpack-tables.bin` (see builtin()).
#pragma once

#include <span>

#include "larp/core/base.h"

namespace larp::bcpack {

struct Tables;  // opaque

// Bytes of the table file (see parse()).
inline constexpr usize kTablesSize =
    usize{128} * 9 * 2 + 256 + 64 + 256 + 64 + 64 + usize{512} * 2 +
    usize{255} * (6 + 16 + 8 + 32 + 2 + 16 + 4 + 32 + 25 + 33 + 50 + 66);

// The decoder's version: raise it whenever decode() can produce other bytes
// for the same input (the DirectStorage result store keys on it).
inline constexpr u32 kDecoderVersion = 1;

// The embedded table file, as shipped (for identities; parse() reads it).
[[nodiscard]] std::span<const u8> builtin_blob() noexcept;

// The tables larp ships with: parsed once from the embedded table file
// (thread-safe function-local static).
[[nodiscard]] Result<const Tables*> builtin() noexcept;

// Reads the table file: 128 x 9 u16 model frequencies (per bucket, the
// frequency of each of its symbols), the rank tables (BC1 256 B, BC3
// alpha 64 B and colour 256 B, BC4 64 B, BC5 64 B), 512 u16 BC7 control
// words, then 255 dictionary entries per format in format order: BC1
// 6 + 16 B, BC3 8 + 32 B, BC4 2 + 16 B, BC5 4 + 32 B, BC6H (u8 mode,
// 12 u16, u8 mode, 16 i16), BC7 (u16 control, 24 u16, 2 u8, 32 i16).
// Little-endian, no padding. Every model must tile 65536.
// Heap-allocated; free with destroy().
[[nodiscard]] Result<Tables*> parse(std::span<const u8> blob) noexcept;
// parse(), with the BC7 dictionary's indices read as before the fix when
// `old_bc7` is set (see old_bc7_reading()).
[[nodiscard]] Result<Tables*> parse_with(std::span<const u8> blob, bool old_bc7) noexcept;
// `LARP_BCPACK_OLD_BC7=1`: read the BC7 dictionary's indices as before the
// fix (skip the word after the widths, 31 indices), for an A/B. Off by
// default: that reading differs from the console's decoder.
[[nodiscard]] bool old_bc7_reading() noexcept;
void destroy(Tables*) noexcept;

// Unpacks `src` (BC number `bc`, 1 and 3-7) into `dst`, whose length gives
// the block count (dst.size() is the exact decoded size). The stream carries
// no size: bytes after the last one the lanes need are ignored, a stream
// that runs out is an error. Pure, reentrant.
// On a failure found while rebuilding blocks (BC6H/BC7), the blocks before
// the failing one have already been written to dst (as in the Rust).
[[nodiscard]] Result<void> decode(u8 bc, std::span<const u8> src, std::span<u8> dst,
                                  const Tables& t) noexcept;

namespace detail {
// For the tests: 0 decodes the lanes one at a time even where the processor has AVX2, -1 (the default)
// lets the processor decide. Mode 1 also selects packed BC1 and BC7 mode 4 reconstruction on
// little-endian hosts. Mode 0 always takes the original scalar reconstruction.
// Outside tests LARP_BCPACK_PACKED=1 opts into the packed path.
void lanes_for_tests(int which) noexcept;
}  // namespace detail

}  // namespace larp::bcpack
