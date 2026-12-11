// Port of larp-formats texture.rs's layout tests: the depth pitch a volume
// copy needs, a thick 3D mip chain's offsets and tail, and detile()/tile()
// against offset() element by element over the 2D swizzles, sizes and mips,
// wide pitches, 3D thick and 1D textures, and buffers at odd addresses with
// tight pitches. (The swizzle-table and reference-walk tests read the
// layout's private tables.)
#include <bit>
#include <cstring>
#include <vector>

#include "check.h"
#include "larp/formats/texture.h"

using namespace larp;
using tex::Dimension;
using tex::Swizzle;

namespace {

tex::Desc desc(Dimension dimension, u32 width, u32 height, u32 depth, u32 mips, u32 element_bytes, u32 block,
               Swizzle swizzle) {
  tex::Desc d;
  d.dimension = dimension;
  d.width = width;
  d.height = height;
  d.depth = depth;
  d.mips = mips;
  d.element_bytes = element_bytes;
  d.block = block;
  d.samples = 1;
  d.swizzle = swizzle;
  return d;
}

void fill_pattern(std::span<u8> buf, u64 seed) {
  u64 x = seed ^ 0x9e37'79b9'7f4a'7c15ull;
  for (usize at = 0; at < buf.size(); at += 8) {
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    const u64 v = x * 0x2545'f491'4f6c'dd1dull;
    std::memcpy(buf.data() + at, &v, std::min<usize>(8, buf.size() - at));
  }
}

u16 site_of(const Result<void>& r) { return r.has_value() ? u16{99} : r.error().site; }

usize round_up(usize v, usize to) { return (v + to - 1) / to * to; }

// Every element detile() writes and tile() writes back is the one offset()
// names; detile() also reads a tiled buffer cut to bytes_from(mip).
// Returns the number of differences.
usize verify_layout(const tex::Desc& d, usize extra_row_pad) {
  const auto made = tex::Layout::make(d);
  if (!made || !made->addressable()) return 1;
  const tex::Layout& layout = *made;
  std::vector<u8> tiled(static_cast<usize>(layout.size));
  fill_pattern(tiled, 0x1234'5678);
  const usize bpe = d.element_bytes;
  const u32 slices = d.dimension == Dimension::Tex3d ? 1 : layout.slices;
  usize wrong = 0;
  for (u32 mip = 0; mip < d.mips; ++mip) {
    const tex::Mip& m = layout.mips[mip];
    const usize row_bytes = usize{m.width} * bpe;
    const usize row_pitch = round_up(row_bytes + extra_row_pad, 256);
    const usize depth_pitch = row_pitch * m.height;
    const usize linear_len = depth_pitch * m.depth;
    std::vector<u8> linear(linear_len, 0xAA);
    for (u32 slice = 0; slice < slices; ++slice) {
      std::fill(linear.begin(), linear.end(), u8{0xAA});
      if (!layout.detile(tiled, mip, slice, linear, row_pitch, depth_pitch)) return wrong + 1;
      std::vector<u8> retiled(static_cast<usize>(layout.size), 0x5A);
      if (!layout.tile(retiled, mip, slice, linear, row_pitch, depth_pitch)) return wrong + 1;
      for (u32 z = 0; z < m.depth; ++z) {
        const u32 z_arg = d.dimension == Dimension::Tex3d ? z : slice;
        for (u32 y = 0; y < m.height; ++y) {
          for (u32 x = 0; x < m.width; ++x) {
            const auto off = layout.offset(mip, x, y, z_arg);
            if (!off) return wrong + 1;
            const usize at = static_cast<usize>(*off);
            const usize lin = z * depth_pitch + y * row_pitch + x * bpe;
            if (std::memcmp(&linear[lin], &tiled[at], bpe) != 0 || std::memcmp(&retiled[at], &tiled[at], bpe) != 0) {
              if (wrong++ < 4)
                std::printf("  swizzle %u bpe %zu %ux%ux%u mip %u (%u,%u,%u)\n", d.swizzle.value, bpe, d.width,
                            d.height, d.depth, mip, x, y, z);
            }
          }
        }
      }
      const usize min_bytes = static_cast<usize>(layout.bytes_from(mip));
      if (min_bytes < tiled.size()) {
        std::vector<u8> linear_min(linear_len, 0x55);
        if (!layout.detile(std::span<const u8>(tiled).first(min_bytes), mip, slice, linear_min, row_pitch,
                           depth_pitch))
          return wrong + 1;
        for (u32 z = 0; z < m.depth; ++z)
          for (u32 y = 0; y < m.height; ++y) {
            const usize row = z * depth_pitch + y * row_pitch;
            if (std::memcmp(&linear_min[row], &linear[row], row_bytes) != 0) ++wrong;
          }
      }
    }
  }
  return wrong;
}

}  // namespace

TEST(texture_volume_depth_pitch_must_cover_the_last_active_row) {
  const u8 pixels[12] = {1, 2, 0xcc, 0xcc, 3, 4, 5, 6, 0xcc, 0xcc, 7, 8};
  for (const Swizzle swizzle : {Swizzle::kLinear, Swizzle::k4kbS}) {
    const auto made = tex::Layout::make(desc(Dimension::Tex3d, 2, 2, 2, 2, 1, 1, swizzle));
    REQUIRE(made.has_value());
    const tex::Layout& layout = *made;
    std::vector<u8> tiled(static_cast<usize>(layout.size), 0xaa);
    u8 back[12];
    std::memset(back, 0xcc, sizeof back);
    for (const usize pitch : {usize{0}, usize{5}}) {
      CHECK(site_of(layout.tile(tiled, 0, 0, pixels, 4, pitch)) == 2);
      CHECK(std::all_of(tiled.begin(), tiled.end(), [](u8 b) { return b == 0xaa; }));
      CHECK(site_of(layout.detile(tiled, 0, 0, back, 4, pitch)) == 2);
      CHECK(std::all_of(std::begin(back), std::end(back), [](u8 b) { return b == 0xcc; }));
    }
    // The next slice may start right after the last active pixel.
    CHECK(layout.tile(tiled, 0, 0, pixels, 4, 6).has_value());
    CHECK(layout.detile(tiled, 0, 0, back, 4, 6).has_value());
    CHECK(std::memcmp(back, pixels, 12) == 0);
    // Mip 1 has one slice and needs no depth pitch.
    const u8 one[1] = {42};
    CHECK(layout.tile(tiled, 1, 0, one, 1, 0).has_value());
    u8 mip[1] = {0};
    CHECK(layout.detile(tiled, 1, 0, mip, 1, 0).has_value());
    CHECK(mip[0] == 42);
  }
}

TEST(texture_thick_3d_mip_chain_shrinks_and_round_trips) {
  // SW_64KB_S, RGBA8, 128x128x64, the full chain.
  tex::TextureDesc td;
  td.dimension = Dimension::Tex3d;
  td.width = 128;
  td.height = 128;
  td.depth_or_array = 64;
  td.mips = 0;
  td.format = 28;
  td.samples = 1;
  td.swizzle = Swizzle::k64kbS;
  const auto t = tex::Texture::make(td);
  REQUIRE(t.has_value());
  const tex::Layout& l = t->planes[0].layout;
  CHECK(l.thick);
  CHECK((l.block == std::array<u32, 3>{32, 32, 16}));
  CHECK(l.first_tail_mip == 3);
  // mip 2 (32x32x16): 64 KiB at 64 KiB; mip 1 (64x64x32): 512 KiB at
  // 128 KiB; mip 0 (128x128x64): 4096 KiB at 640 KiB.
  CHECK(l.mips[2].offset == 64 * 1024);
  CHECK(l.mips[1].offset == 128 * 1024);
  CHECK(l.mips[0].offset == 640 * 1024);
  CHECK(l.size == 4736 * 1024);
  std::vector<std::pair<u64, u64>> ranges;
  std::vector<u8> tiled(static_cast<usize>(l.size));
  for (u32 mip = 0; mip < l.mips.size(); ++mip) {
    const tex::Mip& m = l.mips[mip];
    if (m.tail) {
      const auto at = l.offset(mip, 0, 0, 0);
      CHECK(at.has_value() && *at == m.tail->offset);
    } else {
      ranges.emplace_back(m.offset, m.offset + u64{m.pitch} * m.rows * m.depth_pitch * 4);
    }
    const usize row_pitch = usize{m.width} * 4, depth_pitch = m.height * row_pitch, len = m.depth * depth_pitch;
    std::vector<u8> src(len);
    for (usize i = 0; i < len; ++i) src[i] = static_cast<u8>((static_cast<u32>(i) + mip * 17) & 0xff);
    CHECK(l.tile(tiled, mip, 0, src, row_pitch, depth_pitch).has_value());
    std::vector<u8> round(len);
    CHECK(l.detile(tiled, mip, 0, round, row_pitch, depth_pitch).has_value());
    if (round != src) std::printf("  mip %u differs\n", mip);
    CHECK(round == src);
  }
  std::sort(ranges.begin(), ranges.end());
  for (usize k = 1; k < ranges.size(); ++k) CHECK(ranges[k - 1].second <= ranges[k].first);
  for (const auto& r : ranges) CHECK(r.first >= l.alignment);
}

TEST(texture_thick_3d_tall_depth_does_not_enter_the_tail_too_early) {
  // 16x16x64 in 32x32x16 blocks: width and height fit the tail, depth only
  // from mip 2 (4x4x16).
  tex::TextureDesc td;
  td.dimension = Dimension::Tex3d;
  td.width = 16;
  td.height = 16;
  td.depth_or_array = 64;
  td.mips = 0;
  td.format = 28;
  td.samples = 1;
  td.swizzle = Swizzle::k64kbS;
  const auto t = tex::Texture::make(td);
  REQUIRE(t.has_value());
  const tex::Layout& l = t->planes[0].layout;
  CHECK(l.first_tail_mip == 2);
  CHECK(!l.mips[0].tail.has_value());
  CHECK(!l.mips[1].tail.has_value());
  CHECK(l.mips[2].tail.has_value());
}

TEST(texture_blocks_are_powers_of_two_and_tile_detile_round_trips) {
  struct Case {
    Dimension dim;
    Swizzle swizzle;
    u32 bpe, width, height, depth;
  };
  const Case cases[] = {
      {Dimension::Tex2d, Swizzle::kLinear, 4, 37, 19, 1},
      {Dimension::Tex2d, Swizzle::k64kbS, 4, 128, 64, 1},
      {Dimension::Tex2d, Swizzle::k64kbD, 16, 64, 32, 1},
      {Dimension::Tex3d, Swizzle::k64kbS, 4, 32, 16, 12},
  };
  for (const Case& c : cases) {
    const auto made = tex::Layout::make(desc(c.dim, c.width, c.height, c.depth, 2, c.bpe, 1, c.swizzle));
    REQUIRE(made.has_value());
    for (const u32 side : made->block) CHECK(std::has_single_bit(side));
    const usize row_pitch = usize{c.width} * c.bpe, depth_pitch = row_pitch * c.height;
    std::vector<u8> linear(depth_pitch * c.depth);
    for (usize i = 0; i < linear.size(); ++i) linear[i] = static_cast<u8>((i * 31 + 7) & 0xff);
    std::vector<u8> tiled(static_cast<usize>(made->size));
    CHECK(made->tile(tiled, 0, 0, linear, row_pitch, depth_pitch).has_value());
    std::vector<u8> round(linear.size());
    CHECK(made->detile(tiled, 0, 0, round, row_pitch, depth_pitch).has_value());
    CHECK(round == linear);
  }
}

TEST(texture_detile_and_tile_match_offset_across_2d_swizzles_sizes_and_mips) {
  // Powers of two, odd and unaligned sizes, partial and several macro
  // tiles, and mip tails.
  struct Shape {
    u32 w, h, depth, mips;
  };
  const Shape shapes[] = {{1, 1, 1, 1}, {3, 5, 1, 1}, {13, 7, 1, 4}, {65, 67, 1, 7}, {128, 128, 2, 8}, {260, 132, 1, 5}};
  usize wrong = 0;
  for (const Swizzle swizzle : {Swizzle::kLinear, Swizzle::k256bS, Swizzle::k256bD, Swizzle::k4kbS, Swizzle::k4kbD,
                                Swizzle::k64kbS, Swizzle::k64kbD})
    for (const u32 bpe : {1u, 2u, 4u, 8u, 16u}) {
      const u32 blk = bpe >= 8 ? 4 : 1;
      for (const Shape& s : shapes)
        wrong += verify_layout(desc(Dimension::Tex2d, s.w * blk, s.h * blk, s.depth, s.mips, bpe, blk, swizzle), 0);
    }
  CHECK(wrong == 0);
}

TEST(texture_detile_and_tile_match_offset_for_wide_pitches) {
  usize wrong = 0;
  for (const Swizzle swizzle : {Swizzle::k64kbS, Swizzle::k64kbD, Swizzle::k4kbS, Swizzle::k4kbD})
    for (const u32 bpe : {1u, 2u, 4u, 8u, 16u})
      wrong += verify_layout(desc(Dimension::Tex2d, 197, 131, 1, 4, bpe, 1, swizzle), 512);
  CHECK(wrong == 0);
}

TEST(texture_detile_and_tile_match_offset_for_3d_thick_and_1d) {
  usize wrong = 0;
  for (const Swizzle swizzle : {Swizzle::kLinear, Swizzle::k4kbS, Swizzle::k64kbS})
    for (const u32 bpe : {1u, 2u, 4u, 8u, 16u})
      wrong += verify_layout(desc(Dimension::Tex3d, 35, 19, 19, 4, bpe, 1, swizzle), 0);
  for (const Swizzle swizzle : {Swizzle::kLinear, Swizzle::k256bS, Swizzle::k4kbS, Swizzle::k64kbS})
    for (const u32 bpe : {1u, 4u, 16u}) wrong += verify_layout(desc(Dimension::Tex1d, 137, 1, 3, 3, bpe, 1, swizzle), 0);
  CHECK(wrong == 0);
}

TEST(texture_detile_and_tile_handle_unaligned_buffers_and_tight_pitches) {
  const auto made = tex::Layout::make(desc(Dimension::Tex2d, 133, 71, 1, 1, 4, 1, Swizzle::k64kbS));
  REQUIRE(made.has_value());
  const tex::Layout& layout = *made;
  const tex::Mip& m = layout.mips[0];
  const usize size = static_cast<usize>(layout.size);
  const usize row_pitch = usize{m.width} * 4 + 3, depth_pitch = row_pitch * m.height;
  std::vector<u8> tiled_buf(size + 3);
  fill_pattern(tiled_buf, 0xABCD'EF01);
  const std::span<const u8> tiled(tiled_buf.data() + 1, size);
  std::vector<u8> linear_buf(depth_pitch + 3, 0xEE);
  const std::span<u8> linear(linear_buf.data() + 1, depth_pitch);
  std::vector<u8> retiled_buf(size + 3, 0x33);
  const std::span<u8> retiled(retiled_buf.data() + 1, size);
  REQUIRE(layout.detile(tiled, 0, 0, linear, row_pitch, depth_pitch).has_value());
  REQUIRE(layout.tile(retiled, 0, 0, linear, row_pitch, depth_pitch).has_value());
  usize wrong = 0;
  for (u32 y = 0; y < m.height; ++y)
    for (u32 x = 0; x < m.width; ++x) {
      const auto off = layout.offset(0, x, y, 0);
      REQUIRE(off.has_value());
      const usize at = static_cast<usize>(*off), lin = y * row_pitch + x * 4;
      if (std::memcmp(&linear[lin], &tiled[at], 4) != 0 || std::memcmp(&retiled[at], &tiled[at], 4) != 0) ++wrong;
    }
  CHECK(wrong == 0);
}
