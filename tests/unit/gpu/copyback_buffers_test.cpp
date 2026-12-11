// copyback/buffers.rs (copyback.h): the refusals and the calls table put back. The buffers' making, copies and
// release are refdiffed (gpu-copyback-buffers).
#include "larp/gpu/copyback.h"

#include <optional>
#include <string_view>
#include <vector>

#include "check.h"

using namespace larp;
namespace cb = larp::gpu::copyback;

#define CK(...) CHECK((__VA_ARGS__))

TEST(gpu_copyback_buffers_refusals_and_table_put_back) {
  const cb::CopybackCalls saved = cb::copyback_calls();
  cb::CopybackCalls c;
  c.is_resource = [](usize r) { return r != 1; };
  c.texture = [](usize r) -> std::optional<cb::TextureFacts> {
    if (r == 2) return std::nullopt;
    return cb::TextureFacts{r == 3 ? 0x2u : 0x1u, r == 4 ? 4u : 1u, std::nullopt};
  };
  c.host_copy_made = [](usize) { return std::shared_ptr<gpu::resource::HostTexture>(); };
  c.host_copy = [](usize) { return std::shared_ptr<gpu::resource::HostTexture>(); };
  c.title_fills = [](usize) { return false; };
  c.host_wrote = [](usize) { return false; };
  c.host_present = [] { return true; };
  cb::set_copyback_calls(c);
  cb::detail::reset_buffers();
  const u64 refused = cb::ever(20);
  CK(cb::texture_buffer(1, cb::Case::ReadMap).error() == "the texture's resource object is not one of the layer's");
  CK(cb::texture_buffer(2, cb::Case::RegionMap).error() == "the resource object is no texture, or one at a handle");
  CK(cb::texture_buffer(3, cb::Case::QueryTarget).error() == "a depth or multisampled texture");
  CK(cb::texture_buffer(4, cb::Case::WaterTarget).error() == "a depth or multisampled texture");
  CK(cb::texture_buffer(5, cb::Case::ReadMap).error() == "no host copy of the texture");
  CK(cb::ever(20) == refused + 5);
  CK(!cb::card_written(1) && !cb::card_written(3) && !cb::card_written(5));
  CK(cb::item_block(5, 0, 0, 256, 16).error() == "no host copy of the texture");
  CK(!cb::item_copy(0, 0x1234) && !cb::item_free(0x1234));
  const std::vector<std::vector<std::pair<usize, std::shared_ptr<gpu::resource::HostTexture>>>> none(2);
  CK(cb::written_from(none).empty());
  cb::forget(5);
  cb::set_copyback_calls(saved);
  CK(cb::copyback_calls().is_resource == saved.is_resource && cb::copyback_calls().texture == saved.texture);
}

// ---- Upstream #5681: an item's subresource and GetCopyableFootprints' output, checked ----

namespace {
namespace cbd = larp::gpu::copyback::detail;
using larp::gpu::copyback::CopyShape;
using larp::gpu::resource::PlacedFootprint;

CopyShape shape_of(u32 mips, u32 depth_or_array, bool volume = false, bool texture = true) {
  return CopyShape{mips, volume, depth_or_array, texture};
}
PlacedFootprint placed(u32 row_pitch, u32 depth) {
  PlacedFootprint f{};
  f.row_pitch = row_pitch;
  f.depth = depth;
  return f;
}
using O32 = std::optional<u32>;
using O64 = std::optional<u64>;
}  // namespace

TEST(gpu_copyback_item_subresource_maps_in_bounds_1d_2d_and_3d_textures) {
  const CopyShape t2 = shape_of(4, 3);
  CHECK(cbd::item_subresource(t2, 0, 0) == O32(0));
  CHECK(cbd::item_subresource(t2, 3, 0) == O32(3));
  CHECK(cbd::item_subresource(t2, 0, 1) == O32(4));
  CHECK(cbd::item_subresource(t2, 2, 2) == O32(10));
  CHECK(cbd::item_subresource(t2, 3, 2) == O32(11));
  CHECK(cbd::item_subresource(shape_of(2, 2), 1, 1) == O32(3));
  const CopyShape t3 = shape_of(5, 64, true);
  CHECK(cbd::item_subresource(t3, 0, 0) == O32(0));
  CHECK(cbd::item_subresource(t3, 4, 0) == O32(4));
  // Zero counts are taken as 1.
  const CopyShape minimal = shape_of(0, 0);
  CHECK(cbd::item_subresource(minimal, 0, 0) == O32(0));
  CHECK(!cbd::item_subresource(minimal, 1, 0).has_value());
  CHECK(!cbd::item_subresource(minimal, 0, 1).has_value());
}

TEST(gpu_copyback_item_subresource_rejects_aliasing_oob_overflow_and_non_textures) {
  // Before: (level 5, slice 0) of a 4-mip, 2-slice array was subresource 5, (level 1, slice 1)'s.
  const CopyShape array = shape_of(4, 2);
  CHECK(!cbd::item_subresource(array, 4, 0).has_value());
  CHECK(!cbd::item_subresource(array, 5, 0).has_value());
  CHECK(!cbd::item_subresource(array, 0, 2).has_value());
  CHECK(!cbd::item_subresource(array, 3, 2).has_value());
  CHECK(!cbd::item_subresource(array, 1, 0x4000'0000).has_value());
  CHECK(!cbd::item_subresource(array, ~u32{0}, 1).has_value());
  CHECK(!cbd::item_subresource(array, 0, ~u32{0}).has_value());
  const CopyShape vol = shape_of(3, 16, true);
  CHECK(!cbd::item_subresource(vol, 3, 0).has_value());
  CHECK(!cbd::item_subresource(vol, ~u32{0}, 0).has_value());
  CHECK(!cbd::item_subresource(shape_of(1, 1, false, false), 0, 0).has_value());
}

TEST(gpu_copyback_footprint_bytes_rejects_d3d12_failure_sentinels_zeros_and_overflow) {
  PlacedFootprint failed{};
  failed.offset = ~u64{0};
  failed.width = failed.height = failed.depth = failed.row_pitch = ~u32{0};
  CHECK(!cbd::footprint_bytes(failed, ~u32{0}, ~u64{0}).has_value());
  const PlacedFootprint valid = placed(512, 1);
  CHECK(!cbd::footprint_bytes(valid, 4, 0).has_value());
  CHECK(!cbd::footprint_bytes(valid, 4, ~u64{0}).has_value());
  CHECK(!cbd::footprint_bytes(valid, 0, 2048).has_value());
  CHECK(!cbd::footprint_bytes(valid, ~u32{0}, 2048).has_value());
  CHECK(!cbd::footprint_bytes(placed(0, 1), 4, 2048).has_value());
  CHECK(!cbd::footprint_bytes(placed(~u32{0}, 1), 4, 2048).has_value());
  CHECK(!cbd::footprint_bytes(placed(512, ~u32{0}), 4, 2048).has_value());
  PlacedFootprint bad_offset = valid;
  bad_offset.offset = ~u64{0};
  CHECK(!cbd::footprint_bytes(bad_offset, 4, 2048).has_value());
  CHECK(!cbd::footprint_bytes(placed(0xFFFF'FF00u, 1024), 0x1000'0000, 1024).has_value());
}

TEST(gpu_copyback_footprint_bytes_computes_whole_padded_2d_and_3d_sizes) {
  const PlacedFootprint fp2d = placed(512, 1);
  CHECK(cbd::footprint_bytes(fp2d, 4, 512 * 3 + 64) == O64(2048));
  CHECK(cbd::footprint_bytes(fp2d, 4, 4096) == O64(4096));
  CHECK(cbd::footprint_bytes(placed(256, 0), 8, 256 * 7 + 16) == O64(2048));
  CHECK(cbd::footprint_bytes(placed(256, 6), 4, 256 * (4 * 6 - 1) + 64) == O64(256 * 4 * 6));
}

TEST(gpu_copyback_apply_item_pitch_accepts_valid_pitch_and_keeps_host_pitch_on_rejection) {
  PlacedFootprint fp = placed(512, 2);
  const u32 rows = 4;
  const u64 total = 512 * 7 + 64;
  CHECK(cbd::apply_item_pitch(fp, rows, total, 1024) == O64(1024 * 4 * 2));
  CHECK(fp.row_pitch == 1024);
  CHECK(!cbd::apply_item_pitch(fp, rows, total, 512).has_value());
  CHECK(fp.row_pitch == 1024);
  CHECK(!cbd::apply_item_pitch(fp, rows, total, 1024 + 128).has_value());
  CHECK(fp.row_pitch == 1024);
  PlacedFootprint huge = placed(256, 1024);
  CHECK(!cbd::apply_item_pitch(huge, 0x1000'0000, 1024, 0xFFFF'FF00u).has_value());
  CHECK(huge.row_pitch == 256);
}
