// The warm manifest's identity leaves out the variables Neo's launchers and menu set (Rust patch common/0006,
// pipeline/manifest/neo_runtime.rs's tests).
#include <string_view>

#include "check.h"
#include "larp/gpu/pipeline_parts.h"

namespace mf = larp::gpu::pipeline::manifest;

TEST(gpu_manifest_menu_and_launcher_variables_leave_the_identity_alone) {
  for (const std::string_view key : {"LARP_DISPLAY_MODE", "LARP_FRAME_RATE", "LARP_DATA_DIR", "LARP_DS_TRIGGERS",
                                     "LARP_PANEL_CORNER", "LARP_NEO_PIPELINES_AHEAD", "LARP_ASYNC_PIPELINES",
                                     "larp_perf_overlay"})
    CHECK(!mf::detail::affects_blobs(key));
}

TEST(gpu_manifest_variables_that_may_change_a_description_still_count) {
  for (const std::string_view key : {"LARP_GRAPHICS_MODE", "LARP_HDR", "LARP_SHADER_OPT", "VKD3D_CONFIG", "LARP_DSX"})
    CHECK(mf::detail::affects_blobs(key));
}
