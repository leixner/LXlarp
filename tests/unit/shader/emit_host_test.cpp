#include "larp/shader/emit/host.h"

#ifdef _WIN32

#include <cstdio>
#include <mutex>

#include "check.h"

using namespace larp::shader::emit::host;

TEST(shader_emit_host_warp_builds_stub_graphics_pipeline) {
  std::lock_guard<std::mutex> guard(gpu_test_lock());
  auto host = Host::create(/*force_warp=*/true);
  if (!host) {
    // Host::create needs shader model 6.6, as host.rs does; WARP and the inbox D3D12 of
    // Windows 10 stop at 6.2/6.5.
    std::printf("  (no host D3D12 device: %s; the stub pipeline not built)\n", host.error().c_str());
    return;
  }

  const auto ps = stub_ps();
  const auto vs = stub_vs(ps);
  CHECK(vs.has_value());
  if (!vs) return;

  auto built = host->pipeline(*vs, ps);
  CHECK(built.has_value());
  if (!built) return;
  CHECK(static_cast<bool>(built->first));
  CHECK(static_cast<bool>(built->second));
}

#endif
