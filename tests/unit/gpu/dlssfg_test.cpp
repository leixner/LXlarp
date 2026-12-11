// dlssfg.rs part 1: the Rust's own tests of these parts (dlssg_version_tests, give_up_tests, the failed evaluation's
// words, Streamline's projection) and what is asked against what is offered, the calls table saved and restored.
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/dlss.h"
#include "larp/gpu/dlssfg.h"

using namespace larp;
namespace fg = larp::gpu::dlssfg;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct Calls {
  fg::DlssfgCalls before = fg::dlssfg_calls();
  Calls() {
    fg::DlssfgCalls c;
    c.effective_max_generated = [](u32 raw) { return raw; };
    c.mfg_status_note = []() -> std::optional<std::string> { return std::nullopt; };
    c.slfg_status = []() -> std::optional<std::string> { return std::nullopt; };
    c.upscaler_on = [] { return true; };
    c.env = [](const char*) -> std::optional<std::string> { return std::nullopt; };
    c.log = [](int, const std::string&) {};
    fg::set_dlssfg_calls(c);
    fg::detail::reset_for_tests();
  }
  ~Calls() {
    fg::detail::reset_for_tests();
    fg::set_dlssfg_calls(before);
  }
};

std::vector<u8> fixed(u32 structure, std::array<u16, 4> v) {
  std::vector<u8> out;
  for (const u32 w : {0xFEEF'04BDu, structure, u32{v[0]} << 16 | v[1], u32{v[2]} << 16 | v[3]}) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<u8>(w >> (8 * i)));
  }
  return out;
}

}  // namespace

TEST(dlssfg_a_file_version_is_read_from_the_version_resource) {
  std::vector<u8> file = {0x4D, 0x5A, 0x90, 0x00, 0x03};
  const auto f = fixed(0x0001'0000, {310, 2, 1, 0});
  file.insert(file.end(), f.begin(), f.end());
  file.insert(file.end(), 16, 0);
  CK(fg::file_version(file) == std::array<u16, 4>{310, 2, 1, 0});
  // The signature in code before the resource, with other bytes behind it, is passed over.
  std::vector<u8> code = fixed(0x00D8'850F, {442, 0, 18432, 0});
  code.insert(code.end(), file.begin(), file.end());
  CK(fg::file_version(code) == std::array<u16, 4>{310, 2, 1, 0});
  CK(!fg::file_version(fixed(0x0002'0000, {1, 2, 3, 4})).has_value());
}

TEST(dlssfg_the_models_version_and_place_are_said) {
  CK(fg::dlssg_version_said(std::array<u16, 4>{310, 2, 1, 0}, std::nullopt) ==
     "the nvngx_dlssg.dll loaded is version 310.2.1.0");
  CK(fg::dlssg_version_said(std::nullopt, std::nullopt).starts_with("no nvngx_dlssg.dll is loaded"));
  int asked = 0;
  CK(!fg::count_note(3u, true, [&] { return (++asked, std::string("v")); }).has_value());
  CK(asked == 0);
  const auto note = fg::count_note(std::nullopt, false, [&] { return (++asked, std::string("v")); });
  CK(asked == 1 && note && note->find("larp.exe's folder") != std::string::npos);
}

TEST(dlssfg_a_generator_is_given_up_at_the_eighth_failure_in_a_row) {
  for (u32 f = 0; f < 8; ++f) CK(!fg::gives_up(f));
  CK(fg::gives_up(8) && fg::gives_up(9));
  CK(fg::failures_in_a_row("x") == "8 generations failed in a row, the last: x");
  const auto said = fg::to_try(fg::Generator::Dlss, true, [] { return std::string("V"); });
  CK(said && said->starts_with("another version of nvngx_dlssg.dll in the model folder LARP_DLSS_PATH (V), or another "
                               "generator"));
  CK(!fg::to_try(fg::Generator::Fsr, true, [] { return std::string("V"); }).has_value());
  CK(fg::evaluation_failure(0xBAD0'0005).starts_with("an evaluation returned 0xbad00005 (InvalidParameter: "));
}

TEST(dlssfg_asked_within_offered_and_given_up) {
  Calls calls;
  fg::detail::State& s = fg::detail::state();
  CK(fg::ask(3) == 0);  // nothing prepared
  CK(fg::offered().error().starts_with("DLSS: the layer does not answer the title's upscaler"));
  s.offered[fg::index(fg::Generator::Dlss)].set(3u);
  s.offered[fg::index(fg::Generator::Fsr)].set(1u);
  CK(fg::ask(9) == 3 && fg::asked() == 5);
  CK(fg::status() == "status.fg_next_present status.fg_most");
  fg::give_up(fg::Generator::Dlss, "why", [] { return std::optional<std::string>(); });
  CK(fg::chosen() == fg::Generator::Fsr && fg::wanted().second == 1);
  CK(fg::offered_by(fg::Generator::Dlss).error() == "given up for the rest of the run: why");
  fg::ask_generator(1);
  CK(fg::offered().error() == "DLSS: given up for the rest of the run: why");
  fg::ask_generator(9);
  CK(fg::chosen() == fg::Generator::Fsr);
}

TEST(dlssfg_the_pacers_steps) {
  using std::chrono::milliseconds;
  CK(fg::clamp_step(milliseconds(1)) == milliseconds(4) && fg::clamp_step(milliseconds(500)) == milliseconds(160));
  CK(fg::anchor_wait_cap(milliseconds(32), 1) == milliseconds(15));
  const fg::Instant t{};
  std::deque<std::pair<fg::Instant, fg::Shown>> w = {
      {t + milliseconds(1), fg::Shown{false, 0}}, {t + milliseconds(2), fg::Shown{false, 1}},
      {t + milliseconds(3), fg::Shown{true, 0}}, {t + milliseconds(9), fg::Shown{false, 2}}};
  const auto due = fg::take_due(w, t + milliseconds(5));
  CK(due && due->first.kept && due->second == 2 && w.size() == 1);
}

TEST(dlssfg_streamline_projection_maps_depth_and_inverts_clip_space) {
  const f32 near = 0.2f;
  for (const f32 far : {900.0f, INFINITY, std::numeric_limits<f32>::max()}) {
    for (const bool inverted : {false, true}) {
      const std::array<f32, 2> planes = inverted ? std::array<f32, 2>{far, near} : std::array<f32, 2>{near, far};
      const auto p = fg::StreamlineProjection::make(planes, 1.0f, {2560, 1080}, inverted);
      CK(p.has_value());
      if (!p) continue;
      const auto& m = p->to_clip;
      const auto depth = [&](f32 z) { return m[2][2] + m[3][2] / z; };
      const f32 near_depth = inverted ? 1.0f : 0.0f;
      CK(std::abs(depth(near) - near_depth) < 1e-6f);
      CK(std::abs(depth(far) - (1.0f - near_depth)) < 1e-6f);
      CK(std::abs(m[1][1] / m[0][0] - 2560.0f / 1080.0f) < 1e-6f);
      CK(std::isfinite(p->far_plane));
      fg::M4 a{};
      fg::M4 b{};
      for (usize i = 0; i < 4; ++i) {
        for (usize j = 0; j < 4; ++j) {
          a[i][j] = m[i][j];
          b[i][j] = p->from_clip[i][j];
        }
      }
      const fg::M4 round = fg::mul(a, b);
      for (usize i = 0; i < 4; ++i) {
        for (usize j = 0; j < 4; ++j) CK(std::abs(round[i][j] - (i == j ? 1.0 : 0.0)) < 1e-6);
      }
    }
  }
}

// Neo 0007 (#4191): with no fsr\ folder the menu said only that the layer does not answer the title's upscaler, not
// that the runtime is missing (upstream's a_generator_not_prepared_says_why_its_runtime_is_not_there).
TEST(dlssfg_a_generator_not_prepared_says_why_its_runtime_is_not_there) {
  const std::string said = fg::no_upscaler("no fsr/amd_fidelityfx_loader_dx12.dll");
  CK(said.starts_with("its runtime is not there (no fsr/amd_fidelityfx_loader_dx12.dll)"));
  CK(fg::no_upscaler(std::nullopt) == fg::kNoUpscaler);
  Calls calls;
  larp::gpu::dlss::detail::reset_for_tests();
  larp::gpu::dlss::missing(larp::gpu::dlss::kFsr, "no fsr/x.dll");
  CK(fg::offered_by(fg::Generator::Fsr).error() ==
     "its runtime is not there (no fsr/x.dll), so the layer does not answer the title's upscaler");
  CK(fg::offered_by(fg::Generator::Dlss).error() == fg::kNoUpscaler);
  CK(fg::offered_by(fg::Generator::Mvfg).error() == fg::kNoUpscaler);
  larp::gpu::dlss::detail::reset_for_tests();
}

// ---- Streamline's camera (upstream #3838, dlssfg.rs streamline_camera_tests) ----

namespace {

constexpr f32 kNear = 0.2f;
constexpr f32 kFar = 900.0f;
constexpr f32 kFovDegrees = 60.0f;

f32 radians(f32 degrees) { return degrees * static_cast<f32>(std::numbers::pi / 180.0); }

// A camera at `at`, turned by `yaw` radians about its up axis; the dispatch's depth inverted (its planes swapped).
fg::View cam_view(std::array<f32, 3> at, f32 yaw) {
  const f32 s = std::sin(yaw);
  const f32 c = std::cos(yaw);
  fg::Camera camera;
  camera.matrix = {{{c, 0.0f, -s, 0.0f}, {0.0f, 1.0f, 0.0f, 0.0f}, {s, 0.0f, c, 0.0f}, {at[0], at[1], at[2], 1.0f}}};
  camera.near_plane = kNear;
  camera.far_plane = kFar;
  camera.fov_degrees = kFovDegrees;
  camera.aspect = 16.0f / 9.0f;
  const auto v = fg::View::of(camera, fg::ViewInputs{{kFar, kNear}, radians(kFovDegrees), true});
  return *v;
}

fg::StreamlineProjection sl_projection() {
  return *fg::StreamlineProjection::make({kFar, kNear}, radians(kFovDegrees), {1280, 720}, true);
}

using P3 = std::array<f64, 3>;

// A point of the world in a view's clip space, divided.
P3 seen(const fg::View& view, P3 point) {
  const auto through = [](const fg::M4& m, std::array<f64, 4> v) {
    std::array<f64, 4> out{};
    for (usize j = 0; j < 4; ++j)
      for (usize k = 0; k < 4; ++k) out[j] += v[k] * m[k][j];
    return out;
  };
  const auto clip = through(view.to_clip, through(view.from_world, {point[0], point[1], point[2], 1.0}));
  return {clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]};
}

P3 through_f(const fg::F4& m, P3 v) {
  const std::array<f64, 4> p = {v[0], v[1], v[2], 1.0};
  std::array<f64, 4> out{};
  for (usize j = 0; j < 4; ++j)
    for (usize k = 0; k < 4; ++k) out[j] += p[k] * static_cast<f64>(m[k][j]);
  return {out[0] / out[3], out[1] / out[3], out[2] / out[3]};
}

}  // namespace

TEST(dlssfg_a_moving_camera_gives_streamline_the_transform_between_its_two_frames) {
  const fg::View earlier = cam_view({10.0f, 2.0f, 5.0f}, 0.10f);
  const fg::View now = cam_view({10.6f, 2.0f, 4.1f}, 0.14f);
  const auto [camera, anew] = fg::streamline_camera(std::optional<std::optional<fg::View>>(earlier), now);
  CHECK(!anew);
  CHECK(camera.has_value());
  const auto constants = fg::StreamlineCameraConstants::of(camera ? &*camera : nullptr, sl_projection());
  CHECK(constants.clip_to_prev_clip != fg::kIdentity);
  const P3 point = {12.0, 3.0, -20.0};
  const P3 was = seen(earlier, point);
  const P3 is = seen(now, point);
  CHECK(std::abs(is[0]) < 1.0 && std::abs(is[1]) < 1.0 && is[2] >= 0.0 && is[2] < 1.0);
  CHECK(std::abs(was[0] - is[0]) > 0.01);
  const P3 back = through_f(constants.clip_to_prev_clip, is);
  const P3 forth = through_f(constants.prev_clip_to_clip, was);
  for (usize i = 0; i < 3; ++i) {
    CHECK(std::abs(back[i] - was[i]) < 1e-3);
    CHECK(std::abs(forth[i] - is[i]) < 1e-3);
  }
  // The camera in the world, looking down its negative third axis.
  const auto [right, up, forward, at] = constants.axes;
  CHECK((at == std::array<f32, 3>{10.6f, 2.0f, 4.1f}));
  CHECK((up == std::array<f32, 3>{0.0f, 1.0f, 0.0f}));
  CHECK(std::abs(right[0] - std::cos(0.14f)) < 1e-6f && std::abs(forward[2] + std::cos(0.14f)) < 1e-6f);
  CHECK(constants.to_clip[2][3] == -1.0f);
  CHECK(constants.near_plane == kNear && constants.far_plane == kFar);
}

TEST(dlssfg_a_camera_at_rest_gives_streamline_identities) {
  const fg::View now = cam_view({1.0f, 2.0f, 3.0f}, 0.5f);
  const auto [camera, anew] = fg::streamline_camera(std::optional<std::optional<fg::View>>(now), now);
  CHECK(!anew);
  const auto constants = fg::StreamlineCameraConstants::of(camera ? &*camera : nullptr, sl_projection());
  for (usize i = 0; i < 4; ++i)
    for (usize j = 0; j < 4; ++j) CHECK(std::abs(constants.clip_to_prev_clip[i][j] - fg::kIdentity[i][j]) < 1e-4f);
}

TEST(dlssfg_streamline_history_starts_anew_when_the_camera_comes_or_goes) {
  const fg::View now = cam_view({0.0f, 0.0f, 0.0f}, 0.0f);
  using Previous = std::optional<std::optional<fg::View>>;
  // The first frame after none: no earlier camera, identities, anew.
  {
    const auto [camera, anew] = fg::streamline_camera(std::nullopt, now);
    CHECK(anew && camera.has_value() && !camera->earlier.has_value());
    const auto constants = fg::StreamlineCameraConstants::of(camera ? &*camera : nullptr, sl_projection());
    CHECK(constants.clip_to_prev_clip == fg::kIdentity);
    CHECK(constants.prev_clip_to_clip == fg::kIdentity);
  }
  // The camera comes, and goes.
  {
    const auto [camera, anew] = fg::streamline_camera(Previous(std::optional<fg::View>()), now);
    CHECK(anew && camera.has_value() && !camera->earlier.has_value());
  }
  {
    const auto [camera, anew] = fg::streamline_camera(Previous(now), std::nullopt);
    CHECK(anew && !camera.has_value());
  }
  // No camera on either frame: as before, nothing anew.
  {
    const auto [camera, anew] = fg::streamline_camera(Previous(std::optional<fg::View>()), std::nullopt);
    CHECK(!anew && !camera.has_value());
  }
}

TEST(dlssfg_streamline_without_a_camera_gets_the_dispatch_projection_and_identities) {
  const fg::StreamlineProjection projection = sl_projection();
  const auto constants = fg::StreamlineCameraConstants::of(nullptr, projection);
  CHECK(constants.clip_to_prev_clip == fg::kIdentity);
  CHECK(constants.prev_clip_to_clip == fg::kIdentity);
  CHECK(constants.to_clip == projection.to_clip);
  CHECK(constants.from_clip == projection.from_clip);
  CHECK((constants.axes == std::array<std::array<f32, 3>, 4>{
                               {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}}}));
}

TEST(dlssfg_streamline_no_camera_reads_switch_words) {
  CHECK(!fg::no_camera_said(std::nullopt));
  for (const char* off : {"", "0", " off ", "False", "no"}) CHECK(!fg::no_camera_said(off));
  for (const char* on : {"1", "ON", " true", "yes"}) CHECK(fg::no_camera_said(on));
  CHECK(fg::no_camera_said("maybe"));
}
