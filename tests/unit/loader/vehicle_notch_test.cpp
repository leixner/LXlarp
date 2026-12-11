// The R2 notch's decisions and the call it expects (larp-loader vehicle_notch.rs's tests).
#include <cstring>

#include "check.h"
#include "larp/loader/vehicle_notch.h"

using namespace larp;
namespace vn = larp::vehicle_notch;

TEST(loader_vehicle_notch_decisions) {
  f32 r = -1.0f;
  // Gate off: nothing applied, record kept.
  CHECK(!vn::detail::decide(0, false, true, 0.5f, r));
  CHECK(r == -1.0f);
  // Classes 9..11 take the profile as it is.
  CHECK(vn::detail::decide(10, true, false, 0.9f, r));
  CHECK(r == -1.0f);
  // Geared: applied, throttle recorded.
  CHECK(vn::detail::decide(0, true, true, 0.4f, r));
  CHECK(r == 0.4f);
  // Not geared: holds within 0.1 of the record...
  CHECK(vn::detail::decide(0, true, false, 0.45f, r));
  CHECK(vn::detail::decide(0, true, false, 0.35f, r));
  // ...and drops (record reset) once further.
  CHECK(!vn::detail::decide(0, true, false, 0.55f, r));
  CHECK(r == -1.0f);
  CHECK(!vn::detail::decide(0, true, false, 0.0f, r));
  // At rest with a reset record: -1 is within reach only of -1.
  CHECK(vn::detail::decide(0, true, false, -1.0f, r));
}

TEST(loader_vehicle_notch_expected_call_targets_the_producer) {
  CHECK(vn::kExpectedCall[0] == 0xE8);
  i32 rel = 0;
  std::memcpy(&rel, vn::kExpectedCall.data() + 1, 4);
  CHECK(static_cast<usize>(static_cast<i64>(vn::kCallSite + 5) + rel) == vn::kProducer);
}

// Upstream #5682: the throttle window leaves out both of its exact bounds.
TEST(loader_vehicle_notch_throttle_window_excludes_both_exact_tolerance_bounds) {
  f32 recorded = 0.4f;
  CHECK(vn::detail::decide(0, true, false, 0.499f, recorded));
  CHECK(!vn::detail::decide(0, true, false, 0.5f, recorded));
  CHECK(recorded == -1.0f);
  recorded = 0.4f;
  CHECK(vn::detail::decide(0, true, false, 0.301f, recorded));
  CHECK(!vn::detail::decide(0, true, false, 0.3f, recorded));
  CHECK(recorded == -1.0f);
}
