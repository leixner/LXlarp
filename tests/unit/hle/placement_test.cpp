// Which of the host's processors the title runs on (port of larp-hle
// modules/placement.rs's tests): LARP_CORES read by the word reader, and the
// processors under the largest third-level cache(s) of the fastest class.
// The Rust is the release's (the NVIDIA flavor, which always picks one die of
// a symmetric processor): its cases are checked with one_domain on, and the
// AMD flavor's word and its union beside them.
#include <array>
#include <initializer_list>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/hle/modules/placement.h"

using namespace larp;
namespace placement = larp::hle::placement;
using placement::Mode;

namespace {

Mode mode(std::string_view v, bool amd = false) { return placement::parse_mode(v, amd); }

u64 largest(std::initializer_list<std::pair<u64, u64>> caches, u64 fast, bool one_domain = true) {
  const std::vector<std::pair<u64, u64>> c(caches);
  return placement::largest_cache_mask(c, fast, one_domain);
}

}  // namespace

TEST(placement_cores_mode_reads_each_word_whatever_its_case) {
  CHECK(placement::parse_mode(std::nullopt, false) == Mode::Fast);
  CHECK(mode("fast") == Mode::Fast);
  CHECK(mode("title") == Mode::Title);
  CHECK(mode("free") == Mode::Free);
  CHECK(mode("FREE") == Mode::Free);
  CHECK(mode(" Title\r") == Mode::Title);
  // `ccd` is a word of the AMD flavor only.
  CHECK(mode("ccd", true) == Mode::Ccd && mode(" CCD ", true) == Mode::Ccd);
  CHECK(mode("ccd", false) == Mode::Fast);
}

TEST(placement_cores_mode_reads_empty_and_other_values_as_fast) {
  for (const std::string_view value : {"", " ", "fre", "freely", "1"}) {
    CHECK(mode(value) == Mode::Fast);
    CHECK(mode(value, true) == Mode::Fast);
  }
}

TEST(placement_symmetric_l3_domains_choose_one_console_sized_domain) {
  const u64 first = 0xffff, second = 0xffff'0000;
  CHECK(largest({{32, second}, {32, first}}, first | second) == first);
  // Without one_domain (the AMD flavor's `fast`), the union of the dies.
  CHECK(largest({{32, second}, {32, first}}, first | second, false) == (first | second));
  CHECK(placement::largest_cache_domains(std::vector<std::pair<u64, u64>>{{32, second}, {32, first}},
                                         first | second) == 2);
}

TEST(placement_symmetric_l3_domains_smaller_than_console_keep_the_union) {
  const u64 first = 0x0fff, second = 0x0fff'0000;
  CHECK(largest({{32, first}, {32, second}}, first | second) == (first | second));
}

TEST(placement_symmetric_l3_tie_uses_the_exact_console_processor_threshold) {
  const u64 fourteen = (u64{1} << placement::kConsoleProcessors) - 1;
  const u64 second_fourteen = fourteen << 16;
  CHECK(largest({{32, second_fourteen}, {32, fourteen}}, fourteen | second_fourteen) == fourteen);
  const u64 thirteen = (u64{1} << (placement::kConsoleProcessors - 1)) - 1;
  const u64 second_thirteen = thirteen << 16;
  CHECK(largest({{32, second_thirteen}, {32, thirteen}}, thirteen | second_thirteen) == (thirteen | second_thirteen));
}

TEST(placement_unequal_l3_sizes_keep_the_largest_domain) {
  const u64 first = 0xffff, second = 0xffff'0000;
  CHECK(largest({{32, first}, {96, second}}, first | second) == second);
  CHECK(placement::largest_cache_domains(std::vector<std::pair<u64, u64>>{{32, first}, {96, second}},
                                         first | second) == 1);
}

TEST(placement_a_single_largest_l3_domain_keeps_existing_selection) {
  const u64 larger_cache = 0x0fff, smaller_cache = 0xffff'0000;
  CHECK(largest({{96, larger_cache}, {32, smaller_cache}}, larger_cache | smaller_cache) == larger_cache);
}

TEST(placement_selected_l3_mask_is_limited_to_the_fastest_class) {
  CHECK(largest({{96, 0xffff}}, 0x00ff) == 0x00ff);
}

TEST(placement_no_l3_cache_data_returns_an_empty_mask) {
  CHECK(largest({}, ~u64{0}) == 0);
  CHECK(placement::largest_cache_domains(std::vector<std::pair<u64, u64>>{}, ~u64{0}) == 0);
}

// Which modes pick one die: every binding mode of the NVIDIA flavor, `ccd`
// alone of the AMD flavor; LARP_CCD_PIN decides in both when set.
TEST(placement_one_domain_by_flavor_and_pin) {
  CHECK(placement::one_domain(Mode::Fast, false) && placement::one_domain(Mode::Title, false));
  CHECK(!placement::one_domain(Mode::Fast, true) && placement::one_domain(Mode::Ccd, true));
  CHECK(!placement::one_domain(Mode::Fast, false, false) && placement::one_domain(Mode::Fast, true, true));
  CHECK(!placement::one_domain(Mode::Title, false, true) && !placement::one_domain(Mode::Free, true, true));
  CHECK(placement::parse_ccd_pin(std::nullopt) == std::nullopt);
  CHECK(placement::parse_ccd_pin(" On ") == std::optional<bool>(true));
  CHECK(placement::parse_ccd_pin("0") == std::optional<bool>(false));
  CHECK(placement::parse_ccd_pin("maybe") == std::nullopt);
}
