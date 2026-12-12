// apps/larp flavor_amd.h: the AMD flavor's start options (the switches the AMD line's layer reads, as keys
// of the settings file), and the settings reader's side of them. Run in every flavor; what only the AMD
// flavor does is checked against core/flavor.h.
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "check.h"
#include "../../../apps/larp/flavor_amd.h"
#include "larp/core/flavor.h"
#include "larp/hle/settings.h"

using namespace larp;
namespace amd = larp::app::amd;
using Pair = std::pair<std::string_view, std::string>;

namespace {

const amd::Option& option(std::string_view key) {
  for (const amd::Option& o : amd::options())
    if (o.key == key) return o;
  return amd::options()[0];
}

}  // namespace

TEST(flavor_amd_options_are_the_amd_lines_switches) {
  const auto all = amd::options();
  REQUIRE(all.size() == 5);
  CHECK(all[0].key == "heap_first_lane" && all[0].var == "LARP_HEAP_FIRST_LANE");
  CHECK(all[1].key == "coherent_views" && all[1].var == "LARP_COHERENT_VIEWS");
  CHECK(all[2].key == "no_live_quads" && all[2].var == "LARP_NO_LIVE_QUADS");
  CHECK(all[3].key == "cores" && all[3].var == "LARP_CORES");
  CHECK(all[4].key == "fsr_fg_version" && all[4].var == "LARP_FSR_FG_VERSION");
  // The settings reader passes over them in the AMD flavor alone, and they are no options of the table.
  for (const amd::Option& o : all) CHECK(hle::settings::flavor_key(o.key) == flavor::kAmdSettings);
  CHECK(!hle::settings::flavor_key("pipeline_cache_dir") && !hle::settings::flavor_key("reflex"));
}

TEST(flavor_amd_values_become_what_the_layer_reads) {
  const amd::Option& lane = option("heap_first_lane");
  CHECK(amd::variable_value(lane, "on") == std::string("1"));
  CHECK(amd::variable_value(lane, " ON\r") == std::string("1"));
  CHECK(amd::variable_value(lane, "1") == std::string("1"));
  CHECK(amd::variable_value(lane, "off") == std::string("0"));
  CHECK(amd::variable_value(lane, "no") == std::string("0"));
  // `default` sets nothing; anything else is not a value.
  CHECK(amd::variable_value(lane, "default") == std::string());
  CHECK(!amd::variable_value(lane, "auto").has_value());
  CHECK(!amd::variable_value(lane, "").has_value());
  // The quads' switch takes the layer's words for every program and for none.
  const amd::Option& quads = option("no_live_quads");
  CHECK(amd::variable_value(quads, "on") == std::string("all"));
  CHECK(amd::variable_value(quads, "off") == std::string("0"));
  const amd::Option& cores = option("cores");
  for (const std::string_view word : {"fast", "ccd", "title", "free"})
    CHECK(amd::variable_value(cores, word) == std::string(word));
  CHECK(amd::variable_value(cores, "CCD") == std::string("ccd"));
  CHECK(!amd::variable_value(cores, "on").has_value());
  const amd::Option& version = option("fsr_fg_version");
  for (const std::string_view v : {"3", "3.1", "3.1.6", "4.0"}) CHECK(amd::variable_value(version, v) == std::string(v));
  for (const std::string_view v : {"3.", ".1", "3.1.6.2", "v3.1", "3 1", "newest"})
    CHECK(!amd::variable_value(version, v).has_value());
  CHECK(amd::variable_value(version, "Default") == std::string());
}

TEST(flavor_amd_choices_of_a_settings_file) {
  std::vector<Pair> bad;
  const auto set = amd::choices_in(
      "[picture]\nreflex = on\n\n[layer]\nheap_first_lane = off ; the RX 9000 test\ncoherent_views = default\n"
      "cores = ccd\nfsr_fg_version = 3.1\nno_live_quads = maybe\nheap_first_lane = on\n",
      &bad);
  // The last line of a key counts; `default` and a value not taken set nothing.
  REQUIRE(set.size() == 3);
  CHECK(set[0] == Pair("LARP_HEAP_FIRST_LANE", "1"));
  CHECK(set[1] == Pair("LARP_CORES", "ccd"));
  CHECK(set[2] == Pair("LARP_FSR_FG_VERSION", "3.1"));
  REQUIRE(bad.size() == 1);
  CHECK(bad[0] == Pair("no_live_quads", "maybe"));
  CHECK(amd::choices_in("[picture]\nreflex = on\n").empty());
}
