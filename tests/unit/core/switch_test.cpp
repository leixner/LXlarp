// The word reader of core/switch.h (port of larp-core switch.rs's tests of
// `word_in`): a word variable takes one of the words its reader lists,
// whatever its case and the white space around it; unset, empty and every
// other value read as unset. (switch.rs's `on` and its own tests are not
// here: the C++ has no shared switch reader of that kind.)
#include <array>
#include <cstdio>
#include <optional>
#include <span>
#include <string_view>
#include <utility>

#include "check.h"
#include "larp/core/switch.h"

using namespace larp;

namespace {

constexpr std::array<std::string_view, 3> kWords{"fast", "title", "free"};

std::optional<std::string_view> word(std::optional<std::string_view> value) {
  return switches::word_in("LARP_TEST", value, kWords);
}

}  // namespace

TEST(switch_word_unset_and_empty_are_none) {
  CHECK(!word(std::nullopt));
  for (const std::string_view value : {"", " ", "\r\n"}) CHECK(!word(value));
}

TEST(switch_word_finds_each_listed_word_whatever_its_case_and_padding) {
  const std::pair<std::string_view, std::string_view> cases[] = {
      {"fast", "fast"},   {"title", "title"}, {"free", "free"},   {"FREE", "free"},
      {"FAST", "fast"},   {"Title", "title"}, {" free ", "free"}, {"free\r", "free"},
  };
  for (const auto& [value, want] : cases) {
    const auto got = word(value);
    if (got != want) std::printf("  \"%.*s\" should be %.*s\n", static_cast<int>(value.size()), value.data(),
                                 static_cast<int>(want.size()), want.data());
    CHECK(got == want);
  }
  // White space beyond ASCII, as Rust's str::trim takes it (U+00A0, U+3000).
  CHECK(word("\xC2\xA0" "free" "\xE3\x80\x80") == std::optional<std::string_view>("free"));
}

TEST(switch_word_reads_other_values_as_unset) {
  // `fre` and `freely` are near the word `free`; `1` is a switch word, not
  // one of these.
  for (const std::string_view value : {"fre", "freely", "fast title", "\"free\"", "1", "0"}) CHECK(!word(value));
}

// The Rust reads a value that is not text (bytes that are not UTF-8, or
// UTF-16 with a lone surrogate) lossily, as not a word; here such bytes
// stay in the value and match no word.
TEST(switch_word_reads_a_value_that_is_not_utf8_as_unset) {
  CHECK(!word(std::string_view("fre\xff" "e")));
}

TEST(switch_word_with_no_words_reads_everything_as_unset) {
  CHECK(!switches::word_in("LARP_TEST", std::string_view("fast"), std::span<const std::string_view>{}));
}
