// "Check for a new Neo test": what GitHub's releases list says, read from its JSON. The request itself is
// net.h; this file never touches the network, so the tests give it a saved answer.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "util.h"

namespace larp::launcher {

inline constexpr std::wstring_view kReleaseHost = L"api.github.com";
// The fork's repository (GitHub names cannot hold "+": LXlarp++ lives at leixner/LXlarp).
inline constexpr std::wstring_view kReleasePath = L"/repos/leixner/LXlarp/releases?per_page=10";
inline constexpr std::string_view kReleasePage = "https://github.com/leixner/LXlarp/releases";
inline constexpr std::string_view kIssuePage = "https://github.com/leixner/LXlarp/issues/new";
inline constexpr std::wstring_view kUserAgent = L"LXlarp-Launcher";

struct Release {
  std::string tag;
  std::string title;
  std::string notes;
  std::string page;  // the release's page, only when it is one of the Neo repository's
  std::string published;  // 2026-12-09
  bool prerelease = false;
};

// The releases of the answer that are not drafts, in its order (GitHub lists the newest first).
[[nodiscard]] Result<std::vector<Release>> parse_releases(std::string_view json);

// The one to show: among the Neo tests (tags `neo-t<N>`) the highest N; without any, the first listed.
[[nodiscard]] std::optional<Release> newest_release(const std::vector<Release>& releases);

// What to say of it beside the build that is installed (BUILD.txt's `neo-t<N>`; empty when unknown).
enum class Newer : unsigned char { Yes, No, Unknown };
[[nodiscard]] Newer is_newer(const Release& release, std::string_view installed_build) noexcept;

// The page to open: the release's own, else the list of releases.
[[nodiscard]] std::string page_of(const Release& release);

}  // namespace larp::launcher
