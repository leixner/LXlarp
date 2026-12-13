// Native and legacy AMD builds share placement. Only the legacy backend
// supports the extra AMD settings and their Rust callbacks.
#pragma once

namespace larp::flavor {

#if defined(LARP_FLAVOR_AMD)
inline constexpr bool kAmdSettings = true;
#else
inline constexpr bool kAmdSettings = false;
#endif

#if defined(LARP_FLAVOR_AMD) || defined(LARP_CPP_AMD)
inline constexpr bool kAmd = true;
#else
inline constexpr bool kAmd = false;
#endif

// The flavor's name, as the log's first lines say it.
inline constexpr const char* kName = kAmd ? "amd" : "nvidia";

}  // namespace larp::flavor
