// Skipping the title's Bink movies (`LARP_SKIP_BINK`, `LARP_SKIP_INTRO`):
// port of larp-hle modules/bink.rs (synced to the released source 06c7b857).
#include "larp/hle/modules/bink.h"

#include <array>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

#include "larp/core/log.h"

namespace larp::hle::bink {

namespace {

// The intro's width, height and frame count; the title's other movies are 1920x1080.
constexpr u32 kIntroWidth = 3840;
constexpr u32 kIntroHeight = 2160;
constexpr u32 kIntroFrames = 450;

// The wrapped exports, in the order of `kWrappers`.
constexpr std::array<std::string_view, 9> kNames = {
    "BinkClose",
    "BinkWait",
    "BinkShouldSkip",
    "BinkDoFrame",
    "BinkDoFrameAsync",
    "BinkDoFrameAsyncMulti",
    "BinkDoFrameAsyncWait",
    "BinkNextFrame",
    "BinkGoto",
};
constexpr usize kClose = 0;

// The DLL's own address of each wrapped export (0 until bound, and again
// once that DLL is forgotten).
std::array<std::atomic<uptr>, 9> g_originals{};
// The Bink DLL the wrappers forward to: the first one a wrapped export is
// bound from, by the name it is imported as. Every export of another Bink
// DLL is bound to that DLL itself, so the wrappers never mix two DLLs.
std::mutex g_owner_mu;
std::string g_owner;
// Wrapper calls running now (`forget` waits for none before the DLL goes).
std::atomic<usize> g_in_flight{0};
// The `Mode` the wrappers were bound with.
std::atomic<u8> g_mode{static_cast<u8>(Mode::Off)};
// Whether the first movie has been looked at (`Mode::Intro`).
std::atomic<bool> g_first_seen{false};
// Open movies seen so far, and whether each is skipped.
std::mutex g_movies_mu;
std::unordered_map<uptr, bool> g_movies;

std::string_view trim_ascii(std::string_view s) noexcept {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
    s.remove_prefix(1);
  }
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
    s.remove_suffix(1);
  }
  return s;
}

bool eq_ascii_ci(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  for (usize i = 0; i < a.size(); ++i) {
    const unsigned char ca = static_cast<unsigned char>(a[i]);
    const unsigned char cb = static_cast<unsigned char>(b[i]);
    const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca + ('a' - 'A')) : ca;
    const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb + ('a' - 'A')) : cb;
    if (la != lb) return false;
  }
  return true;
}

std::string_view mode_name(Mode mode) noexcept {
  switch (mode) {
    case Mode::Off: return "Off";
    case Mode::NotLooping: return "NotLooping";
    case Mode::All: return "All";
    case Mode::Intro: return "Intro";
  }
  return "Off";
}

uptr forward(usize i, Movie* movie, uptr a, uptr b, uptr c) {
  const uptr address = g_originals[i].load(std::memory_order_seq_cst);
  // Forgotten (its DLL failed to load and is gone): nothing to call.
  if (address == 0) return 0;
  const auto original = reinterpret_cast<detail::Export>(address);
  return original(movie, a, b, c);
}

// Counts a wrapper call while it runs.
struct InFlight {
  InFlight() noexcept { g_in_flight.fetch_add(1, std::memory_order_seq_cst); }
  ~InFlight() { g_in_flight.fetch_sub(1, std::memory_order_seq_cst); }
  InFlight(const InFlight&) = delete;
  InFlight& operator=(const InFlight&) = delete;
};

// Whether `movie` is skipped, deciding it the first time; a skipped movie is
// (kept) on its last frame. The movie's fields are read and written under
// the lock, as the Rust holds its guard to the end.
bool skipped(Movie* movie) {
  if (movie == nullptr) return false;
  bool skip = false;
  std::lock_guard lock(g_movies_mu);
  {
    const uptr key = reinterpret_cast<uptr>(movie);
    if (const auto it = g_movies.find(key); it != g_movies.end()) {
      skip = it->second;
    } else {
      const bool looping = (movie->open_flags & kWillLoop) != 0;
      const u8 mode = g_mode.load(std::memory_order_relaxed);
      bool wanted = false;
      if (mode == static_cast<u8>(Mode::Intro)) {
        const bool first = !g_first_seen.exchange(true, std::memory_order_relaxed);
        wanted = first && movie->width == kIntroWidth && movie->height == kIntroHeight &&
                 movie->frames == kIntroFrames;
      } else {
        wanted = !looping || mode == static_cast<u8>(Mode::All);
      }
      skip = movie->frames > 0 && wanted;
      LARP_LOG(Info, "larp_hle::modules::bink", "Bink movie", log_arg("width", movie->width),
               log_arg("height", movie->height), log_arg("frames", movie->frames), log_arg("looping", looping),
               log_arg("skip", skip));
      g_movies.emplace(key, skip);
    }
  }
  if (skip) {
    const u32 frames = movie->frames;
    movie->frame_num = frames;
    movie->last_frame_num = frames;
  }
  return skip;
}

uptr close_wrapper(Movie* movie, uptr a, uptr b, uptr c) {
  const InFlight counted;
  {
    std::lock_guard lock(g_movies_mu);
    g_movies.erase(reinterpret_cast<uptr>(movie));
  }
  return forward(kClose, movie, a, b, c);
}

template <usize Index, uptr SkippedResult>
uptr movie_wrapper(Movie* movie, uptr a, uptr b, uptr c) {
  const InFlight counted;
  if (skipped(movie)) return SkippedResult;
  return forward(Index, movie, a, b, c);
}

// No waiting for the frame's time; nothing to skip; decoding done at once
// (a started asynchronous decode is reported started and finished); no
// advancing or seeking off the last frame.
constexpr std::array<detail::Export, 9> kWrappers = {
    &close_wrapper,
    &movie_wrapper<1, 0>,  // BinkWait
    &movie_wrapper<2, 0>,  // BinkShouldSkip
    &movie_wrapper<3, 0>,  // BinkDoFrame
    &movie_wrapper<4, 1>,  // BinkDoFrameAsync
    &movie_wrapper<5, 1>,  // BinkDoFrameAsyncMulti
    &movie_wrapper<6, 1>,  // BinkDoFrameAsyncWait
    &movie_wrapper<7, 0>,  // BinkNextFrame
    &movie_wrapper<8, 0>,  // BinkGoto
};

std::optional<std::string_view> env_value(const char* name) noexcept {
  const char* const v = std::getenv(name);
  if (v == nullptr) return std::nullopt;
  return std::string_view(v);
}

}  // namespace

namespace detail {

Mode parse_mode(std::optional<std::string_view> value) {
  if (!value) return Mode::Off;
  const std::string_view s = trim_ascii(*value);
  if (s.empty() || s == "0") return Mode::Off;
  if (s == "1") return Mode::NotLooping;
  if (eq_ascii_ci(s, "all")) return Mode::All;
  LARP_LOG(Warn, "larp_hle::modules::bink", "LARP_SKIP_BINK: unknown value (expected 0, 1 or all)",
           log_arg("value", s));
  return Mode::Off;
}

Mode parse_env(std::optional<std::string_view> skip_bink, std::optional<std::string_view> skip_intro) {
  Mode mode = parse_mode(skip_bink);
  if (mode == Mode::Off && skip_intro && trim_ascii(*skip_intro) == "1") {
    mode = Mode::Intro;
  }
  return mode;
}

uptr wrap_with(Mode mode, std::string_view dll, std::string_view name, uptr address) {
  const bool is_bink = dll.size() >= 4 && eq_ascii_ci(dll.substr(0, 4), "bink");
  if (mode == Mode::Off || !is_bink || address == 0) return address;
  usize index = kNames.size();
  for (usize i = 0; i < kNames.size(); ++i) {
    if (kNames[i] == name) {
      index = i;
      break;
    }
  }
  if (index == kNames.size()) return address;
  // One Bink DLL: the wrappers call the first one's exports, and only its.
  std::lock_guard lock(g_owner_mu);
  if (g_owner.empty()) {
    g_owner = std::string(dll);
  } else if (!eq_ascii_ci(g_owner, dll)) {
    LARP_LOG(Warn, "larp_hle::modules::bink", "a second Bink DLL: its movies are not skipped", log_arg("dll", dll),
             log_arg("name", name));
    return address;
  }
  const uptr bound = g_originals[index].load(std::memory_order_seq_cst);
  if (bound != 0 && bound != address) {
    // The loader maps one image of a name at a time, and `forget` lets go of
    // one that is gone, so this is not expected; its own export is safe.
    LARP_LOG(Warn, "larp_hle::modules::bink", "a second copy of the Bink DLL: its movies are not skipped",
             log_arg("dll", dll), log_arg("name", name));
    return address;
  }
  g_originals[index].store(address, std::memory_order_seq_cst);
  g_mode.store(static_cast<u8>(mode), std::memory_order_relaxed);
  return reinterpret_cast<uptr>(kWrappers[index]);
}

std::string owner() {
  std::lock_guard lock(g_owner_mu);
  return g_owner;
}

usize in_flight() noexcept { return g_in_flight.load(std::memory_order_seq_cst); }

void reset_first_seen() noexcept { g_first_seen.store(false, std::memory_order_relaxed); }

usize active_movie_count() {
  std::lock_guard lock(g_movies_mu);
  return g_movies.size();
}

void reset_for_test() {
  {
    std::lock_guard lock(g_owner_mu);
    g_owner.clear();
  }
  for (auto& orig : g_originals) orig.store(0, std::memory_order_release);
  g_mode.store(static_cast<u8>(Mode::Off), std::memory_order_relaxed);
  g_first_seen.store(false, std::memory_order_relaxed);
  std::lock_guard lock(g_movies_mu);
  g_movies.clear();
}

}  // namespace detail

namespace {

Mode env_mode() {
  static std::once_flag once;
  static Mode from_env = Mode::Off;
  std::call_once(once, [] {
    from_env = detail::parse_env(env_value("LARP_SKIP_BINK"), env_value("LARP_SKIP_INTRO"));
    if (from_env != Mode::Off) {
      LARP_LOG(Info, "larp_hle::modules::bink", "Bink movies are skipped", log_arg("mode", mode_name(from_env)));
    }
  });
  return from_env;
}

}  // namespace

uptr wrap(std::string_view dll, std::string_view name, uptr address) {
  return detail::wrap_with(env_mode(), dll, name, address);
}

void forget(std::string_view dll) {
  {
    std::lock_guard lock(g_owner_mu);
    if (g_owner.empty() || !eq_ascii_ci(g_owner, dll)) return;
    g_owner.clear();
    // A wrapper that starts from now on finds no export to call.
    for (auto& orig : g_originals) orig.store(0, std::memory_order_seq_cst);
  }
  // One that started before may still be in the DLL: it goes first.
  while (g_in_flight.load(std::memory_order_seq_cst) != 0) std::this_thread::yield();
  // Its movies were that DLL's.
  std::lock_guard lock(g_movies_mu);
  g_movies.clear();
  LARP_LOG(Info, "larp_hle::modules::bink", "the Bink DLL is gone: its exports are let go", log_arg("dll", dll));
}

::larp::resolve::Resolution SkipMovies::resolve(std::string_view dll, const pe::ImportSymbol& symbol) const {
  const ::larp::resolve::Resolution found = inner_.resolve(dll, symbol);
  if (found.found && found.provenance == ::larp::resolve::Provenance::Title && !symbol.by_ordinal) {
    const Mode mode = mode_ ? *mode_ : env_mode();
    return ::larp::resolve::Resolution::Found(detail::wrap_with(mode, dll, symbol.name, found.address),
                                              ::larp::resolve::Provenance::Title);
  }
  return found;
}

}  // namespace larp::hle::bink
