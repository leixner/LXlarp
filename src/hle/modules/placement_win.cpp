// Which of the host's processors the title runs on (port of larp-hle
// modules/placement.rs; the header has the module's text).
#include "larp/hle/modules/placement.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstring>
#include <expected>
#include <format>
#include <initializer_list>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <windows.h>

#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/hle/gpu_hooks.h"
#include "larp/hle/host.h"
#include "larp/hle/perf_switch.h"

// Host functions are called through LARP_HLE_HOST or as `::Name`: inside
// this namespace the bare names are the title's overrides.
namespace larp::hle::placement {

namespace {

// Processors the console gives a title, numbered from 0.

// Why the host has no core for each console processor.
struct NoCores {
  enum Kind : u8 {
    NotTold,  // the host would not describe its cores
    Groups,   // its processors are in more than one group: a thread's mask names processors of one group only
    Few,      // it has `cores` cores of its fastest kind, fewer than the console has processors
  };
  Kind kind;
  usize cores = 0;
};

using Cores = std::expected<std::array<u64, kConsoleProcessors>, NoCores>;
using ClassedCores = std::expected<std::vector<std::pair<u8, u64>>, NoCores>;

// `RelationProcessorCore`.
constexpr u32 kCore = 0;
// `RelationCache`.
constexpr u32 kCache = 2;

// One record of `site`: `head`, then `text` under `name`. A text argument
// holds kMaxText bytes, so a longer text goes over several arguments
// (continuations are named "+").
void emit_text(LogSite& site, std::initializer_list<LogArg> head, const char* name, std::string_view text) noexcept {
  if (!log_pass(site)) return;
  std::array<LogArg, kMaxArgs> args;
  usize n = 0;
  for (const LogArg& a : head) {
    if (n + 1 < args.size()) args[n++] = a;
  }
  const char* piece_name = name;
  do {
    const std::string_view piece = text.substr(0, kMaxText);
    text.remove_prefix(piece.size());
    args[n++] = log_arg(piece_name, piece);
    piece_name = "+";
  } while (!text.empty() && n < args.size());
  log_emit(site, std::span<const LogArg>(args.data(), n));
}

// The processors of `mask` as text: "8-12", "0-7, 13".
std::string listed(u64 mask) {
  std::string out;
  u32 n = 0;
  while (n < 64) {
    if (((mask >> n) & 1) == 0) {
      ++n;
      continue;
    }
    const u32 first = n;
    while (n < 64 && ((mask >> n) & 1) == 1) ++n;
    if (!out.empty()) out += ", ";
    out += (n - 1 == first) ? std::format("{}", first) : std::format("{}-{}", first, n - 1);
  }
  return out;
}

// The `n` bytes of `bytes` at `at` as a number (little-endian).
u64 word(std::span<const u8> bytes, usize at, usize n) noexcept {
  u64 v = 0;
  for (usize i = n; i-- > 0;) v = (v << 8) | bytes[at + i];
  return v;
}

// The host's description of itself by `relation`
// (`GetLogicalProcessorInformationEx`): of each entry, its bytes.
std::optional<std::vector<std::vector<u8>>> described(u32 relation) {
  const auto describe = LARP_HLE_HOST("kernel32.dll", "GetLogicalProcessorInformationEx", i32(u32, u8*, u32*));
  u32 len = 0;
  describe(relation, nullptr, &len);
  // (In 8-byte words: the entries hold 8-byte masks.)
  std::vector<u64> words((static_cast<usize>(len) + 7) / 8);
  if (len == 0 || describe(relation, reinterpret_cast<u8*>(words.data()), &len) == 0) return std::nullopt;
  const std::span<const u8> bytes(reinterpret_cast<const u8*>(words.data()),
                                  std::min(static_cast<usize>(len), words.size() * 8));
  std::vector<std::vector<u8>> entries;
  usize at = 0;
  while (at + 8 <= bytes.size()) {
    const usize size = static_cast<usize>(word(bytes, at + 4, 4));
    if (size < 8 || at + size > bytes.size()) return std::nullopt;
    if (static_cast<u32>(word(bytes, at, 4)) == relation) {
      entries.emplace_back(bytes.begin() + static_cast<std::ptrdiff_t>(at),
                           bytes.begin() + static_cast<std::ptrdiff_t>(at + size));
    }
    at += size;
  }
  return entries;
}

// The host's cores: of each, its efficiency class and its processors.
ClassedCores classed_cores() {
  // A `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` of a core with one group:
  // relationship and size, flags, efficiency class, 20 reserved bytes, the
  // group count at 30, the group's mask at 32 and its number at 40.
  constexpr usize kEntry = 48;
  const std::optional<std::vector<std::vector<u8>>> entries = described(kCore);
  if (!entries) return std::unexpected(NoCores{NoCores::NotTold});
  std::vector<std::pair<u8, u64>> found;
  for (const std::vector<u8>& entry : *entries) {
    if (entry.size() < kEntry) return std::unexpected(NoCores{NoCores::NotTold});
    if (word(entry, 30, 2) != 1 || word(entry, 40, 2) != 0) return std::unexpected(NoCores{NoCores::Groups});
    found.emplace_back(entry[9], word(entry, 32, 8));
  }
  return found;
}

// The host's better cores, as a mask of their processors: of its cores of
// the fastest class, those under the largest third-level cache where the
// sizes of those caches differ, or one large enough where caches of equal
// size lie over several dies and the mode picks one (one_domain(),
// largest_cache_mask()); otherwise all of that
// class. nullopt where the host does not describe its cores or has several
// processor groups.
Mode mode();  // below: the mode, read when first asked
std::optional<bool> ccd_pin();  // below: LARP_CCD_PIN, read when first asked

std::optional<u64> better() {
  // A cache's entry: its level at 8, its size at 12, its processors' mask at
  // 40 and their group at 48.
  constexpr usize kEntry = 56;
  const ClassedCores cores = classed_cores();
  if (!cores || cores->empty()) return std::nullopt;
  u8 fastest = 0;
  for (const auto& core : *cores) fastest = std::max(fastest, core.first);
  u64 fast = 0;
  for (const auto& core : *cores) {
    if (core.first == fastest) fast |= core.second;
  }
  // (size, the processors under it) of each third-level cache over them.
  std::vector<std::pair<u64, u64>> caches;
  if (const std::optional<std::vector<std::vector<u8>>> entries = described(kCache)) {
    for (const std::vector<u8>& entry : *entries) {
      if (entry.size() < kEntry || entry[8] != 3 || word(entry, 48, 2) != 0) continue;
      const std::pair<u64, u64> cache{word(entry, 12, 4), word(entry, 40, 8)};
      if ((cache.second & fast) != 0) caches.push_back(cache);
    }
  }
  const std::optional<bool> pin = ccd_pin();
  const bool one = one_domain(mode(), flavor::kAmd, pin);
  const u64 under = largest_cache_mask(caches, fast, one);
  // The choice and what it decides here, once, where the placement starts.
  // Upstream's evidence is mixed (larp #1214, #1223, #1802): one PC measured
  // 22.5-25.5 -> 27.3-30.9 fps with one die; another of the same CPU model
  // had freezes over 0.5 s in 5 of 11 windows with it, and a 6-runs-an-arm
  // A/B there found no gain and about 58% more frames of 50 ms or longer.
  // So the default is the flavor's, unchanged, and the switch is for
  // measuring on the PC at hand.
  const usize dies = largest_cache_domains(caches, fast);
  LARP_LOG(Info, "hle.placement",
           "thread placement: one die of several (LARP_CCD_PIN; unset: the flavor's rule for LARP_CORES)",
           log_arg("on", one), log_arg("from", std::string_view(pin ? "set" : "default")),
           log_arg("flavor", std::string_view(flavor::kAmd ? "amd" : "nvidia")), log_arg("dies", dies),
           log_arg("effect", std::string_view(dies > 1 ? (one ? "the title is bound to the first die that holds "
                                                                "the console's processors, if one does"
                                                              : "every die's cores stay the title's")
                                                       : "none on this processor: its fastest cores share "
                                                         "one third-level cache")));
  return (under & fast) != 0 ? (under & fast) : fast;
}

Cores host_cores() {
  // (efficiency class, the core's processors)
  const ClassedCores found = classed_cores();
  if (!found) return std::unexpected(found.error());
  if (found->empty()) return std::unexpected(NoCores{NoCores::NotTold});
  // On a host with two kinds of core, the faster kind (the higher class).
  u8 fastest = 0;
  for (const auto& core : *found) fastest = std::max(fastest, core.first);
  std::vector<u64> masks;
  for (const auto& core : *found) {
    if (core.first == fastest && core.second != 0) masks.push_back(core.second);
  }
  std::sort(masks.begin(), masks.end(),
            [](u64 a, u64 b) { return std::countr_zero(a) < std::countr_zero(b); });
  if (masks.size() < kConsoleProcessors) return std::unexpected(NoCores{NoCores::Few, masks.size()});
  std::array<u64, kConsoleProcessors> out{};
  for (usize k = 0; k < kConsoleProcessors; ++k) out[k] = masks[k];
  return out;
}

// The host's cores of its fastest kind in the host's order, as the mask of
// each core's processors: the first kConsoleProcessors of them, one for each
// console processor.
const Cores& cores() {
  static const Cores all = [] {
    Cores found = host_cores();
    if (found) {
      std::string list;
      for (const u64 core : *found) {
        if (!list.empty()) list += ", ";
        list += listed(core);
      }
      static LogSite site{"hle.placement",
                          "thread placement: a console processor is a host core; console processors 0 to 13 are "
                          "the host's processors",
                          Level::Info, 20, 5};
      emit_text(site, {}, "processors", list);
    } else {
      std::string why;
      switch (found.error().kind) {
        case NoCores::NotTold: why = "it would not describe its cores"; break;
        case NoCores::Groups: why = "its processors are in more than one group"; break;
        case NoCores::Few: why = std::format("it has {} cores of its fastest kind", found.error().cores); break;
      }
      LARP_LOG(Info, "hle.placement",
               "thread placement: the host has no core for each of the console's 14 processors; the title's "
               "placement of its threads is not passed on",
               log_arg("why", why));
    }
    return found;
  }();
  return all;
}

// The variable's value; nullopt when it is not set.
std::optional<std::string> environment(const char* name) {
  const DWORD need = ::GetEnvironmentVariableA(name, nullptr, 0);
  if (need == 0) return std::nullopt;
  std::string value(need, '\0');
  const DWORD got = ::GetEnvironmentVariableA(name, value.data(), need);
  value.resize(std::min<usize>(got, need - 1));
  return value;
}

Mode read_mode() {
  const std::optional<std::string> value = environment("LARP_CORES");
  const Mode mode = parse_mode(value ? std::optional<std::string_view>(*value) : std::nullopt);
  if (mode == Mode::Free) LARP_LOG(Info, "hle.placement", "thread placement: LARP_CORES=free; nothing is bound");
  return mode;
}

// The mode, read when first asked (start()).
Mode mode() {
  static const Mode read = read_mode();
  return read;
}

// LARP_CCD_PIN, read when first asked: 1 or 0 (the words of
// larp/hle/perf_switch.h), none when unset, empty or another word (warned).
std::optional<bool> ccd_pin() {
  static const std::optional<bool> read = [] {
    const std::optional<std::string> value = environment("LARP_CCD_PIN");
    return parse_ccd_pin(value ? std::optional<std::string_view>(*value) : std::nullopt);
  }();
  return read;
}

std::optional<uptr> chosen() {
  void* const process = LARP_HLE_HOST("kernel32.dll", "GetCurrentProcess", void*())();
  const auto get = LARP_HLE_HOST("kernel32.dll", "GetProcessAffinityMask", i32(void*, usize*, usize*));
  usize allowed = 0;
  usize system = 0;
  if (get(process, &allowed, &system) == 0) {
    LARP_LOG(Warn, "hle.placement",
             "thread placement: the host would not say the process's processors; nothing is bound");
    return std::nullopt;
  }
  const std::optional<u64> better_cores = better();
  if (!better_cores) {
    LARP_LOG(Info, "hle.placement",
             "thread placement: the host does not describe its cores in one group; nothing is bound");
    return std::nullopt;
  }
  // (Inside what the process was started with.)
  const u64 wanted = *better_cores & static_cast<u64>(allowed);
  const std::string free_text = listed(static_cast<u64>(allowed));
  if (wanted == 0 || wanted == static_cast<u64>(allowed)) {
    LARP_LOG(Info, "hle.placement",
             "thread placement: the host's cores are all alike to the process; nothing is bound",
             log_arg("processors", free_text));
    return std::nullopt;
  }
  const std::string bound_text = listed(wanted);
  LARP_LOG(Info, "hle.placement",
           "thread placement: the title's threads and the layer's frame threads are bound to the host's better "
           "cores as each starts; every other thread (pipeline compiles, the layer's writers, storage and XMA, "
           "the host libraries' threads) runs on all of the process's processors",
           log_arg("bound", bound_text), log_arg("free", free_text));
  return static_cast<uptr>(wanted);
}

// The processors the title's threads and the layer's frame threads are bound
// to (the module's text): in `fast` the host's better cores within the
// process's processors, where they are fewer than those; otherwise none, and
// nothing is bound.
std::optional<uptr> bound_to() {
  static const std::optional<uptr> bound = mode() == Mode::Fast || mode() == Mode::Ccd ? chosen() : std::nullopt;
  return bound;
}

// Whose a bound thread is.
enum class Side : usize { Title = 0, Layer = 1 };

// Threads bound so far: the title's, the layer's frame threads; and binds
// the host refused.
std::atomic<u64> g_bound_threads[3]{};

// Binds `thread` to bound_to()'s processors, if any.
void bind(void* thread, Side side) {
  const std::optional<uptr> mask = bound_to();
  if (!mask) return;
  const auto set = LARP_HLE_HOST("kernel32.dll", "SetThreadAffinityMask", uptr(void*, uptr));
  if (set(thread, *mask) == 0) {
    const u32 error = ::GetLastError();
    if (g_bound_threads[2].fetch_add(1, std::memory_order_relaxed) == 0) {
      LARP_LOG(Warn, "hle.placement",
               "thread placement: the host refused to bind a thread; it runs on all of the process's processors",
               log_arg("error", error));
    }
    return;
  }
  g_bound_threads[static_cast<usize>(side)].fetch_add(1, std::memory_order_relaxed);
}

void* current_thread() { return LARP_HLE_HOST("kernel32.dll", "GetCurrentThread", void*())(); }

// title_thread() for a thread of the layer's that does a frame's work
// (on_frame_thread).
void frame_thread() { bind(current_thread(), Side::Layer); }

#if defined(LARP_DIAGNOSTICS)
// The report's line, when threads were bound since the last one.
void report() {
  struct Said {
    std::mutex lock;
    std::array<u64, 3> counts{};
  };
  static Said* const said = new Said;
  std::array<u64, 3> now{};
  for (usize i = 0; i < now.size(); ++i) now[i] = g_bound_threads[i].load(std::memory_order_relaxed);
  const std::scoped_lock lock(said->lock);
  if (said->counts == now) return;
  said->counts = now;
  LARP_LOG(Debug, "hle.placement",
           "thread placement: bound to the better cores so far: title threads, the layer's frame threads; binds "
           "refused",
           log_arg("title_threads", now[0]), log_arg("frame_threads", now[1]), log_arg("refused", now[2]));
}
#endif

// `CREATE_SUSPENDED`.
constexpr u32 kCreateSuspended = 4;

// What the layer does with a mask the title places a thread with, in `title`.
struct Placed {
  enum Kind : u8 {
    Host,     // a mask of console processors: these host processors
    Dropped,  // a mask of console processors on a host with no core for each: the thread is not placed
    AsItIs,   // not console processors (none, or one past the console's: the title's mask of "all"): to the host as it is
  };
  Kind kind;
  u64 mask = 0;
};

Placed placed(u64 mask) {
  if (mask == 0 || (mask >> kConsoleProcessors) != 0) return Placed{Placed::AsItIs};
  const Cores& all = cores();
  if (!all) return Placed{Placed::Dropped};
  u64 host = 0;
  for (usize k = 0; k < kConsoleProcessors; ++k) {
    if (((mask >> k) & 1) == 1) host |= (*all)[k];
  }
  return Placed{Placed::Host, host};
}

// Says each mask of console processors the title places threads with once,
// with what became of it.
void said(u64 mask, std::optional<u64> host, bool done) {
  struct Said {
    std::mutex lock;
    std::vector<u64> masks;
  };
  static Said* const told = new Said;
  const std::scoped_lock lock(told->lock);
  if (std::find(told->masks.begin(), told->masks.end(), mask) != told->masks.end()) return;
  told->masks.push_back(mask);
  const std::string console = listed(mask);
  if (host) {
    const std::string host_text = listed(*host);
    LARP_LOG(Debug, "hle.placement",
             "thread placement: the title places a thread on console processors; it runs on the host's",
             log_arg("console", console), log_arg("host", host_text), log_arg("accepted", done));
  } else {
    LARP_LOG(Debug, "hle.placement",
             "thread placement: the title places a thread on console processors; not passed on",
             log_arg("console", console));
  }
}

}  // namespace

void start() {
  if (bound_to()) {
    on_frame_thread(&frame_thread);
#if defined(LARP_DIAGNOSTICS)
    on_report(&report);
#endif
  }
}

void title_thread() { bind(current_thread(), Side::Title); }

void* CreateThread(const void* attributes, usize stack, const void* start_routine, void* parameter, u32 flags,
                   u32* id) {
  const auto create =
      LARP_HLE_HOST("kernel32.dll", "CreateThread", void*(const void*, usize, const void*, void*, u32, u32*));
  if (!bound_to()) return create(attributes, stack, start_routine, parameter, flags, id);
  void* const thread = create(attributes, stack, start_routine, parameter, flags | kCreateSuspended, id);
  if (thread == nullptr) return thread;
  bind(thread, Side::Title);
  u32 resume_err = 0;
  if (!detail::resume_created_thread(
          thread, flags,
          [&resume_err](void* t) {
            const u32 r = LARP_HLE_HOST("kernel32.dll", "ResumeThread", u32(void*))(t);
            if (r == ~u32{0}) resume_err = ::GetLastError();
            return r;
          },
          [](void* t) { LARP_HLE_HOST("kernel32.dll", "CloseHandle", i32(void*))(t); })) {
    LARP_LOG(Warn, "hle.placement", "thread placement: ResumeThread failed; closing the suspended title thread");
    if (resume_err != 0) ::SetLastError(resume_err);
    return nullptr;
  }
  return thread;
}

uptr SetThreadAffinityMask(void* thread, uptr mask) {
  if (const std::optional<uptr> bound = bound_to()) {
    static const bool told = [mask] {
      const std::string asked = listed(static_cast<u64>(mask));
      LARP_LOG(Debug, "hle.placement",
               "thread placement: a title image places a thread with SetThreadAffinityMask; not passed on",
               log_arg("asked", asked));
      return true;
    }();
    (void)told;
    return *bound;
  }
  return LARP_HLE_HOST("kernel32.dll", "SetThreadAffinityMask", uptr(void*, uptr))(thread, mask);
}

i32 SetThreadGroupAffinity(void* thread, const GroupAffinity* affinity, GroupAffinity* previous) {
  const auto set = LARP_HLE_HOST("kernel32.dll", "SetThreadGroupAffinity",
                                 i32(void*, const GroupAffinity*, GroupAffinity*));
  if (affinity == nullptr) return set(thread, affinity, previous);
  // The title passes a `GROUP_AFFINITY` (read without assuming alignment).
  GroupAffinity asked;
  std::memcpy(&asked, affinity, sizeof asked);
  const Placed where = mode() == Mode::Title ? placed(static_cast<u64>(asked.mask)) : Placed{Placed::Dropped};
  switch (where.kind) {
    case Placed::AsItIs:
      return set(thread, affinity, previous);
    case Placed::Host: {
      // (The group as the title has it: it reads the thread's own first, and
      // the cores are all of group 0.)
      GroupAffinity host = asked;
      host.mask = static_cast<uptr>(where.mask);
      const i32 done = set(thread, &host, previous);
      said(static_cast<u64>(asked.mask), where.mask, done != 0);
      return done;
    }
    case Placed::Dropped:
      break;
  }
  said(static_cast<u64>(asked.mask), std::nullopt, true);
  if (previous == nullptr) return 1;
  // What the thread has, as the call would have told it.
  return LARP_HLE_HOST("kernel32.dll", "GetThreadGroupAffinity", i32(void*, GroupAffinity*))(thread, previous);
}

Mode parse_mode(std::optional<std::string_view> value, bool amd) {
  static constexpr std::string_view kWords[] = {"fast", "title", "free"};
  static constexpr std::string_view kAmdWords[] = {"fast", "ccd", "title", "free"};
  const std::optional<std::string_view> word =
      switches::word_in("LARP_CORES", value, amd ? std::span<const std::string_view>(kAmdWords) : std::span<const std::string_view>(kWords));
  if (word == "ccd") return Mode::Ccd;
  if (word == "title") return Mode::Title;
  if (word == "free") return Mode::Free;
  return Mode::Fast;
}

std::optional<bool> parse_ccd_pin(std::optional<std::string_view> value) {
  bool unknown = false;
  const std::optional<bool> pin = perfsw::switch_value(value, &unknown);
  if (unknown)
    log_text(Level::Warn, "hle.placement",
             std::format("LARP_CCD_PIN: \"{}\" is none of 1, on, true, yes, 0, off, false, no; ignored", *value));
  return pin;
}

usize largest_cache_domains(std::span<const std::pair<u64, u64>> caches, u64 fast) {
  std::optional<u64> largest;
  for (const auto& [size, mask] : caches) {
    if ((mask & fast) != 0 && (!largest || size > *largest)) largest = size;
  }
  if (!largest) return 0;
  std::vector<u64> masks;
  for (const auto& [size, mask] : caches) {
    if (size == *largest && (mask & fast) != 0) masks.push_back(mask & fast);
  }
  std::sort(masks.begin(), masks.end());
  masks.erase(std::unique(masks.begin(), masks.end()), masks.end());
  return masks.size();
}

u64 largest_cache_mask(std::span<const std::pair<u64, u64>> caches, u64 fast, bool one_domain) {
  std::optional<u64> largest;
  for (const auto& [size, mask] : caches) {
    if ((mask & fast) != 0 && (!largest || size > *largest)) largest = size;
  }
  if (!largest) return 0;
  std::vector<u64> masks;
  for (const auto& [size, mask] : caches) {
    if (size == *largest && (mask & fast) != 0) masks.push_back(mask & fast);
  }
  std::sort(masks.begin(), masks.end());
  masks.erase(std::unique(masks.begin(), masks.end()), masks.end());
  std::stable_sort(masks.begin(), masks.end(),
                   [](u64 a, u64 b) { return std::countr_zero(a) < std::countr_zero(b); });
  if (one_domain && masks.size() > 1) {
    for (const u64 mask : masks) {
      if (static_cast<usize>(std::popcount(mask)) >= kConsoleProcessors) return mask;
    }
  }
  u64 all = 0;
  for (const u64 mask : masks) all |= mask;
  return all;
}

HleModule module() {
  static constexpr std::string_view kDlls[] = {
      "kernel32.dll",
      "kernelbase.dll",
      "api-ms-win-core-processtopology-*",
      "api-ms-win-core-processthreads-*",
  };
  return HleModule{
      "placement",
      kDlls,
      {
          LARP_HLE_EXPORT(SetThreadGroupAffinity),
          LARP_HLE_EXPORT(SetThreadAffinityMask),
          LARP_HLE_EXPORT(CreateThread),
      },
  };
}

}  // namespace larp::hle::placement
