// Which of the host's processors the title runs on (port of larp-hle
// modules/placement.rs).
//
// The console is uniform: eight cores of one kind with two hardware threads
// each, seven of them the title's, which are the fourteen processors its
// masks count. The title places its threads by those numbers with
// `SetThreadGroupAffinity`, its only placement call. On the console that
// only keeps groups of threads apart; it says nothing about which of a
// host's cores are the better ones, and a host has kinds: cores with a
// larger shared cache, or cores of a faster class.
//
// `LARP_CORES` says what is done:
// - `fast`, the default: the threads that run the title are bound to the
//   host's better cores, with the layer's threads that do a frame's work
//   beside them, and the title's masks are not passed on: the host's
//   scheduler spreads those threads over those cores. Every other thread
//   runs on all the processors the process was started with (pipeline
//   workers, writers and watchers, the emulated console units, the host
//   libraries' threads). The process itself is not bound: a thread's mask
//   must lie inside its process's. A new thread starts with its process's
//   mask, not its creator's, so each thread is bound by itself, before it
//   runs anything of its own: the title's main thread first thing
//   (title_thread); every thread a title image creates (CreateThread here
//   creates it suspended and binds it); the layer's threads that run title
//   code as each starts (title_thread); the layer's frame threads as each
//   starts (on_frame_thread). A mask a title image gives a thread with
//   `SetThreadAffinityMask` is not passed on either. A host whose cores are
//   all alike to the process binds nothing.
// - `ccd` (the AMD flavor only, core/flavor.h; placement.rs of the AMD line): as `fast`, but on a
//   processor whose fastest cores lie under several third-level caches of one size (a symmetric
//   processor of several dies) the title's threads are bound to the first die that holds all of the
//   console's processors. In the AMD flavor `fast` takes such a processor's cores as all alike and binds
//   nothing there (binding to one die gave more long frames while streaming); the NVIDIA flavor's `fast`
//   picks the die, as its release does, and has no `ccd`.
// - `title`: the process is not bound, and a mask of console processors is
//   translated: each console processor is one host core, taken in the host's
//   order, and the thread may run on every hardware thread of the cores its
//   mask names. A host that cannot give each console processor a core of its
//   own gets no placement.
// - `free`: nothing is bound and no mask is passed on.
#pragma once

#include <optional>
#include <span>
#include <string_view>
#include <utility>

#include "larp/core/base.h"
#include "larp/core/flavor.h"
#include "larp/hle/registry.h"

namespace larp::hle::placement {

// `GROUP_AFFINITY`.
struct GroupAffinity {
  uptr mask;
  u16 group;
  u16 reserved[3];
};

// Reads the mode and, in `fast`, which processors threads are bound to, and
// has the layer's frame threads bound as they start. Called once, before any
// title code runs.
void start();

// Binds the calling thread, one that runs title code, where the title's
// threads run. Called first by such a thread.
void title_thread();

// The title's placement of a thread: not passed on, or translated from the
// console's processors to the host's, by the mode.
i32 SetThreadGroupAffinity(void* thread, const GroupAffinity* affinity, GroupAffinity* previous);

// A title image's mask for a thread: in `fast` not passed on (the answer is
// the mask the thread is taken to have, the better cores); in the other
// modes the host's call as it is.
uptr SetThreadAffinityMask(void* thread, uptr mask);

// A title image's new thread, bound where the title's threads run before it
// runs: created suspended, bound, then let go unless the title asked for it
// suspended.
void* CreateThread(const void* attributes, usize stack, const void* start, void* parameter, u32 flags, u32* id);

[[nodiscard]] HleModule module();

// The console's processors a title's masks count.
inline constexpr usize kConsoleProcessors = 14;

// What `LARP_CORES` asks for.
enum class Mode : u8 {
  Fast,
  // `fast`, with one die picked on a symmetric processor of several (the AMD flavor's word).
  Ccd,
  Title,
  Free,
};

// `LARP_CORES` (`fast`, `title` or `free`, and `ccd` where `amd`) as the word reader of
// core/switch.h reads it (any case, white space around it ignored): unset,
// empty and anything else is Mode::Fast, the last with the reader's warning.
// `amd`: the build's flavor; a parameter for the tests, which check both.
[[nodiscard]] Mode parse_mode(std::optional<std::string_view> value, bool amd = flavor::kAmd);

// Whether `mode` picks one die of a symmetric processor of several: every binding mode of the NVIDIA
// flavor (the release's placement.rs), `ccd` alone of the AMD flavor (the AMD line's).
//
// `pin` is LARP_CCD_PIN, the one switch for this choice in both flavors: 1 picks the die and 0 does not,
// in every mode that binds (`fast`, and `ccd` where it exists); unset, the flavor's rule above stays, so
// no default changes. It exists to measure the choice on the PC at hand: upstream's evidence is one
// PC's gain (larp #1214: 22.5-25.5 -> 27.3-30.9 fps) against another's freezes (#1802: 58% more frames
// of 50 ms or longer), and one machine's result is not a default (design/LESSONS-FROM-LARP.md A.3.14).
[[nodiscard]] constexpr bool one_domain(Mode mode, bool amd = flavor::kAmd,
                                        std::optional<bool> pin = std::nullopt) noexcept {
  if (pin) return *pin && (mode == Mode::Fast || mode == Mode::Ccd);
  return amd ? mode == Mode::Ccd : true;
}

// LARP_CCD_PIN's value (none: unset): 1, on, true, yes or 0, off, false, no, any case, blanks around it
// ignored; none for unset, empty and any other word (the last with a warning).
[[nodiscard]] std::optional<bool> parse_ccd_pin(std::optional<std::string_view> value);

// The processors under the largest third-level cache(s), of those in `fast`
// (the fastest core class). `caches`: each cache's size and processors.
// Where several caches of that size cover separate processors (a symmetric
// processor of several dies) their union is every core, and stays unless
// `one_domain`: then the lowest numbered one is taken alone if it holds all
// the console's processors, else the union stays.
[[nodiscard]] u64 largest_cache_mask(std::span<const std::pair<u64, u64>> caches, u64 fast, bool one_domain);
// How many separate third-level caches of the largest size lie over the processors in `fast`: the dies
// one_domain chooses among (1: nothing to choose).
[[nodiscard]] usize largest_cache_domains(std::span<const std::pair<u64, u64>> caches, u64 fast);

namespace detail {
inline constexpr u32 kCreateSuspended = 4;
// A title thread created suspended to be bound: resumed unless the title asked for it suspended. A failed
// resume (ResumeThread's u32 max) closes it and gives false: the title gets no thread (upstream larp #5672).
template <class Resume, class Close>
[[nodiscard]] bool resume_created_thread(void* thread, u32 flags, Resume&& resume, Close&& close) {
  if ((flags & kCreateSuspended) != 0) return true;
  if (resume(thread) == ~u32{0}) {
    close(thread);
    return false;
  }
  return true;
}
}  // namespace detail

}  // namespace larp::hle::placement
