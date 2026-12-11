// Title memory by address (port of larp-gpu memory.rs), for translated
// shaders that read and write through raw 40-bit addresses (the shader
// emitter's memory slot: the title's programs that walk the console's
// ray-tracing structures, which lie in plain title memory, in no buffer
// object).
//
// The copies are the ones every other access uses (a title buffer's copy, or
// the 4 MiB window of memory outside buffers), so a root view and a raw
// address reach the same host bytes. This module keeps what a shader needs to
// find them:
// - the directory: per 64 KiB page of title address space the number of the
//   copy that holds the page (0: none) and the page's byte offset in it; one
//   buffer for all lists, entries only ever go from empty to filled (and back
//   when a number is given back);
// - per view heap a run of slots with a raw unordered access view of each
//   numbered copy (slot 0 of the run: a null view, for pages without a copy);
// - the faults: the page numbers shaders found empty, read back here once a
//   frame, so the copies exist from the next frame on.
//
// A page that is not there when a shader touches it is a lost access. So
// before a dispatch the host makes ready everything it can see the dispatch
// name: the whole copy around each root view, around each pair of root
// constants that is a title address and around each root constant that is one
// in 256-byte units, and the 4 MiB after each.
//
// shortcut: a numbered copy is kept until nothing named it for kIdleFrames
// frames, and there are at most kCopies of them. Every list of such a shader
// brings up to date the numbered copies something named in the last
// kIdleFrames frames and, if it can store by address, declares them written.
//
// Not ported: the diagnostics (where_text, numbered, report).
#pragma once

#include <d3d12.h>

#include <array>
#include <optional>
#include <span>

#include "larp/core/base.h"
// rpcndr.h (through d3d12.h) defines `small`, a field name of shadow_copy.h.
#pragma push_macro("small")
#undef small
#include "larp/gpu/shadow_copy.h"
#pragma pop_macro("small")

namespace larp::gpu::memory {

inline constexpr u32 kCopies = 1023;
inline constexpr u64 kCell = u64{4} << 20;
inline constexpr u64 kPage = u64{1} << 16;
inline constexpr u64 kIdleFrames = 8;

// A buffer of the host's that the CPU writes in place: its mapping and its
// GPU address. `resource` is a reference of the buffer's holder.
struct Mapped {
  ID3D12Resource* resource = nullptr;
  u32* data = nullptr;
  u64 gpu = 0;
};

// What memory takes from the host, the view heaps, the lists and the copies
// until they are ported (null: none, or as said).
struct MemoryHooks {
  // host's card_mapped_buffer of the bind pool: `bytes` in the card's memory,
  // mapped (none: the host maps none there).
  std::optional<Mapped> (*card_mapped_buffer)(u64 bytes) = nullptr;
  // host's shared_buffer of the bind pool: `bytes` in the PC's memory, mapped.
  std::optional<Mapped> (*shared_buffer)(u64 bytes) = nullptr;
  // pieces::holds(start, len) || texture::committed(start, len): whether the
  // page is the title's memory (null: yes).
  bool (*title_memory)(u64 start, u64 len) = nullptr;
  // shadow::find (null: the shadow lookup's).
  shadow::ShadowRef (*find)(u64 address, u64 len) = nullptr;
  // Whether `copy`'s buffer allows unordered access (null: yes).
  bool (*writable_by_shaders)(const shadow::ShadowRef& copy) = nullptr;
  // host::retire of a copy let go.
  void (*retire)(shadow::ShadowRef copy) = nullptr;
  // The view heap `heap`'s `count` dynamic slots: the first (none: none left).
  std::optional<u32> (*heap_dynamic)(const void* heap, u32 count) = nullptr;
  // A null raw unordered access view in slot `slot` of `heap`.
  void (*null_raw_uav_at)(const void* heap, u32 slot) = nullptr;
  // A raw unordered access view of `buffer`'s [at, at + len) in slot `slot`.
  void (*raw_uav_at)(const void* heap, u32 slot, const shadow::HostRef& buffer, u64 at, u64 len) = nullptr;
  // HostList::first_use(key): whether `list` sees `key` for the first time.
  bool (*first_use)(void* list, usize key) = nullptr;
  // HostList::keep: `list` holds `resource` until it is reset.
  void (*keep)(void* list, ID3D12Resource* resource) = nullptr;
  // copy.refresh(list, start, len, Ask::sizeless(Who::RtWhole)).
  void (*refresh)(void* list, const shadow::ShadowRef& copy, u64 start, u64 len) = nullptr;
  // copy.gpu_writes(list, start, len).
  void (*gpu_writes)(void* list, const shadow::ShadowRef& copy, u64 start, u64 len) = nullptr;
  // The frame now (null: frame::current).
  u64 (*frame)() = nullptr;
};
void set_memory_hooks(const MemoryHooks& hooks) noexcept;

// What a dispatch's shader reads the directory and the faults by, and its
// heap's run of copies' views.
struct Ready {
  u64 directory = 0;
  u64 faults = 0;
  u32 base = 0;
};

// Before a dispatch of a shader that reads (and with `writes` stores) by
// address, recorded into `list` with view heap `heap`: the copies around the
// root views' `addresses` and the root constants that name addresses made
// ready; none if the directory cannot be made or the heap has no room.
[[nodiscard]] std::optional<Ready> ready(void* list, const void* heap, std::span<const u64> addresses,
                                         std::span<const u32> constants, bool writes);
// The view heap `heap` is gone: its run with it.
void forget_heap(const void* heap);
// Numbered copies now, their bytes, of them idle and their bytes; orphans let
// go since the start and their bytes.
[[nodiscard]] std::array<u64, 6> held();

namespace detail {
// Whether a numbered copy only the table holds (`holders`), last named in
// frame `used`, is an orphan in frame `now`.
[[nodiscard]] constexpr bool orphaned(usize holders, u64 used, u64 now) noexcept {
  return holders == 1 && used + kIdleFrames <= now;
}
// The directory entry of `page` (copy number, offset), as a shader reads it.
[[nodiscard]] std::pair<u32, u32> entry(u64 page);
// The copy number `n`'s span (none: not numbered).
[[nodiscard]] std::optional<std::pair<u64, u64>> numbered(u32 n);
// The fault buffer's dwords (tests write faults into it).
[[nodiscard]] u32* faults();
// Gives up the directory and its copies (tests).
void reset_for_test();
}  // namespace detail

}  // namespace larp::gpu::memory
