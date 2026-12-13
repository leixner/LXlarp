// Mip streaming's functions that name memory, replaced whole (port of the
// Rust front end's mips.rs).
//
// The title kept the address of a range of its memory where a texture's
// levels lived: in the texture's memory field (+0x18) and in a job entry's
// memory field (+8); it read the levels' bytes into the range, made its
// views at the address, mapped and unmapped the range's pages and gave it
// back to its allocator. The functions that did so are replaced whole here
// (detour::replace, no original kept, no byte edited): each is the title's
// function transcribed branch for branch from its decompilation and its
// disassembly, its slot, entry and texture writes and its calls as the
// title's, and only the lines that named memory changed. Where the title
// asked its allocator for a range, the layer hands out a handle
// (mips_layer.h); a read's destination is the layer's buffer for the
// handle's open change, and no read is made for a change the layer answered
// from a texture it has on the card (the kept textures: the handle's range
// names its content, At::content); a mapping command is a change of the
// handle's level set or nothing; a free is the handle's release; a view at a
// handle is the layer's view. The functions run where the title's did: the
// mip functions on the stream tick's thread under the title's mip lock, the
// address getter and the view writers on whatever thread makes or views a
// texture, the reader where the title calls it.
//
// The count of the stream pool is the title's, except that a small range
// (one whose rounded size is not a multiple of 64 KiB: the title's own test
// at its release) is counted at its size where the console counted the
// bucket blocks the range lay in: added to the residency update's counter
// when it is handed out, taken from it (or released) when it is given back.
// The size each small handle was counted at is kept until its release.
//
// A loaded texture (a resource's, placed by `tex_init_loaded_q`) is held
// under the third kind of handle (Layer::hand_out_loaded), handed out with
// the texture's bytes at its place. Replaced whole for it:
// `tex_init_loaded_q`, which hands out the handle where the title passed the
// texture's memory to `tex_create_d3d_resource` and tells the layer whether
// the memory field names it once that call has returned; `tex_release`, for
// every texture, which tells the layer the field no longer names a loaded
// handle; the title's CPU readers of loaded texels: the eight CPU sampler
// view fills, which give their view a plain image of the texture's level,
// kept for the process's life, and a layout object of this module's
// (plain_layout) whose vtable answers for a plain image; and the wind's two,
// which make their readback items as the title does with no copy out and
// give each a plain image of its level in the title's own allocation, as the
// title's copy out does, so that the item owns it and frees it with itself.
// The images come from the layer (level_image), on the reader's thread,
// which waits for the card if it must. A reader's texture with no handle
// (the title's own fallback textures) goes the title's way. The colour
// ramp's sampler stands, and the two calls in it that name texture memory
// call this module (ramp_address, ramp_layout). One reader takes no plain
// image: `tex_rows_u32_read_from_memory_q` reads the texture's memory
// itself, linearly, and is given the memory's start as it was placed
// (rows_from_memory). A view of any texture whose
// address is a handle is the layer's view of the handle, with a resource
// object or without one (placed_view).
//
// Notation: `cur` the levels an entry holds now (qword 0 bits 0-2), `w` the
// levels it wants (bits 61-63), `n` the class's count of levels that reload
// whole (class dword +4 bits 24-26), `E` the class's level entries (dword +4
// bits 0-2, one more when the class key is 0x10000000 or above); a count of
// `k` levels starts at entry `E - k`. Branch labels are the title's addresses.
#include "mips.h"
#include "larp/gpu/mip_trace.h"

#include <intrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "larp/core/log.h"
#include "larp/loader/detour.h"
#include "larp/loader/tls.h"
#include "loader_text.h"

namespace larp::app::mips {

namespace {

using detail::block_format;
using detail::LayoutVtable;
using detail::Measures;
using detail::PlainLayout;
using detail::small;
using game::hooks::Function;
using game::mips::Mips;

constexpr const char* kModule = "larp::mips";

// With LARP_HOOK_FIRST_CALLS defined (a check of a new build that the hooks
// are reached; not in the Rust): the first call of each is said.
#if defined(LARP_HOOK_FIRST_CALLS)
#define LARP_FIRST_CALL(name)                               \
  do {                                                      \
    static std::atomic<bool> said{false};                   \
    if (!said.exchange(true, std::memory_order_relaxed))    \
      log_text(Level::Debug, kModule, "first call of " name); \
  } while (0)
#else
#define LARP_FIRST_CALL(name) ((void)0)
#endif

template <class... A>
void say(Level level, std::format_string<A...> fmt, A&&... a) {
  log_text(level, kModule, std::format(fmt, std::forward<A>(a)...));
}

// The table of the build and where the image is.
struct At;
const Mips* g_m = nullptr;
uptr g_base = 0;
const Layer* g_layer = nullptr;

const Layer& layer() noexcept { return *g_layer; }

// The job entry's texinfo bits.
constexpr u64 kTexinfo = 0x1FFF'FFFF'FFFF'FFF8;

// A value of `T` at `at` (title memory, any alignment).
template <class T>
T get(uptr at) noexcept {
  T v;
  std::memcpy(&v, reinterpret_cast<const void*>(at), sizeof v);
  return v;
}

template <class T>
void put(uptr at, T value) noexcept {
  std::memcpy(reinterpret_cast<void*>(at), &value, sizeof value);
}

// A block handed to title code by address, as the title's own stack blocks:
// 16-byte aligned, zeroed.
template <usize N>
struct alignas(16) Block {
  u8 b[N]{};

  [[nodiscard]] uptr at() const noexcept { return reinterpret_cast<uptr>(b); }
  void set_u16(usize offset, u16 value) noexcept { std::memcpy(b + offset, &value, 2); }
  void set_u32(usize offset, u32 value) noexcept { std::memcpy(b + offset, &value, 4); }
  void set_u64(usize offset, u64 value) noexcept { std::memcpy(b + offset, &value, 8); }
  void set_f32(usize offset, f32 value) noexcept { std::memcpy(b + offset, &value, 4); }
  [[nodiscard]] u16 get16(usize offset) const noexcept {
    u16 v;
    std::memcpy(&v, b + offset, 2);
    return v;
  }
  [[nodiscard]] u32 get32(usize offset) const noexcept {
    u32 v;
    std::memcpy(&v, b + offset, 4);
    return v;
  }
  [[nodiscard]] u64 get64(usize offset) const noexcept {
    u64 v;
    std::memcpy(&v, b + offset, 8);
    return v;
  }
  // 16 bytes from title memory at `from`.
  void copy16(usize offset, uptr from) noexcept { std::memcpy(b + offset, reinterpret_cast<const void*>(from), 16); }
  // The first 14 dwords (a console resource description).
  [[nodiscard]] std::array<u32, 14> words14() const noexcept {
    std::array<u32, 14> w;
    std::memcpy(w.data(), b, sizeof w);
    return w;
  }
};

// A class table entry (56 bytes).
struct Class {
  uptr p;

  [[nodiscard]] u16 word(usize offset) const noexcept { return get<u16>(p + offset); }
  [[nodiscard]] u32 key() const noexcept { return get<u32>(p); }
  [[nodiscard]] u32 d1() const noexcept { return get<u32>(p + 4); }
  [[nodiscard]] u32 n() const noexcept { return (d1() >> 24) & 7; }
  // Description flag 0x8000000: the view of a whole swap moves at the
  // release, not at the swap-in.
  [[nodiscard]] bool late_view() const noexcept { return (d1() & 0x800'0000) != 0; }
  // `E`: the class's level entries.
  [[nodiscard]] u32 entries() const noexcept { return (d1() & 7) + (key() >= 0x1000'0000 ? 1u : 0u); }
  // The entry where a count of `k` levels starts.
  [[nodiscard]] u32 first(u32 k) const noexcept { return entries() - k; }
  // The level entry's offset and pages in the full layout (4 KiB units).
  [[nodiscard]] u16 offset(u32 entry) const noexcept { return word(24 + 2 * static_cast<usize>(entry)); }
  [[nodiscard]] u16 pages(u32 entry) const noexcept { return word(32 + 2 * static_cast<usize>(entry)); }
  [[nodiscard]] u16 slices() const noexcept { return word(40); }
  [[nodiscard]] u16 stride() const noexcept { return word(42); }
  // The full texture's bytes (+44) and the in-place base (+48).
  [[nodiscard]] u32 size() const noexcept { return get<u32>(p + 44); }
  [[nodiscard]] u16 base() const noexcept { return word(48); }
  [[nodiscard]] uptr desc() const noexcept { return p + 8; }
  // The bytes of the level entry's pages.
  [[nodiscard]] u32 page_bytes(u32 entry) const noexcept { return static_cast<u32>(pages(entry)) << 12; }
};

// A mip slot (16 bytes): +0 the texture, +8 a dword, +11 the loads pending,
// +12 the levels requested, +14 the levels resident.
struct Slot {
  uptr p;

  [[nodiscard]] u64 texture() const noexcept { return get<u64>(p); }
  void set_texture(u64 texture) const noexcept { put<u64>(p, texture); }
  [[nodiscard]] u32 dword8() const noexcept { return get<u32>(p + 8); }
  // The title's byte, which it changes with locked instructions.
  [[nodiscard]] char* pending_at() const noexcept { return reinterpret_cast<char*>(p + 11); }
  void pending_add(char by) const noexcept { _InterlockedExchangeAdd8(pending_at(), by); }
  [[nodiscard]] u8 pending() const noexcept {
    return static_cast<u8>(_InterlockedExchangeAdd8(pending_at(), 0));
  }
  [[nodiscard]] u8 requested() const noexcept { return get<u8>(p + 12); }
  void set_requested(u32 levels) const noexcept { put<u8>(p + 12, static_cast<u8>(levels)); }
  [[nodiscard]] u8 resident() const noexcept { return get<u8>(p + 14); }
  void set_resident(u32 levels) const noexcept { put<u8>(p + 14, static_cast<u8>(levels)); }
  // The first level the view shows: of min(requested, resident) levels, 15
  // (the coarsest only) for none.
  [[nodiscard]] u32 shown(Class klass) const noexcept {
    const u8 levels = std::min(requested(), resident());
    return levels != 0 ? klass.first(levels) : 15;
  }
};

// A job entry (16 bytes): the levels and the texinfo, then the memory.
struct Entry {
  uptr p;

  [[nodiscard]] u64 levels() const noexcept { return get<u64>(p); }
  [[nodiscard]] uptr texinfo() const noexcept { return static_cast<uptr>(levels() & kTexinfo); }
  [[nodiscard]] u32 cur() const noexcept { return static_cast<u32>(levels() & 7); }
  [[nodiscard]] u32 wanted() const noexcept { return static_cast<u32>(levels() >> 61); }
  [[nodiscard]] u64 memory() const noexcept { return get<u64>(p + 8); }
  void set_memory(u64 memory) const noexcept { put<u64>(p + 8, memory); }
};

// The title's calls. Every argument goes as a full register or stack slot.
struct At {
  const Mips& m;
  uptr base;

  [[nodiscard]] uptr f(usize rva) const noexcept { return base + rva; }
  [[nodiscard]] uptr g(usize rva) const noexcept { return base + rva; }
  u64 call0(usize rva) const { return reinterpret_cast<u64 (*)()>(f(rva))(); }
  u64 call1(usize rva, u64 a) const { return reinterpret_cast<u64 (*)(u64)>(f(rva))(a); }
  u64 call2(usize rva, u64 a, u64 b) const { return reinterpret_cast<u64 (*)(u64, u64)>(f(rva))(a, b); }
  u64 call3(usize rva, u64 a, u64 b, u64 c) const {
    return reinterpret_cast<u64 (*)(u64, u64, u64)>(f(rva))(a, b, c);
  }
  u64 call4(usize rva, u64 a, u64 b, u64 c, u64 d) const {
    return reinterpret_cast<u64 (*)(u64, u64, u64, u64)>(f(rva))(a, b, c, d);
  }

  // `xmem_stream_pool_release(bytes)`.
  void pool_release(u64 bytes) const { call1(m.calls.pool_release, bytes); }
  // `xmem_mip_round_alloc_size(bytes) -> bytes`.
  [[nodiscard]] u32 round_size(u32 bytes) const { return static_cast<u32>(call1(m.calls.round_size, bytes)); }
  // `tex_mip_texinfo_name_hash(texinfo)`.
  [[nodiscard]] u64 name_hash(uptr texinfo) const { return call1(m.calls.name_hash, texinfo); }
  // `xmem_stream_read_to_address_q` of level entry `entry` (from `extra`
  // bytes into it) of the texinfo's file into `destination`:
  // `tex_mip_file_offset_q(texinfo, entry)`, `tex_mip_file_object_q(file
  // index)` (byte +4), then the read of (file, offset, destination,
  // destination offset, size).
  void read(uptr texinfo, u32 entry, u32 extra, u8* destination, u32 size) const {
    const u64 offset = call2(m.calls.file_offset, texinfo, entry) + extra;
    const u64 file = call1(m.calls.file_object, get<u8>(texinfo + 4));
    reinterpret_cast<u64 (*)(u64, u64, u64, u64, u64)>(f(m.calls.read))(file, offset,
                                                                        reinterpret_cast<u64>(destination), 0, size);
  }
  // read() of level entry `entry` (from `extra` bytes into it) into
  // `handle`'s open change at `offset` of its range, `size` bytes; when
  // `wants` is false (the layer answered the change from a texture on the
  // card) no read is made, and that is counted.
  void read_for(u64 handle, bool wants, uptr texinfo, u32 entry, u32 extra, u32 offset, u32 size) const {
    if (wants) {
      read(texinfo, entry, extra, layer().read_into(handle, offset, size), size);
    } else {
      layer().not_read(size);
    }
  }
  // `tex_take_storage_or_release_deferred_q(texture, from)`.
  void take_storage(u64 texture, u64 from) const { call2(m.calls.take_storage, texture, from); }
  // `tex_release_ref(texture)`.
  void release_ref(u64 texture) const { call1(m.calls.release_ref, texture); }
  // `desc_texture_srv_set_min_mip(texture, 2, first)`.
  void set_min_mip(u64 texture, u32 first) const { call3(m.calls.set_min_mip, texture, 2, first); }
  // `tex_mip_slot_srv_set_min_mip(slot index, first)`.
  void slot_set_min_mip(uptr texinfo, u32 first) const {
    call2(m.calls.slot_set_min_mip, get<u16>(texinfo + 6), first);
  }
  // `tex_create_thunk(owner, desc, cpu 1, mapping 2, placement, bind 8, gpu
  // 0, clear, packed 0, existing 0)`, placed at `address` with a view of
  // `view_size` bytes, as both mip sites build it.
  [[nodiscard]] u64 create_texture(u64 owner, Class klass, u64 address, u64 view_size) const {
    Block<48> placement;
    placement.set_u64(0x10, address);
    placement.set_u64(0x18, view_size);
    const Block<16> clear;
    const auto fn = reinterpret_cast<u64 (*)(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64)>(
        f(m.calls.create_texture));
    return fn(owner, klass.desc(), 1, 2, placement.at(), 8, 0, clear.at(), 0, 0);
  }
  // `tex_desc_to_d3d_desc_thunk(out, desc, bind, 1)`.
  void d3d_desc(Block<56>& out, uptr desc, u16 bind) const { call4(m.calls.d3d_desc, out.at(), desc, bind, 1); }
  [[nodiscard]] bool tracked(uptr texture) const noexcept {
    return static_cast<u16>(get<u16>(texture + 0x12) - 1) < get<u16>(g(m.globals.tracked));
  }
  [[nodiscard]] Class klass(uptr texinfo) const noexcept {
    const u32 key = get<u32>(texinfo);
    return Class{g(m.globals.classes) + 56 * (static_cast<usize>(key) & 0xFFF)};
  }
  // What names the texinfo's content but its first level: the hash of its
  // file's path (the file record's +36) and its index in the file's
  // texinfos, as the title's name hash computes it. None with no record, or
  // a texinfo before the record's texinfos.
  [[nodiscard]] std::optional<Content> content(uptr texinfo) const noexcept {
    const uptr file = get<uptr>(g(m.globals.files) + 8 * static_cast<usize>(get<u8>(texinfo + 4)));
    if (file == 0) return std::nullopt;
    const uptr first = get<uptr>(file);
    if (texinfo < first) return std::nullopt;
    const uptr index = (texinfo - first) & 0x7'FFFF'FFF8;
    return Content{.path = get<u32>(file + 36), .index = static_cast<u32>(index / 8)};
  }
  [[nodiscard]] Slot slot(uptr texinfo) const noexcept {
    return Slot{get<uptr>(g(m.globals.slots)) + 16 * static_cast<usize>(get<u16>(texinfo + 6))};
  }
};

// Set before the replacements are placed.
At at() noexcept { return At{*g_m, g_base}; }

// A texture's memory field.
u64 memory_of(u64 texture) noexcept { return get<u64>(static_cast<uptr>(texture) + 0x18); }
void set_memory_of(u64 texture, u64 value) noexcept { put<u64>(static_cast<uptr>(texture) + 0x18, value); }

// What a premise of these replacements that turns out wrong looks like; each
// said once.
enum class Warn : u8 {
  // A value the title gives back, or asks about, as a handle is not one.
  NotHandle,
  // A small handle given back with no size counted for it, or at another
  // size than it was counted at.
  SmallCount,
  // `tex_get_gpu_address` asked of a texture whose memory is a mip handle.
  AddressOfHandle,
  // A view at a handle through the alias-format path.
  ViewOfHandle,
  // The CPU reader's texture: none, its memory no handle, or a handle not
  // handed out for a CPU reader.
  Reader,
  // The reader's plain image does not fit the item.
  ReaderImage,
  // A loaded texture placed with no memory, or with a handle already in its
  // memory field: no handle is handed out for it.
  LoadedMemory,
  // A level's plain image from the layer does not have the measures of the
  // layout it is laid out by.
  LoadedImage,
  // A readback item of a loaded texture with a GPU copy destination (+0x50).
  LoadedCopy,
  // A CPU sampler view's layout from the title missing, or for other
  // measures than its texture's level.
  ViewLayout,
  // The colour ramp's texture is no loaded handle's, or has no plain image.
  RampTexture,
  Count,
};

std::atomic<bool> g_warned[static_cast<usize>(Warn::Count)];

template <class... A>
void warn(Warn kind, std::format_string<A...> fmt, A&&... a) {
  if (!g_warned[static_cast<usize>(kind)].exchange(true, std::memory_order_relaxed))
    log_text(Level::Warn, kModule, "mips: " + std::format(fmt, std::forward<A>(a)...));
}

// A branch of the title's function that is not transcribed (each named where
// it stands): one its callers cannot reach, or one where the title itself
// stops at a breakpoint. Said, then the process stops.
[[noreturn]] void unreached(u64 address, std::string_view what) {
  say(Level::Error, "mips: the title's branch at {:#x} was reached ({}), which is not transcribed; stopping", address,
      what);
  log_flush();
#if defined(LARP_FLAVOR_AMD) || defined(LARP_CPP_AMD)
  // The AMD line's mips.rs: reached after a lost device too (a level that could not be read back), so the
  // submitting thread gets the time to log the removal (device-removed data) and end the run itself.
  std::this_thread::sleep_for(std::chrono::seconds(5));
#endif
  std::abort();
}

// The size each small whole handle was counted at, and the handles handed
// out for the title's CPU reader.
struct Kept {
  std::mutex mu;
  std::unordered_map<u64, u32> small;
  std::unordered_set<u64> cpu_read;
};
Kept& kept() {
  static auto* const k = new Kept();
  return *k;
}

// A handle for the class's texture at `texinfo`: `kind`, from level entry
// `first`, of `size` bytes asked; `hash` the texinfo's name hash.
u64 hand_out(const At& t, Kind kind, uptr texinfo, Class klass, u32 first, u32 size, u64 hash) {
  Block<56> desc;
  t.d3d_desc(desc, klass.desc(), 8);
  const bool cpu_read = hash == t.m.globals.readback_hash;
  // The title's view of a cube in a whole range names level 0 of the
  // description shifted to the range's first level: the range's bytes are
  // that image. The description's array size (+4), kind (+6, 2 a cube),
  // levels (+0xA) and flags (+0xC, +0xD), as the view writer reads them from
  // the texture's copy.
  const uptr d = klass.desc();
  const u16 array = get<u16>(d + 4);
  const u8 dim = get<u8>(d + 6), levels = get<u8>(d + 0xA), flags12 = get<u8>(d + 0xC);
  const i8 flags13 = get<i8>(d + 0xD);
  const bool shifted = kind == Kind::Whole && dim == 2 && array < 7 && flags13 >= 0 && (flags12 & 0x10) == 0 &&
                       first != static_cast<u32>(levels) - 1;
  Range range;
  range.kind = kind;
  range.texinfo = texinfo;
  range.klass = get<u64>(klass.p);
  range.desc = desc.words14();
  range.first = first;
  range.size = size;
  range.cpu_read = cpu_read;
  range.shifted = shifted;
  range.content = t.content(texinfo);
  const u64 handle = layer().hand_out(range);
  if (cpu_read) {
    std::lock_guard lock(kept().mu);
    kept().cpu_read.insert(handle);
  }
  return handle;
}

// A whole handle of `size` (rounded) bytes, counted: a small one at its size
// into `counter`.
u64 hand_out_whole(const At& t, uptr texinfo, Class klass, u32 first, u32 size, u64 hash, i32& counter) {
  const u64 handle = hand_out(t, Kind::Whole, texinfo, klass, first, size, hash);
  if (small(size)) {
    {
      std::lock_guard lock(kept().mu);
      kept().small[handle] = size;
    }
    counter = static_cast<i32>(static_cast<u32>(counter) + size);
  }
  return handle;
}

// Releases `handle`, a whole range the title gives back at `size` (rounded)
// bytes: the bytes it was counted at if it is small, none if not.
std::optional<u32> release_whole(u64 handle, u32 size) {
  if (!layer().is_handle(handle)) {
    warn(Warn::NotHandle, "a whole range given back is no handle ({:#x})", handle);
    return std::nullopt;
  }
  std::optional<u32> counted;
  {
    std::lock_guard lock(kept().mu);
    if (const auto it = kept().small.find(handle); it != kept().small.end()) {
      counted = it->second;
      kept().small.erase(it);
    }
    kept().cpu_read.erase(handle);
  }
  layer().release(handle);
  if (counted) {
    if (*counted != size)
      warn(Warn::SmallCount, "a small handle given back at {:#x} bytes was counted at {:#x}", size, *counted);
    return counted;
  }
  if (small(size)) {
    warn(Warn::SmallCount, "a small handle given back at {:#x} bytes was not counted", size);
    return size;
  }
  return std::nullopt;
}

// What a whole range given back takes from the pool's count: what it was
// counted at, or its size when it is not small.
std::optional<u32> given_back(u64 handle, u32 size) {
  if (const std::optional<u32> bytes = release_whole(handle, size)) return bytes;
  return !small(size) ? std::optional<u32>(size) : std::nullopt;
}

// Releases an in-place handle.
void release_in_place(u64 handle) {
  if (!layer().is_handle(handle)) {
    warn(Warn::NotHandle, "an in-place range given back is no handle ({:#x})", handle);
    return;
  }
  {
    std::lock_guard lock(kept().mu);
    kept().cpu_read.erase(handle);
  }
  layer().release(handle);
}

// The in-place handle `handle` holds the levels from entry `first` on.
void set_levels(u64 handle, u32 first) {
  if (layer().is_handle(handle)) {
    layer().set_levels(handle, first);
  } else {
    warn(Warn::NotHandle, "an in-place texture's memory is no handle ({:#x})", handle);
  }
}

// `tex_mip_free_texture_va_q(texture)` 0x14041DB90: an in-place texture's
// handle released and its memory field cleared (the title gave the range's
// address space back), with no count.
void free_texture_va(u64 texture) {
  const u64 handle = memory_of(texture);
  if (handle != 0) {
    release_in_place(handle);
    set_memory_of(texture, 0);
  }
}

// `tex_mip_create_texture_fresh_range_q(texinfo, size, view size, &counter)`
// 0x145204D60: a whole handle of `size` bytes holding the levels from entry
// `first` (the residency update's wanted count; the title's function had no
// use for it), and the texture placed at it with a view of `view` bytes
// (`size` when 0). The title's allocation could fail and give no texture; a
// handle is never 0.
u64 fresh_range(const At& t, uptr texinfo, u32 first, u32 size, u32 view, i32& counter) {
  const Class klass = t.klass(texinfo);
  const u64 hash = t.name_hash(texinfo);
  const u64 handle = hand_out_whole(t, texinfo, klass, first, size, hash, counter);
  // 0x145204E12
  return t.create_texture(hash, klass, handle, view != 0 ? view : size);
}

// The slot takes the job's new texture (the residency update's, at
// `memory`): its storage moves into the slot's texture if it has one, else
// it becomes the slot's texture.
void slot_takes(const At& t, Slot slot, u64 memory) {
  if (slot.texture() != 0) {
    t.take_storage(slot.texture(), memory);
  } else {
    slot.set_texture(memory);
    slot.set_resident(0);
  }
}

// `tex_mip_commit_levels_q(texinfo, entry)` 0x1443C4850: the reads of the
// job's new levels. A whole set: one read of it into the whole handle. In
// place: per new level entry (one read of them all for a single slice). The
// title's mapping of the new levels' pages (pager op 2, per slice) is the
// handle's level set: set at its hand-out, or here for a growth of the slot
// texture's handle. Every read asked, the change is issued. A change the
// layer answered from a texture on the card makes none of the reads; the
// rest is as the title's (the job's stamp, lists and the pool's count are
// the residency update's, unchanged).
void commit_levels(const At& t, uptr texinfo, Entry entry) {
  const Slot slot = t.slot(texinfo);
  const u32 cur = entry.cur(), w = entry.wanted();
  if (cur == 0 && w == 0) {
    // 0x1443C48CF
    slot.set_texture(entry.memory());
    slot.set_resident(0);
    return;
  }
  const Class klass = t.klass(texinfo);
  const u32 n = klass.n();
  if (n >= w) {
    // 0x1443C48DF: the whole set into the whole handle.
    const u64 memory = entry.memory();
    u64 handle;
    if (memory == 0) {
      // 0x1443C490B
      handle = memory_of(slot.texture());
    } else if (cur != 0) {
      handle = memory;
    } else {
      // The first residency: the handle is the new texture's memory.
      handle = memory_of(memory);
      slot_takes(t, slot, memory);
    }
    const u32 first = klass.first(entry.wanted());
    const u32 bytes = klass.page_bytes(first);
    // 0x1443C4BD8
    t.read_for(handle, layer().wants_reads(handle), texinfo, first, 0, 0, bytes);
    layer().issued(handle);
    return;
  }
  u64 handle;
  u32 held;
  if (cur == 0) {
    // 0x1443C48F5: the first residency, in place.
    slot_takes(t, slot, entry.memory());
    handle = memory_of(slot.texture());
    held = 0;
  } else if (n < cur) {
    // 0x1443C4945: in place -> in place, the slot texture's handle grows.
    handle = memory_of(slot.texture());
    set_levels(handle, klass.first(w));
    held = cur;
  } else {
    // 0x1443C48C1: whole -> in place, every level into the new handle.
    handle = entry.memory();
    held = 0;
  }
  // The layer may have the new level set on the card: then no read.
  const bool wants = layer().wants_reads(handle);
  // 0x1443C4962
  const u32 next = klass.first(held + 1);
  const u16 start = held == 0 ? u16{0} : klass.offset(next);
  const u16 slices = klass.slices();
  if (slices != 0) {
    const u32 to = static_cast<u32>(klass.offset(next)) << 12;
    const u32 last = klass.first(w);
    const u16 span = static_cast<u16>(static_cast<u16>(klass.pages(last) + klass.offset(last)) - start);
    const u32 bytes = static_cast<u32>(span) << 12;
    if (slices == 1) {
      // 0x1443C4A7F: the new levels in one read.
      t.read_for(handle, wants, texinfo, next, 0, to, bytes);
      layer().issued(handle);
      return;
    }
  }
  if (static_cast<u8>(held) < static_cast<u8>(w)) {
    u32 k = held;
    for (;;) {
      k += 1;
      const u32 level_entry = klass.first(k);
      // `tex_mip_class_level_bytes(the texinfo's first dword, level entry)`.
      const u32 level = static_cast<u32>(t.call2(t.m.calls.level_bytes, get<u32>(texinfo), level_entry));
      if (slices != 0) {
        const u32 part = level & 0xFFF'0000;
        u32 from = 0;
        for (u32 slice = 0; slice < slices; ++slice) {
          const u32 to = (static_cast<u32>(klass.offset(level_entry)) + slice * static_cast<u32>(klass.stride())) << 12;
          // 0x1443C4B41
          t.read_for(handle, wants, texinfo, level_entry, from, to, part);
          from += part;
        }
      }
      if (k == w) break;
    }
  }
  layer().issued(handle);
}

// `tex_mip_drop_levels_q(texinfo, entry, &counter)` 0x1443C4D90: a drop to
// no level gives the slot texture's handle back and releases or empties the
// texture; a drop in place shrinks the handle's level set (the title
// unmapped the dropped levels' pages, pager op 5 per slice).
void drop_levels(const At& t, uptr texinfo, Entry entry, i32& counter) {
  const Slot slot = t.slot(texinfo);
  const u32 cur = entry.cur(), w = entry.wanted();
  if (cur == 0 && w == 0) {
    // 0x1443C4F03
    if (slot.dword8() == 0 && slot.texture() != 0) {
      t.release_ref(slot.texture());
      slot.set_texture(0);
      slot.set_resident(0);
    }
    return;
  }
  const Class klass = t.klass(texinfo);
  const u32 n = klass.n();
  bool keep;
  if (n >= cur) {
    // 0x1443C4F1E: a whole set dropped. The residency update calls the drop
    // only for w == 0 or n < w, so with n >= cur > w, w is 0.
    if (w != 0) unreached(0x1'443C'4F4E, "a whole set dropped to some levels");
    const u32 size = t.round_size(klass.page_bytes(klass.first(cur)));
    // 0x1443C4F49: `tex_mip_free_fresh_range_q`.
    const u64 texture = slot.texture();
    if (const std::optional<u32> bytes = release_whole(memory_of(texture), size))
      counter = static_cast<i32>(static_cast<u32>(counter) - *bytes);
    set_memory_of(texture, 0);
    keep = entry.memory() != 0 || slot.dword8() != 0;
  } else if (w == 0) {
    // 0x1443C4EC9: in place, to none.
    const u32 dword8 = slot.dword8();
    const u64 memory = entry.memory();
    free_texture_va(slot.texture());
    keep = memory != 0 || dword8 != 0;
  } else {
    // 0x1443C4F6D: in place, to fewer.
    const u64 handle = memory_of(slot.texture());
    set_levels(handle, klass.first(w));
    layer().issued(handle);
    if (static_cast<u32>(slot.resident()) > w) slot.set_resident(w);
    return;
  }
  if (keep) {
    // 0x1443C4F88
    t.take_storage(slot.texture(), 0);
    t.set_min_mip(slot.texture(), 0);
  } else {
    // 0x1443C4F5F
    t.release_ref(slot.texture());
    slot.set_texture(0);
  }
  slot.set_resident(0);
}

// The stream tick holds the title's mip lock. A new handle can be
// a promotion too, which the renderer alone cannot distinguish.
void trace_levels(u32 cur, u32 w, u32 n, Class klass, bool first_entry) {
  static const bool trace = [] {
    const char* const v = std::getenv("LARP_MIP_STATS");
    return v && std::strcmp(v, "1") == 0;
  }();
  if (trace) {
    struct Counts {
      u64 first = 0, whole = 0, transition = 0, inplace = 0, finest = 0, drops = 0;
    };
    static Counts counts;
    if (w > cur) {
      if (!cur) ++counts.first;
      else if (n >= w) ++counts.whole;
      else if (n >= cur) ++counts.transition;
      else ++counts.inplace;
      counts.finest += klass.first(w) == 0;
    } else if (cur > w) {
      ++counts.drops;
    }
    if (first_entry) {
      using Clock = std::chrono::steady_clock;
      static auto next = Clock::now();
      const auto now = Clock::now();
      if (now >= next) {
        next = now + std::chrono::seconds(2);
        say(Level::Info, "mip jobs: first_residency={} whole_upgrade={} whole_to_inplace={} inplace_upgrade={} "
                         "loads_to_zero={} drops={}", counts.first, counts.whole, counts.transition,
            counts.inplace, counts.finest, counts.drops);
        counts = {};
      }
    }
  }
}

// In place of `tex_mip_residency_update_q(job) -> issued seq` 0x140122CE0,
// with `tex_mip_drop_levels_q`, `tex_mip_commit_levels_q` and
// `tex_mip_create_texture_fresh_range_q`, which only it calls: the job's
// drops, then its loads, then the count and the job moved to the reading
// list, stamped with the reader's issued sequence. The title's job, its ring
// and entries, its lists; under the title's lock.
u64 residency_update(u64 job_at) {
  LARP_FIRST_CALL("residency_update");
  const At t = at();
  const uptr job = static_cast<uptr>(job_at);
  i32 counter = 0;
  {
    const u32 read_at = get<u32>(job + 0x68), write_at = get<u32>(job + 0x6C);
    if (write_at != read_at) {
      const uptr ring = get<uptr>(job + 0x60);
      const u32 capacity = get<u32>(ring + 0x10);
      const uptr entries = get<uptr>(ring);
      u32 i = read_at;
      for (;;) {
        const Entry entry{entries + 16 * static_cast<usize>(i)};
        const u64 levels = entry.levels();
        // 0x140122D5C: drops (cur > w) to none, or of an in-place set.
        if (static_cast<u8>(levels & 7) > static_cast<u8>(levels >> 61)) {
          const uptr texinfo = entry.texinfo();
          if (levels < (u64{1} << 61) || static_cast<u64>(t.klass(texinfo).n()) < (levels >> 61))
            drop_levels(t, texinfo, entry, counter);
        }
        i += 1;
        if (i == capacity) i = 0;
        if (write_at == i) break;
      }
    }
  }
  const i32 out = get<i32>(job + 0x7C);
  if (out < 0) {
    // 0x140122DBB
    const i32 bytes = static_cast<i32>(static_cast<u32>(out) * static_cast<u32>(-65536));
    t.pool_release(static_cast<u64>(static_cast<i64>(bytes)));
  }
  {
    const u32 first_entry = get<u32>(job + 0x68);
    u32 i = first_entry;
    const u32 write_at = get<u32>(job + 0x6C);
    if (write_at != i) {
      const uptr ring = get<uptr>(job + 0x60);
      const u32 capacity = get<u32>(ring + 0x10);
      const uptr entries = get<uptr>(ring);
      for (;;) {
        const Entry entry{entries + 16 * static_cast<usize>(i)};
        const uptr texinfo = entry.texinfo();
        const Class klass = t.klass(texinfo);
        const u32 cur = entry.cur(), w = entry.wanted(), n = klass.n();
        trace_levels(cur, w, n, klass, i == first_entry);
        if (cur >= w) {
          // 0x140122E98: a drop to a coarser whole set (or the same): one
          // read of the set into a new whole range.
          if (w >= 1 && n >= w) {
            const u32 first = klass.first(w);
            const u32 bytes = klass.page_bytes(first);
            const u32 size = t.round_size(bytes);
            const u64 handle = hand_out_whole(t, texinfo, klass, first, size, t.name_hash(texinfo), counter);
            entry.set_memory(handle);
            // 0x140122F1B (none for a set the layer has on the card)
            t.read_for(handle, layer().wants_reads(handle), texinfo, first, 0, 0, bytes);
            layer().issued(handle);
            t.slot(texinfo).set_requested(entry.wanted());
          }
        } else {
          if (cur == 0) {
            u64 texture;
            if (n >= w) {
              // 0x140123043: the first residency, whole.
              const u32 size = t.round_size(klass.page_bytes(klass.first(w)));
              texture = fresh_range(t, texinfo, klass.first(w), size, klass.size(), counter);
            } else {
              // 0x140122F52: the first residency, in place. The title placed
              // the texture at its range plus class+48; nothing is added to
              // a handle.
              const u64 hash = t.name_hash(texinfo);
              const u64 handle = hand_out(t, Kind::InPlace, texinfo, klass, klass.first(w), klass.size(), hash);
              const u64 view = klass.size() - static_cast<u32>(klass.base());
              // 0x140122FF3
              texture = t.create_texture(hash, klass, handle, view);
            }
            if (texture == 0) unreached(0x1'4012'3060, "tex_create gave no texture for a mip slot");
            entry.set_memory(texture);
          } else if (n >= w) {
            // 0x140123015: whole -> whole.
            const gpu::mips::ReplacementScope replacing;
            const u32 size = t.round_size(klass.page_bytes(klass.first(w)));
            const u64 handle =
                hand_out_whole(t, texinfo, klass, klass.first(w), size, t.name_hash(texinfo), counter);
            entry.set_memory(handle);
          } else if (n >= cur) {
            // 0x140122E62: whole -> in place.
            const gpu::mips::ReplacementScope replacing;
            const u64 hash = t.name_hash(texinfo);
            const u64 handle = hand_out(t, Kind::InPlace, texinfo, klass, klass.first(w), klass.size(), hash);
            entry.set_memory(handle);
          }
          // 0x14012306D (in place -> in place: the memory as it is).
          commit_levels(t, entry.texinfo(), entry);
        }
        i += 1;
        if (i == capacity) i = 0;
        if (write_at == i) break;
      }
    }
  }
  // 0x14012308B
  const i32 pages_in = get<i32>(job + 0x78);
  const i64 in_bytes = static_cast<i32>(static_cast<u32>(pages_in) << 16);
  t.pool_release(static_cast<u64>(in_bytes) - static_cast<u64>(static_cast<i64>(counter)));
  put<u64>(job + 0x58, ~u64{0});
  const uptr pending = t.g(t.m.globals.jobs_pending);
  put<uptr>(pending, get<uptr>(get<uptr>(pending)));
  put<uptr>(job, 0);
  const uptr reading = t.g(t.m.globals.jobs_reading);
  const uptr tail = t.g(t.m.globals.jobs_reading_tail);
  const uptr last = get<uptr>(reading) != 0 ? get<uptr>(tail) : reading;
  put<uptr>(last, job);
  put<uptr>(tail, job);
  const u64 seq = t.call0(t.m.calls.issued_seq);
  put<u64>(job + 0x58, seq);
  return seq;
}

// In place of `tex_mip_release_levels_q(texinfo, entry)` 0x140121C70: a job
// whose memory changed gives the old memory back (entry +8) after its
// swap-in; the slot's counters and view as the title's.
u64 release_levels(u64 texinfo_at, u64 entry_at) {
  LARP_FIRST_CALL("release_levels");
  const At t = at();
  const uptr texinfo = static_cast<uptr>(texinfo_at);
  const Entry entry{static_cast<uptr>(entry_at)};
  const u32 cur = entry.cur();
  if (cur == 0) return 0;
  const u32 w = entry.wanted();
  const Slot slot = t.slot(texinfo);
  const Class klass = t.klass(texinfo);
  const u32 n = klass.n();
  if (n >= cur) {
    // 0x140121D40: the old whole range.
    slot.set_requested(w);
    slot.pending_add(-1);
    if (slot.pending() == 0) {
      slot.set_resident(entry.wanted());
      const u32 first = slot.shown(klass);
      if (klass.late_view()) {
        // 0x140121E9A
        t.set_min_mip(slot.texture(), first);
      } else {
        // 0x140121E82
        t.slot_set_min_mip(texinfo, first);
      }
    }
    const u32 size = t.round_size(klass.page_bytes(klass.first(entry.cur())));
    // 0x140121EE7: `xmem_mip_free_gpu_only`; 0x140121F02 the count.
    if (const std::optional<u32> bytes = given_back(entry.memory(), size); bytes && *bytes != 0)
      t.pool_release(*bytes);
  } else if (n >= w) {
    // 0x140121CD4: the old in-place memory (in place -> whole).
    slot.set_requested(w);
    slot.pending_add(-1);
    if (slot.pending() == 0) {
      slot.set_resident(entry.wanted());
      // 0x140121DF5
      t.slot_set_min_mip(texinfo, slot.shown(klass));
    }
    const u32 first = klass.first(entry.cur());
    const u32 bytes =
        (((static_cast<u32>(klass.offset(first)) + static_cast<u32>(klass.pages(first))) << 12) + 0xFFFF) & 0x3FFF'0000;
    // 0x140121E56, 0x140121E62: the unmap and the address space's free.
    release_in_place(entry.memory());
    // 0x140121E73
    t.pool_release(bytes);
  }
  return 0;
}

// In place of `tex_mip_release_ready_q(class key, levels, old memory)`
// 0x144FD2620: whether the old memory of a releasing job has no read still
// to land (the title asked whether its pages were I/O-pinned).
u64 release_ready(u64 key, u64 levels, u64 old) {
  LARP_FIRST_CALL("release_ready");
  const At t = at();
  const u32 cur = static_cast<u32>(levels & 7);
  if (cur == 0) return 1;
  const Class klass{t.g(t.m.globals.classes) + 56 * (static_cast<usize>(key) & 0xFFF)};
  const u32 n = klass.n();
  if (n < cur && static_cast<u64>(n) < (levels >> 61)) return 1;
  // 0x144FD2697
  if (!layer().is_handle(old)) {
    warn(Warn::NotHandle, "a releasing job's old memory is no handle ({:#x})", old);
    return 1;
  }
  return layer().reads_pending(old) ? 0 : 1;
}

// In place of `tex_mip_drop_ready_q(texinfo, levels)` 0x144FD26E0: whether
// the slot texture's handle has no read still to land (the title asked
// whether the dropped levels' pages were I/O-pinned).
u64 drop_ready(u64 texinfo_at, u64 levels) {
  LARP_FIRST_CALL("drop_ready");
  const At t = at();
  const uptr texinfo = static_cast<uptr>(texinfo_at);
  const u32 cur = static_cast<u32>(levels & 7), w = static_cast<u32>(levels >> 61);
  if (cur == 0 && w == 0) return 1;
  const Class klass = t.klass(texinfo);
  if (klass.n() < cur) {
    // 0x144FD2783
    if (klass.slices() == 0) return 1;
  } else if (w != 0) {
    // 0x144FD272C
    return 1;
  }
  // 0x144FD2818, 0x144FD2762
  const u64 handle = memory_of(t.slot(texinfo).texture());
  if (!layer().is_handle(handle)) {
    warn(Warn::NotHandle, "a dropping texture's memory is no handle ({:#x})", handle);
    return 1;
  }
  return layer().reads_pending(handle) ? 0 : 1;
}

// The body of `tex_mip_swap_in_levels`.
void swap_levels(const At& t, uptr texinfo, Entry entry) {
  const Slot slot = t.slot(texinfo);
  const u64 texture = slot.texture();
  if (texture == 0) return;
  const u32 cur = entry.cur(), w = entry.wanted();
  const Class klass = t.klass(texinfo);
  const u32 n = klass.n();
  if (cur != 0 && (n >= cur || n >= w)) {
    const u64 old = memory_of(texture);
    u32 pitch;
    if (n >= cur) {
      // 0x1443C4C78
      const u32 bytes = n >= w ? klass.page_bytes(klass.first(w)) : klass.size() - static_cast<u32>(klass.base());
      pitch = bytes >> 10;
    } else {
      // 0x1443C4C9C
      pitch = 4 * static_cast<u32>(klass.pages(klass.first(w)));
    }
    set_memory_of(texture, entry.memory());
    // The title's texture: the word +0xC and the dword +8.
    const uptr tex = static_cast<uptr>(texture);
    put<u16>(tex + 0xC, static_cast<u16>((get<u16>(tex + 0xC) & 0xF000) | 0x400));
    put<u32>(tex + 8, pitch);
    entry.set_memory(old);
    slot.pending_add(1);
  } else {
    // 0x1443C4C52: the first residency, or in place -> in place.
    if (slot.pending() == 0) slot.set_resident(entry.wanted());
    entry.set_memory(0);
    slot.set_requested(entry.wanted());
  }
  // 0x1443C4D1E
  if (!klass.late_view() || entry.memory() == 0) {
    // 0x1443C4D8B
    t.set_min_mip(slot.texture(), slot.shown(klass));
  }
}

// In place of `tex_mip_swap_in_levels(texinfo, entry)` 0x1443C4BF0: the slot
// texture takes the job's levels. A whole set or a switch to a whole set:
// the texture's memory becomes the job's handle and the job keeps the old
// one for its release (the title rounded an old in-place address down to
// 64 KiB; a handle is kept as it is). The view as the title's.
u64 swap_in(u64 texinfo_at, u64 entry_at) {
  LARP_FIRST_CALL("swap_in");
  const uptr texinfo = static_cast<uptr>(texinfo_at);
  const Entry entry{static_cast<uptr>(entry_at)};
  const u32 w = entry.wanted();
  swap_levels(at(), texinfo, entry);
  if (layer().swapped && texinfo != 0) layer().swapped(texinfo, static_cast<u8>(w));
  return 0;
}

// In place of `tex_mip_slot_free_memory_q(texinfo, &slot.texture) ->
// texture` 0x14516B5D0, with `tex_mip_free_fresh_range_q`: the slot
// texture's handle released and the count given back (a small range at its
// size), the slot returned to the free list.
u64 slot_free_memory(u64 texinfo_at, u64 at_texture) {
  LARP_FIRST_CALL("slot_free_memory");
  const At t = at();
  const uptr texinfo = static_cast<uptr>(texinfo_at);
  const u64 texture = get<u64>(static_cast<uptr>(at_texture));
  if (memory_of(texture) != 0) {
    const Class klass = t.klass(texinfo);
    const u16 index = get<u16>(texinfo + 6);
    const Slot slot = t.slot(texinfo);
    const u32 requested = slot.requested();
    const bool in_place = requested != 0 ? klass.n() < requested : klass.n() == 0;
    if (in_place) {
      // 0x14516B649
      free_texture_va(texture);
    } else {
      // `tex_mip_slot_requested_bytes_q(the texinfo's first dword, slot index)`.
      const u32 bytes = static_cast<u32>(t.call2(t.m.calls.requested_bytes, get<u32>(texinfo), index));
      const u32 size = t.round_size(bytes);
      // 0x14516B682: `tex_mip_free_fresh_range_q`, of the slot's texture.
      const u64 owner = slot.texture();
      const std::optional<u32> given = given_back(memory_of(owner), size);
      set_memory_of(owner, 0);
      // 0x14516B69D
      if (given && *given != 0) t.pool_release(*given);
    }
  }
  // `tex_mip_slot_push_free_q(texinfo)`.
  put<u64>(static_cast<uptr>(at_texture), 0);
  t.call1(t.m.calls.push_free, texinfo);
  return texture;
}

// A texture's address: its resource object's GPU address (vt+0x58), or its
// memory field; a handle as it is. The title converted an address in its CPU
// window to the GPU window; the two are published at one base.
u64 texture_address(uptr texture) {
  const uptr resource = get<uptr>(texture + 0x20);
  if (resource != 0) {
    const auto address = reinterpret_cast<u64 (*)(uptr)>(get<uptr>(get<uptr>(resource) + 0x58));
    return address(resource);
  }
  return get<u64>(texture + 0x18);
}

// In place of `tex_get_gpu_address(texture) -> address` 0x144ECC8F0. Its
// callers left are not mip textures' (the copies, `tex_release`,
// `tex_take_storage_or_release_deferred_q` with a resource object, the
// aliased targets): a mip handle here is said. A loaded handle is asked for
// by the title's promotion of a dictionary texture (which makes a resource
// object at it) and is given as it is.
u64 gpu_address(u64 texture) {
  LARP_FIRST_CALL("gpu_address");
  const u64 address = texture_address(static_cast<uptr>(texture));
  if (layer().is_handle(address) && !layer().is_loaded(address))
    warn(Warn::AddressOfHandle, "tex_get_gpu_address asked of texture {:#x}, whose memory is a handle ({:#x})", texture,
         address);
  return address;
}

// The placed view of `texture` into `slot`: device method 0x230 through
// `desc_create_placed_srv`, or, for a texture whose address
// (texture_address: its resource object's, else its memory field) is a
// handle, with a resource object or without one, the layer's view of the
// handle, then the title's publication of the slot's record. No view call
// carries a handle to the device.
u64 placed_view(const At& t, uptr texture, const Block<56>& resource, const Block<64>& view, u64 slot) {
  if (layer().is_handle(texture_address(texture))) {
    // The two blocks live through the call; the slot is the view's, then
    // `desc_publish_record(slot, 0)`.
    layer().view(reinterpret_cast<const u32*>(resource.b), reinterpret_cast<const u32*>(view.b), slot);
    return t.call2(t.m.calls.publish_record, slot, 0);
  }
  // `desc_create_placed_srv(resource desc, view desc, slot)`.
  return t.call3(t.m.calls.create_placed_srv, resource.at(), view.at(), slot);
}

// The view description's 16 dwords of device method 0x230 for `srv`, at the
// texture's address: `sub_144ECC890`, then the address (dwords 10/11) and
// dword 15 (-4 for description flag 0x40 of byte +0x45, else 3).
Block<64> view_words(const At& t, uptr texture, const Block<40>& srv) {
  Block<64> view;
  // `sub_144ECC890(out, srv)`; the blocks live through the call.
  t.call2(t.m.calls.view_desc, view.at(), srv.at());
  view.set_u64(0x28, texture_address(texture));
  const u8 flags = get<u8>(texture + 0x45);
  view.set_u32(0x3C, (flags & 0x40) != 0 ? 0xFFFF'FFFC : 3);
  return view;
}

// In place of `desc_write_texture_srv(view, texture, params) -> bool`
// 0x14501F530: the title's choice of view kind, format and range; the placed
// view at a handle is the layer's.
u64 write_view(u64 view_at, u64 texture, u64 params) {
  LARP_FIRST_CALL("write_view");
  const At t = at();
  const uptr view = static_cast<uptr>(view_at), tex = static_cast<uptr>(texture), p = static_cast<uptr>(params);
  u64 slot = 0;
  // `desc_view_pool_alloc_thunk(&slot)`; the title's view.
  t.call1(t.m.calls.view_alloc, reinterpret_cast<u64>(&slot));
  put<u64>(view + 0x18, slot);
  // The title's texture and view parameters, alive for the call.
  const auto pb = [&](usize o) { return get<u8>(p + o); };
  const auto tb = [&](usize o) { return get<u8>(tex + o); };
  const auto p32 = [&](usize o) { return get<u32>(p + o); };
  const auto p64 = [&](usize o) { return get<u64>(p + o); };
  Block<40> srv;
  const u32 texture_format = tb(0x3F);
  u32 format = pb(0x1A) != 0 ? u32{pb(0x1A)} : texture_format;
  const u32 mapping = p32(0);
  srv.set_u32(8, mapping == 2 ? 0x1688 : ((mapping & 0xFFFF'EFFF) ^ 0x1924));
  const u32 c = pb(0x18);
  // 0x14501F5AD: the format's plane by params+0x18.
  switch (texture_format) {
    case 0x37:
      if (c != 1) return 0;
      format = 0x38;
      break;
    case 0x76:
      if (static_cast<u8>(c - 1) > 1) return 0;
      format = 0x77 + (c == 2 ? 1u : 0u);
      break;
    case 0x14:
      if (static_cast<u8>(c - 1) > 1) return 0;
      format = 0x15 + (c == 2 ? 1u : 0u);
      break;
    case 0x28:
      if (c != 1) return 0;
      format = 0x29;
      break;
    default:
      if (c != 0 && !(c == 1 && texture_format == 0x38)) return 0;
      break;
  }
  srv.set_u32(0, format);
  const f32 f14 = static_cast<f32>(p32(0x14));
  const u16 array = get<u16>(tex + 0x3C);
  const u8 dim = tb(0x3E), msaa = tb(0x41);
  const i8 flags13 = get<i8>(tex + 0x45);
  // 0x14501F5F5: the view kind, by params+0x19 or by the texture.
  u32 kind;
  switch (pb(0x19)) {
    case 0:
      if (dim == 1 && msaa != 0) {
        kind = (array > 1 || flags13 < 0) ? 7 : 6;
      } else if (dim == 1) {
        kind = (array > 1 || flags13 < 0) ? 5 : 4;
      } else if (dim == 0) {
        kind = (array > 1 || flags13 < 0) ? 3 : 2;
      } else if (dim == 2) {
        kind = (array > 6 || flags13 < 0) ? 10 : 9;
      } else if (dim == 3) {
        kind = 8;
      } else {
        return 0;
      }
      break;
    case 1:
    case 12: return 0;
    case 2: kind = 2; break;
    case 3: kind = 3; break;
    case 4: kind = 4; break;
    case 5: kind = 6; break;
    case 6: kind = 5; break;
    case 7: kind = 7; break;
    case 8: kind = 9; break;
    case 9: kind = 10; break;
    case 10:
    case 11: kind = 8; break;
    default: kind = 0; break;
  }
  switch (kind) {
    case 4:
      // 0x14501F630
      srv.set_u32(4, 4);
      srv.set_f32(0x1C, f14);
      srv.set_u64(0x10, p64(4));
      srv.set_u32(0x18, (format == 0x16 || format == 0x78) ? 1 : 0);
      break;
    case 2:
    case 9:
    case 8:
      // 0x14501F72F, 0x14501F780, 0x14501F7EF
      srv.set_u32(4, kind);
      srv.set_u64(0x10, p64(4));
      srv.set_f32(0x18, f14);
      break;
    case 5:
      // 0x14501F7C0
      srv.set_u32(4, 5);
      srv.copy16(0x10, p + 4);
      srv.set_f32(0x24, f14);
      break;
    case 10:
      // 0x14501F851
      srv.set_u32(4, 10);
      srv.set_u64(0x10, p64(4));
      srv.set_u32(0x18, p32(0xC) * 6);
      srv.set_u32(0x1C, p32(0x10));
      srv.set_f32(0x20, f14);
      break;
    case 3:
      // 0x14501F8D5
      srv.set_u32(4, 3);
      srv.copy16(0x10, p + 4);
      srv.set_f32(0x20, f14);
      break;
    case 6:
      // 0x14501F8AB
      srv.set_u32(4, 6);
      srv.set_u32(0x10, 0);
      break;
    case 7:
      // 0x14501F8EA
      srv.set_u32(4, 7);
      srv.set_u64(0x10, p64(0xC));
      break;
    default: break;
  }
  // 0x14501F664: the alias format's view.
  const u32 alias = pb(0x1B) == 1 ? u32{tb(0x4B)} : 0;
  if (alias != 0) {
    srv.set_u32(0, alias);
  } else if (t.tracked(tex)) {
    // 0x14501F753: `desc_create_srv(resource, srv, slot)`.
    t.call3(t.m.calls.create_srv, get<u64>(tex + 0x20), srv.at(), slot);
    return 1;
  }
  // 0x14501F686
  const Block<64> words = view_words(t, tex, srv);
  Block<56> resource;
  if (alias != 0) {
    // 0x14501F7FC: the resource object's own description (vt+0x50), the
    // alias format, the render-target and unordered-access flags cleared.
    // The texture's resource object, which the title's path takes as there.
    const uptr object = get<uptr>(tex + 0x20);
    if (layer().is_handle(get<u64>(tex + 0x18)))
      warn(Warn::ViewOfHandle, "an alias-format view of texture {:#x}, whose memory is a handle", tex);
    const auto describe = reinterpret_cast<u64 (*)(uptr, uptr)>(get<uptr>(get<uptr>(object) + 0x50));
    describe(object, resource.at());
    resource.set_u32(0x20, alias);
    resource.b[0x30] &= 0xFA;
  } else {
    // The title's texture: its bind flags (+0xE).
    t.d3d_desc(resource, tex + 0x38, get<u16>(tex + 0xE));
  }
  // 0x14501F6FE
  placed_view(t, tex, resource, words, slot);
  return 1;
}

// In place of `desc_rewrite_texture_srv_mip_range(view, first level, mode)`
// 0x144ECC510: the view of the texture's levels from `first` on (15: its
// coarsest only). For a texture whose memory is a handle the cube view keeps
// the full description and names its first level, as every other kind,
// where the title shifted the description to start at the level (a range
// laid out coarsest first, cut at its address).
u64 rewrite_view(u64 view_at, u64 first_level, u64 mode_in) {
  LARP_FIRST_CALL("rewrite_view");
  const At t = at();
  const uptr view = static_cast<uptr>(view_at);
  // The title's view and its texture.
  const uptr tex = get<uptr>(view + 8);
  const u64 slot = get<u64>(view + 0x18);
  const auto tb = [&](usize o) { return get<u8>(tex + o); };
  const u32 format = tb(0x3F);
  const u32 levels = tb(0x42);
  u32 first = static_cast<u32>(first_level);
  if (first == 15) {
    // 0x144ECC66C
    first = levels - 1;
  }
  Block<40> srv;
  srv.set_u32(0, format);
  const u32 mode = static_cast<u32>(mode_in);
  srv.set_u32(8, mode == 2 ? 0x1688 : ((mode & 0xFFFF'EFFF) ^ 0x1924));
  const u16 array = get<u16>(tex + 0x3C);
  const u8 dim = tb(0x3E), flags12 = tb(0x44);
  const i8 flags13 = get<i8>(tex + 0x45);
  bool shifted = false;
  if ((dim < 2 && array >= 2) || (dim == 2 && array >= 7) || flags13 < 0) {
    // 0x144ECC758
    srv.set_u32(4, 5);
    srv.set_u32(0x10, first);
    srv.set_u32(0x14, levels - first);
    srv.set_u32(0x18, 0);
    srv.set_u32(0x1C, dim == 3 ? 1 : u32{array});
    srv.set_u32(0x20, format == 0x16 ? 1 : 0);
    srv.set_u32(0x24, 0);
  } else if (dim == 2) {
    // 0x144ECC67F
    srv.set_u32(4, 9);
    srv.set_u32(0x10, first);
    srv.set_u32(0x14, levels - first);
    srv.set_u32(0x18, 0);
    const bool handle = get<uptr>(tex + 0x20) == 0 && layer().is_handle(get<u64>(tex + 0x18));
    shifted = (flags12 & 0x10) == 0 && !t.tracked(tex) && first != levels - 1 && !handle;
  } else if (dim == 3 && array >= 2) {
    // 0x144ECC79C
    srv.set_u32(4, 8);
    srv.set_u32(0x10, first);
    srv.set_u32(0x14, levels - first);
    srv.set_u32(0x18, 0);
  } else {
    // 0x144ECC5B0
    srv.set_u32(4, 4);
    srv.set_u32(0x10, first);
    srv.set_u32(0x14, levels - first);
    srv.set_u32(0x18, format == 0x16 ? 1 : 0);
    srv.set_u32(0x1C, 0);
  }
  if (!shifted && t.tracked(tex)) {
    // 0x144ECC7D5: the texture's resource object; the block lives through it.
    return t.call3(t.m.calls.create_srv, get<u64>(tex + 0x20), srv.at(), slot);
  }
  if (shifted) {
    // 0x144ECC6C6: the view from level 0 of a description that starts at `first`.
    srv.set_u32(0x10, 0);
  }
  const Block<64> words = view_words(t, tex, srv);
  Block<56> resource;
  // The title's texture: its bind flags (+0xE).
  t.d3d_desc(resource, tex + 0x38, get<u16>(tex + 0xE));
  if (shifted) {
    const u32 shift = first & 0x3F;
    resource.set_u64(0x10, resource.get64(0x10) >> shift);
    resource.set_u32(0x18, resource.get32(0x18) >> (first & 0x1F));
    resource.set_u16(0x1E, static_cast<u16>(resource.get16(0x1E) - static_cast<u16>(first)));
  }
  // 0x144ECC658
  return placed_view(t, tex, resource, words, slot);
}

// Calls of the reader that found no plain image of its texture yet.
std::atomic<u64> g_no_image{0};

// The calling thread's static TLS block exists: as the title tests it (byte
// +8 of the block) before it uses a readback item, and makes it.
void tls_ready(const At& t) {
  // The TEB's pointer to the calling thread's TLS array, and the title's
  // slot in it by the title's `TlsIndex`.
  const uptr array = static_cast<uptr>(__readgsqword(0x58));
  const uptr block = get<uptr>(array + 8 * static_cast<usize>(get<u32>(t.g(t.m.globals.tls_index))));
  if (get<u8>(block + 8) == 0) t.call0(t.m.calls.tls_init);
}

// The reader's item freed (its copy destination +0x50, then the item) and
// the done flag set: 0x140123876.
void finish_readback(const At& t, uptr item) {
  const auto& g = t.m.globals;
  tls_ready(t);
  t.call1(t.m.calls.item_free_dest, item);
  t.call1(t.m.calls.item_free, item);
  put<u64>(t.g(g.readback_item), 0);
  put<u8>(t.g(g.readback_done), 1);
}

// In place of `tex_hashed_texture_readback_once_q()` 0x140123730: the one
// mip texture the title's CPU reads, read once into the title's table of
// 16-byte texels. The title copied the texture's memory to the readback
// item's buffer on the card and read it three frames later; the layer keeps
// a plain image of the texture's finest level when it detiles it, and the
// item is pointed at that image in its plain-image mode (+0x4A), which the
// title's own texel reader reads in rows. While the layer has no image the
// reader returns and the title calls it again (counted).
u64 readback_once() {
  LARP_FIRST_CALL("readback_once");
  const At t = at();
  const auto& g = t.m.globals;
  if (get<u8>(t.g(g.readback_done)) != 0) return 0;
  const u64 dictionary = get<u32>(t.g(g.readback_dict));
  // 0x14012389D
  if (static_cast<u8>(t.call1(t.m.calls.dict_ready, dictionary)) == 0) return 0;
  const u64 texture = t.call2(t.m.calls.texture_by_hash, dictionary, g.readback_hash);
  put<u64>(t.g(g.readback_texture), texture);
  if (texture == 0) {
    // (Not there before its first residency: the title asks again.)
    return 0;
  }
  const u64 handle = memory_of(texture);
  if (!layer().is_handle(handle)) {
    warn(Warn::Reader, "the CPU reader's texture's memory is no handle ({:#x})", handle);
    return 0;
  }
  {
    bool handed;
    {
      std::lock_guard lock(kept().mu);
      handed = kept().cpu_read.contains(handle);
    }
    if (!handed) warn(Warn::Reader, "the CPU reader's texture's handle {:#x} was not handed out for it", handle);
  }
  Bytes image;
  if (!layer().cpu_image(handle, &image)) {
    if (g_no_image.fetch_add(1, std::memory_order_relaxed) == 0)
      say(Level::Debug, "mips: the CPU reader's texture has no plain image yet; it is asked again at the next call");
    return 0;
  }
  // 0x1401238D4
  const uptr item = static_cast<uptr>(t.call1(t.m.calls.readback_item, texture));
  put<u64>(t.g(g.readback_item), item);
  if (item == 0) return 0;
  tls_ready(t);
  const u32 width = get<u16>(item + 8), height = get<u16>(item + 0xA);
  const u32 depth = get<u8>(item + 0xE) == 3 ? std::max<u32>(get<u16>(item + 0xC), 1) : 1;
  const u8 format = get<u8>(item + 0xF);
  const bool blocks = block_format(format);
  // The image as the item's plain-image mode reads it: rows (of 4x4 blocks
  // for a block-compressed format) at a pitch, slices at a pitch.
  struct Shape {
    u32 row, rows;
    u64 pitch, slice;
  };
  std::optional<Shape> layout;
  if (blocks) {
    const u32 block = (2 * static_cast<u32>(t.call1(t.m.calls.bits_per_element, format))) & 0x1FFF'FFFE;
    const u32 wide = ((width + 3) & ~3u) >> 2, high = ((height + 3) & ~3u) >> 2;
    const u32 row = block * wide;
    layout = Shape{row, high, row, static_cast<u64>(row) * high};
  } else {
    const uptr object = get<uptr>(item + 0x38);
    if (object != 0 && get<uptr>(get<uptr>(object) + 24) == t.f(t.m.calls.linear_offset)) {
      const u32 row = get<u32>(object + 48) * width;
      layout = Shape{row, height, get<u32>(object + 32), get<u32>(object + 36)};
    }
  }
  const bool fits = image.width == width && image.height == height && image.depth == depth;
  if (!layout || !fits) {
    warn(Warn::ReaderImage,
         "the CPU reader's image ({}x{}x{}) does not fit its item ({}x{}x{}, format {}), or the item's layout is not "
         "the title's plain one: its table is left empty",
         image.width, image.height, image.depth, width, height, depth, format);
    finish_readback(t, item);
    return 0;
  }
  const u32 row = layout->row, rows = layout->rows;
  const u64 pitch = layout->pitch, slice = layout->slice;
  if (image.row_bytes != row || image.rows != rows || pitch < row)
    warn(Warn::ReaderImage,
         "the CPU reader's image has rows of {} bytes, {} a slice; its item reads {}, {} at a pitch of {}",
         image.row_bytes, image.rows, row, rows, pitch);
  const u64 copy = std::min(image.row_bytes, row);
  const u64 length = slice * (depth - 1) + pitch * (std::max<u32>(rows, 1) - 1) + row;
  std::vector<u8> plain(static_cast<usize>(length));
  for (u64 z = 0; z < depth; ++z) {
    for (u64 y = 0; y < std::min(rows, image.rows); ++y) {
      const u64 from = (z * image.rows + y) * image.row_bytes;
      const u64 to = slice * z + pitch * y;
      if (from + copy <= image.len) std::memcpy(plain.data() + to, image.at + from, static_cast<usize>(copy));
    }
  }
  put<u64>(item + 0x18, reinterpret_cast<u64>(plain.data()));
  put<u8>(item + 0x4A, 1);
  // 0x1401237C5: byte +0x121A4 of the context at +0x12A8 of the thread's
  // block of the title's := 1, as the title writes it before its reads.
  put<u8>(get<uptr>(title_tls_block() + 0x12A8) + 0x121A4, 1);
  // 0x1401237E6: every texel through the item's reader (vt+0).
  const auto texel =
      reinterpret_cast<u64 (*)(uptr, uptr, u64, u64, u64, u64, u64, u64, u64)>(get<uptr>(get<uptr>(item)));
  const uptr table = t.g(g.readback_table);
  Block<16> out;
  i32 row_start = 0;
  for (u32 x = 0; x < width; ++x) {
    for (u32 y = 0; y < height; ++y) {
      texel(item, out.at(), x, y, 0, 0, 0, 2, 0);
      const i64 index = static_cast<i32>(static_cast<u32>(row_start) + y);
      std::memcpy(reinterpret_cast<void*>(static_cast<uptr>(static_cast<i64>(table) + 16 * index)), out.b, 16);
    }
    row_start = static_cast<i32>(static_cast<u32>(row_start) + height);
  }
  finish_readback(t, item);
  say(Level::Debug, "mips: the CPU reader's texture read ({}x{}) after {} calls with no image", width, height,
      g_no_image.load(std::memory_order_relaxed));
  return 0;
}

// In place of `tex_init_loaded_q(texture, &map) -> texture` 0x140325090: a
// loaded texture's place, the title's lines in the title's order; where the
// title passed the texture's memory to `tex_create_d3d_resource`, a loaded
// handle for the description as it then stands, with the bytes at that
// memory (whole there: a resource's chunks are read before its place). What
// `tex_create_d3d_resource` does with the handle is the title's own; once it
// has returned the layer is told whether the memory field names the handle
// (a handle nothing names is released there by the layer).
u64 init_loaded(u64 texture, u64 map) {
  LARP_FIRST_CALL("init_loaded");
  const At t = at();
  const auto& c = t.m.calls;
  const uptr tex = static_cast<uptr>(texture);
  // 0x14032509B: the resource base fixes +0x18, +0x28 and +0x30.
  t.call2(c.place_base, texture, map);
  // 0x1403250AB
  put<uptr>(tex, t.g(t.m.globals.loaded_vtable));
  const u16 bind = get<u16>(tex + 0xE);
  // 0x1403250B4
  if (static_cast<u8>(t.call1(c.needs_state_track, bind)) != 0) {
    // 0x1403250D5: slices 1 for a volume, else the array size.
    const u32 slices = get<u8>(tex + 0x3E) != 3 ? u32{get<u16>(tex + 0x3C)} : 1;
    // 0x1403250D9
    t.call4(c.alloc_state_track, texture, get<u8>(tex + 0x42), slices, bind);
  }
  // 0x1403250EB: count * stride, the texture's bytes.
  const u32 size = (static_cast<u32>(get<u16>(tex + 0xC)) & 0xFFF) * get<u32>(tex + 8);
  const auto plain = [&] { return static_cast<u32>(t.call1(c.plain_size, tex + 0x38)); };
  // 0x1403250F6: the level count cut, one at a time and not below 1, while
  // the bytes are under the description's.
  if (size < plain()) {
    u8 levels = static_cast<u8>(get<u8>(tex + 0x42) - 1);
    for (;;) {
      put<u8>(tex + 0x42, levels);
      if (levels < 2) break;
      const u32 bytes = plain();
      levels = static_cast<u8>(levels - 1);
      if (size >= bytes) break;
    }
  }
  // 0x140325118
  const u64 memory = get<u64>(tex + 0x18);
  std::optional<u64> handle;
  if (memory == 0 || layer().is_handle(memory)) {
    warn(Warn::LoadedMemory, "loaded texture {:#x} placed with memory {:#x}: no handle is handed out for it", tex,
         memory);
  } else {
    Block<56> desc;
    t.d3d_desc(desc, tex + 0x38, bind);
    Loaded loaded;
    loaded.texture = tex;
    loaded.desc = desc.words14();
    loaded.memory = static_cast<uptr>(memory);
    loaded.size = size;
    const auto [rows, words] = detail::row_dimensions(get<u16>(tex + 0x38));
    loaded.row_prefix_len = static_cast<usize>(rows) * words * 4;
    handle = layer().hand_out_loaded(loaded);
  }
  // placement {0, 0, memory, count * stride}, dword +32 and byte +36 0.
  Block<48> placement;
  placement.set_u64(0x10, handle.value_or(memory));
  placement.set_u64(0x18, size);
  // 0x140325141
  const bool created = static_cast<u8>(t.call4(c.create_resource, texture, placement.at(), 0, 0)) != 0;
  if (handle) layer().field_names(*handle, get<u64>(tex + 0x18) == *handle);
  if (!created) unreached(0x1'4032'522D, "tex_create_d3d_resource failed for a loaded texture");
  // 0x140325152
  t.call1(c.view_init, get<u64>(tex + 0x28));
  const uptr srv = get<uptr>(tex + 0x28);
  // 0x14032515B: the view's kind by dimension.
  const u16 array = get<u16>(tex + 0x3C);
  const i8 flags13 = get<i8>(tex + 0x45);
  const bool single = array <= 1 && flags13 >= 0;
  u8 dimension, kind;
  switch (get<u8>(tex + 0x3E)) {
    case 0:  // 0x1403251EF
      dimension = 0, kind = single ? 0x20 : 0x30;
      break;
    case 1:
      if (get<u8>(tex + 0x41) != 0) {  // 0x140325244
        dimension = 1, kind = single ? 0x50 : 0x70;
      } else {  // 0x140325179
        dimension = 1, kind = single ? 0x40 : 0x60;
      }
      break;
    case 2:  // 0x14032520D
      dimension = 2, kind = (array <= 6 && flags13 >= 0) ? 0x80 : 0x90;
      break;
    case 3:  // 0x14032523B
      dimension = 3, kind = 0xA0;
      break;
    default:  // 0x140325262
      dimension = 4, kind = 0x10;
      break;
  }
  // 0x140325199
  put<uptr>(srv + 8, tex);
  put<u8>(srv + 0x10, static_cast<u8>(kind | dimension));
  put<u32>(srv + 0x12, ~u32{0});
  put<u16>(srv + 0x16, static_cast<u16>(0xFFFF));
  // 0x1403251B8: the parameters: +0 the texture's word +0x4C, +4 every level
  // and slice (the title's 16 bytes), +0x14 0.
  Block<32> params;
  params.copy16(4, t.g(t.m.globals.view_params_all));
  params.set_u64(0x14, 0);
  params.set_u32(0, get<u16>(tex + 0x4C));
  Block<16> packed;
  // 0x1403251CB
  t.call3(c.view_params_clamp, texture, packed.at(), params.at());
  // 0x1403251DA: the view writer, replaced above.
  if (static_cast<u8>(write_view(srv, texture, params.at())) == 0)
    unreached(0x1'4032'5233, "desc_write_texture_srv failed for a loaded texture");
  return texture;
}

// The colour ramp's plain images, by handle, from the first sample of a
// texture to its release; and the start of a loaded texture's memory as the
// title placed it, by handle, for rows_from_memory: from the first object
// that reads the texture to the texture's release. Shared, so a release
// leaves a reader its bytes.
struct LoadedKept {
  std::shared_mutex ramp_mu;
  std::unordered_map<u64, std::vector<u8>> ramp_images;
  std::shared_mutex rows_mu;
  std::unordered_map<u64, std::shared_ptr<const std::vector<u8>>> rows_memory;
  // The plain images given to the views, kept for the process's life (as the
  // title keeps the address it put in a view; a fill after the title's
  // teardown cleared a view adds one).
  std::mutex views_mu;
  std::vector<std::vector<u8>> view_images;
};
LoadedKept& loaded_kept() {
  static auto* const k = new LoadedKept();
  return *k;
}

// In place of `tex_release(texture)` 0x144FB0460, for every texture: its
// resource object and owned memory given up now, the title's lines; and the
// layer told that the memory field no longer names a loaded handle (+0x18 is
// left as the title leaves it).
u64 release(u64 texture) {
  LARP_FIRST_CALL("release");
  const At t = at();
  const auto& c = t.m.calls;
  const uptr tex = static_cast<uptr>(texture);
  const u64 memory = get<u64>(tex + 0x18);
  // 0x144FB0465
  if ((get<u8>(tex + 0x44) & 0x40) != 0 && memory != 0)
    unreached(0x1'44FB'0508, "tex_release of a texture with description flag 0x40 and memory");
  // 0x144FB0479: the parts {+0 the object, +8 the owned memory's address,
  // +0x10 dword +0x14, +0x14 mem & 3, +0x15 mem & 0x40}.
  Block<32> parts;
  parts.set_u64(0, get<u64>(tex + 0x20));
  u16 flags = get<u16>(tex + 0x10);
  u64 address = 0;
  if ((flags & 4) != 0) {
    // 0x144FB04D2
    address = gpu_address(texture);
    flags = get<u16>(tex + 0x10);
  }
  parts.set_u64(8, address);
  parts.set_u32(0x10, get<u32>(tex + 0x14));
  parts.b[0x14] = static_cast<u8>(flags & 3);
  parts.b[0x15] = static_cast<u8>((flags >> 6) & 1);
  if ((get<u8>(tex + 0xE) & 0x40) != 0) {
    // 0x144FB04DD: a depth texture. Not owned: its attribute of kind 2
    // decides (0xFF at +0x11, or none: a private reservation).
    bool is_private = (flags & 4) != 0;
    if (!is_private) {
      // 0x144FB050E
      u64 node = get<u64>(tex + 0x30);
      is_private = true;
      while (node != 0) {
        const u64 word = get<u64>(static_cast<uptr>(node));
        if ((word & 7) == 2) {
          is_private = get<u8>(static_cast<uptr>(node) + 0x11) == 0xFF;
          break;
        }
        node = word & ~u64{7};
      }
    }
    // 0x144FB04E2
    if (is_private && (get<u8>(tex + 0x45) & 4) != 0) {
      // 0x144FB04F0, 0x144FB0500: VirtualFree(address, 0, MEM_RELEASE)
      // through the title's import.
      const u64 where = t.call2(c.cpu_address_of, memory, get<u64>(tex + 0x20));
      const auto free_fn = reinterpret_cast<i32 (*)(u64, u64, u32)>(get<uptr>(t.g(t.m.globals.virtual_free)));
      free_fn(where, 0, 0x8000);
    }
  }
  // 0x144FB04BC
  t.call1(c.release_parts, parts.at());
  put<u64>(tex + 0x20, 0);
  if (layer().is_loaded(memory)) {
    layer().field_names(memory, false);
    LoadedKept& k = loaded_kept();
    {
      std::unique_lock lock(k.ramp_mu);
      k.ramp_images.erase(memory);
    }
    {
      std::unique_lock lock(k.rows_mu);
      k.rows_memory.erase(memory);
    }
  }
  return 0;
}

// The texture's loaded handle: its address (texture_address) when that is one.
std::optional<u64> loaded_handle(uptr texture) {
  if (texture == 0) return std::nullopt;
  const u64 address = texture_address(texture);
  return layer().is_loaded(address) ? std::optional<u64>(address) : std::nullopt;
}

// The layer's layout objects live for the process: one asked to be destroyed
// is left as it is.
PlainLayout* layout_destroy(PlainLayout* layout, u32) { return layout; }

u32 layout_bytes_per_element(const PlainLayout* layout) { return layout->bytes_per_element; }

// The offset of element (x, y, z) in the plain image: blocks for a block
// format, as the views' readers pass them (x >> 2, y >> 2). z is +28 when
// that is set, as the title's own takes it.
u64 layout_texel_offset(const PlainLayout* l, u32 x, u32 y, u32 z, u32) {
  const u32 zz = l->slice_index != 0 ? l->slice_index : z;
  return static_cast<u64>(x) * l->element + static_cast<u64>(y) * l->row + static_cast<u64>(zz) * l->slice;
}

u32 layout_linear_offset(const PlainLayout* l, u32 x, u32 y, u32 z) {
  return l->bytes_per_element * x + l->row * y + l->slice * z;
}

// Rows in or out: the image and the plain image are laid out alike. The
// title's caller passes images of the plain size.
u8 layout_copy(const PlainLayout* layout, u8* to, const u8* from) {
  const usize bytes = static_cast<usize>(layout->slice) * layout->depth;
  if (to != from && bytes != 0) std::memcpy(to, from, bytes);
  return 1;
}

u64 layout_slice_size(const PlainLayout* layout) { return layout->slice_size; }

u32 layout_plain_size(const PlainLayout* layout) { return layout->slice * layout->depth; }

constexpr LayoutVtable kLayoutVtable = {
    .destroy = &layout_destroy,
    .bytes_per_element = &layout_bytes_per_element,
    .texel_offset = &layout_texel_offset,
    .linear_offset = &layout_linear_offset,
    .tile_copy = &layout_copy,
    .detile_copy = &layout_copy,
    .slice_size = &layout_slice_size,
    .plain_size = &layout_plain_size,
};

// A layout object of the layer's for a plain image, from a description block
// of the kind the title's layout maker takes: +0 the texture's description
// (+0 width, +2 height, +4 depth or array, +6 dimension, +7 format, +0xA
// levels), +16 the level, +20 the slice (+24 the bind and +28 the kind,
// which a plain image does not need). Its measures are the title's for the
// level's plain image (the title's own row, slice, extent and depth
// functions), so an image laid out by them is what the title's detile would
// have written. The object lives for the process; its address is never 0.
// For a reader that makes its own layout object and reads a plain image of a
// loaded texture's level (level_image) through it. `block` is readable for
// 24 bytes, the description the title's.
PlainLayout* plain_layout(uptr block) {
  const At t = at();
  const auto& c = t.m.calls;
  const u8 format = get<u8>(block + 7);
  const u32 level = get<u32>(block + 16);
  const u32 slice_index = get<u32>(block + 20);
  const u32 shift = block_format(format) ? 2 : 0;
  const u32 bits = static_cast<u32>(t.call1(c.bits_per_element, format));
  // 0x140979D0C, 0x140979D22, 0x140979D34, 0x140979D4B
  const u32 row = static_cast<u32>(t.call3(c.row_pitch, get<u16>(block), format, level)) << shift;
  const u32 slice = static_cast<u32>(t.call2(c.slice_pitch, block, level));
  const u32 rows = static_cast<u32>(t.call3(c.level_extent, get<u16>(block + 2), format, level)) >> shift;
  const u32 depth = static_cast<u32>(t.call3(c.level_depth, get<u16>(block + 4), get<u8>(block + 6), level));
  auto* const layout = new PlainLayout{};
  layout->vtable = &kLayoutVtable;
  layout->computer = 0;
  layout->tiled_row = row;
  layout->level = level;
  layout->subresource = level + slice_index * static_cast<u32>(get<u8>(block + 0xA));
  layout->slice_index = 0;
  layout->row = row;
  layout->slice = slice;
  layout->rows = rows;
  layout->depth = depth;
  layout->bytes_per_element = bits >> 3;
  layout->pad = 0;
  layout->size = static_cast<u64>(slice) * depth;
  layout->slice_size = slice;
  layout->element = shift != 0 ? ((2 * bits) & 0x1FFF'FFFE) : (bits >> 3);
  return layout;
}

// A view's layout object and texels for a loaded texture: the level the
// title's layout names (+20; the title makes them all for level 0), the
// layer's layout of the texture's own description at that level, and the
// level's plain image laid out by it.
std::pair<uptr, u64> loaded_view(uptr texture, u64 handle, uptr title_layout, u64 function) {
  u32 level = 0;
  if (title_layout != 0) {
    level = get<u32>(title_layout + 20);
  } else {
    warn(Warn::ViewLayout, "the view filled at {:#x} has no layout of the title's: level 0 is read", function);
  }
  // The description block as the title makes one: 14 bytes of the
  // description, the CPU kind, level, slice 0, the bind.
  Block<32> block;
  std::memcpy(block.b, reinterpret_cast<const void*>(texture + 0x38), 14);
  block.b[14] = static_cast<u8>(get<u16>(texture + 0x10) & 3);
  block.set_u32(16, level);
  block.set_u32(24, get<u16>(texture + 0xE));
  const PlainLayout* const l = plain_layout(block.at());
  const u32 title_row = title_layout != 0 ? get<u32>(title_layout + 32) : l->row;
  const u32 title_rows = title_layout != 0 ? get<u32>(title_layout + 40) : l->rows;
  if (title_row != l->row || title_rows != l->rows)
    warn(Warn::ViewLayout,
         "the view filled at {:#x}: the title's layout is for rows of {} bytes, {} rows; its texture's level {} has "
         "{}, {}",
         function, title_row, title_rows, level, l->row, l->rows);
  Bytes image;
  if (!layer().level_image(handle, level, &image))
    unreached(function, "a CPU sampler view's texture has no plain image (the layer's premise line says why)");
  std::vector<u8> plain(static_cast<usize>(l->size));
  detail::lay_out(image, Measures{l->row, l->slice, l->rows, l->depth}, plain.data(), plain.size(),
                  "a CPU sampler view");
  const u64 texels = reinterpret_cast<u64>(plain.data());
  {
    LoadedKept& k = loaded_kept();
    std::lock_guard lock(k.views_mu);
    k.view_images.push_back(std::move(plain));
  }
  return {reinterpret_cast<uptr>(l), texels};
}

// The fill of view `index` (the table's `fills`), the title's lines: once
// (the view's address 0 until then), the texture found as the fill finds it,
// then the layout (+24), the size (+16) and the texels' address (+8, last).
// A texture whose address is a loaded handle gets a plain image of the level
// the title's layout names and a layout object of the layer's for it;
// another (the title's fallback textures) the title's layout and its
// memory's address.
void fill(usize index) {
  LARP_FIRST_CALL("fill");
  using game::mips::ViewLayout;
  using game::mips::ViewTexture;
  const At t = at();
  const game::mips::ViewFill& f = t.m.fills[index];
  const uptr view = t.g(f.view);
  const u64 function = 0x1'4000'0000 + static_cast<u64>(f.function.rva);
  if (get<u64>(view + 8) != 0) return;
  uptr texture = 0, swizzle_of = 0;
  if (f.texture.tag == ViewTexture::Tag::Global) {
    texture = get<uptr>(t.g(f.texture.rva));
    if (texture == 0) return;
    swizzle_of = texture;
  } else if (f.texture.thrice) {
    if (t.call0(f.texture.call) == 0) return;
    texture = static_cast<uptr>(t.call0(f.texture.call));
    swizzle_of = static_cast<uptr>(t.call0(f.texture.call));
    if (texture == 0) return;
  } else {
    texture = static_cast<uptr>(t.call0(f.texture.call));
    if (texture == 0) return;
    swizzle_of = texture;
  }
  // The layout's entry: 10 more for swizzle mode 9 (+0x40).
  const usize swizzled = get<u8>(swizzle_of + 0x40) == 9 ? 1 : 0;
  const u16 width = get<u16>(texture + 0x38), height = get<u16>(texture + 0x3A);
  usize entry;
  u16 high;
  if (f.layout.tag == ViewLayout::Tag::Fixed) {
    entry = f.layout.entry, high = height;
  } else if (height == f.layout.height) {
    entry = f.layout.at, high = f.layout.height;
  } else {
    entry = f.layout.otherwise, high = height;
  }
  const uptr title_layout = get<uptr>(t.g(t.m.globals.view_layouts) + 8 * (entry + 10 * swizzled));
  const u64 size = (static_cast<u64>(high) << 32) | width;
  uptr layout;
  u64 texels;
  if (const std::optional<u64> handle = loaded_handle(texture)) {
    std::tie(layout, texels) = loaded_view(texture, *handle, title_layout, function);
  } else {
    layout = title_layout;
    texels = t.call2(t.m.calls.cpu_address_of, get<u64>(texture + 0x18), get<u64>(texture + 0x20));
  }
  put<uptr>(view + 24, layout);
  put<u64>(view + 16, size);
  put<u64>(view + 8, texels);
}

template <usize N>
u64 fill_n() {
  fill(N);
  return 0;
}

// The fills in the table's order, and the title's names for them.
struct NamedFill {
  const char* name;
  u64 (*hook)();
};
constexpr NamedFill kFills[8] = {
    {"tex_cpu_view_fill_rgba8_256x128_q", &fill_n<0>},
    {"tex_cpu_view_fill_heightmap_bc7_q", &fill_n<1>},
    {"tex_cpu_view_fill_watersystemheightmap_q", &fill_n<2>},
    {"tex_cpu_view_fill_efc05bbf_q", &fill_n<3>},
    {"tex_cpu_view_fill_9eaefcc6_q", &fill_n<4>},
    {"tex_cpu_view_fill_98d5b7cd_q", &fill_n<5>},
    {"tex_cpu_view_fill_f8abfe2d_q", &fill_n<6>},
    {"tex_cpu_view_fill_230beef4_q", &fill_n<7>},
};

// The format the colour ramp reads (it leaves any other alone,
// 0x14077A770): four bytes a texel.
constexpr u64 kRampFormat = 0x1C;

// At the call of `tex_cpu_address_of_q(memory, resource)` in
// `tex_colour_ramp_sample_cpu_q` (0x14077A75D), every sample: the address
// the ramp adds its layout's offsets to. For a loaded handle, level 0's
// plain image at the title's row pitch for the format the ramp reads, kept
// until the texture's release; 0 (the ramp skips the sample, 0x14077A76A)
// when the layer has none. The ramp's layout objects are all ramp_layout's,
// kept by the texture's size, so a texture with no handle, read at its
// memory through one of them, is said.
u64 ramp_address(u64 memory, u64 resource) {
  LARP_FIRST_CALL("ramp_address");
  const At t = at();
  u64 handle = memory;
  if (resource != 0) {
    // The title's resource object; its address method (vt+0x58).
    const auto address =
        reinterpret_cast<u64 (*)(u64)>(get<uptr>(get<uptr>(static_cast<uptr>(resource)) + 0x58));
    handle = address(resource);
  }
  if (!layer().is_loaded(handle)) {
    warn(Warn::RampTexture,
         "the colour ramp's texture (memory {:#x}, resource {:#x}) has no loaded handle: read at its memory through a "
         "plain layout",
         memory, resource);
    // `tex_cpu_address_of_q(memory, resource)`.
    return t.call2(t.m.calls.cpu_address_of, memory, resource);
  }
  LoadedKept& k = loaded_kept();
  {
    std::shared_lock lock(k.ramp_mu);
    if (const auto it = k.ramp_images.find(handle); it != k.ramp_images.end())
      return reinterpret_cast<u64>(it->second.data());
  }
  Bytes image;
  if (!layer().level_image(handle, 0, &image)) {
    warn(Warn::RampTexture, "the colour ramp's texture at handle {:#x} has no plain image: not sampled", handle);
    return 0;
  }
  // `tex_level_row_pitch_q(width, format, level)`.
  const u32 row = static_cast<u32>(t.call3(t.m.calls.row_pitch, image.width, kRampFormat, 0));
  const Measures m{.row = row, .slice = row * image.rows, .rows = image.rows, .depth = 1};
  std::vector<u8> plain(m.slice);
  detail::lay_out(image, m, plain.data(), plain.size(), "the colour ramp");
  std::unique_lock lock(k.ramp_mu);
  const auto [it, fresh] = k.ramp_images.try_emplace(handle, std::move(plain));
  return reinterpret_cast<u64>(it->second.data());
}

// At the call of `tex_xg_layout_create_q(description block)` in
// `tex_colour_ramp_sample_cpu_q` (0x14077A876), once per texture size: a
// layout object for a plain image.
u64 ramp_layout(u64 block) {
  LARP_FIRST_CALL("ramp_layout");
  return reinterpret_cast<u64>(plain_layout(static_cast<uptr>(block)));
}

// The value that ends a row before its length (0x14404D959).
constexpr u32 kRowEnd = 0xFFFF'BBFF;

// The original row bytes while the texture has never shown a resource
// object (the layer kept them at the hand-out); otherwise the layer's
// rebuilding of the memory's start, kept by handle. A texture the layer can
// give neither for is said by the layer and the title is stopped here.
std::shared_ptr<const std::vector<u8>> rows_memory(u64 handle, usize len) {
  if (layer().placed_row_prefix != nullptr) {
    Bytes prefix;
    if (layer().placed_row_prefix(handle, len, &prefix))
      return std::make_shared<const std::vector<u8>>(prefix.at, prefix.at + prefix.len);
  }
  LoadedKept& k = loaded_kept();
  {
    std::shared_lock lock(k.rows_mu);
    if (const auto it = k.rows_memory.find(handle); it != k.rows_memory.end() && it->second->size() >= len)
      return it->second;
  }
  Bytes bytes;
  if (!layer().memory_start(handle, len, &bytes))
    unreached(0x1'4404'D956, "the rows' loaded texture has no memory the layer can rebuild");
  auto shared = std::make_shared<const std::vector<u8>>(bytes.at, bytes.at + bytes.len);
  std::unique_lock lock(k.rows_mu);
  k.rows_memory[handle] = shared;
  return shared;
}

// In place of `tex_rows_u32_read_from_memory_q(object)` 0x14404D770: the
// rows of dwords an archetype extension object keeps ({+0x20 capacity, +0x24
// count, +0x28 rows of {count, count, values}}), read once per object from
// the first texture of its archetype's drawable that has memory and a view
// of its own. The title reads them at the address in the texture's memory
// field (+0x18), linearly, with no layout object: `width >> (8 - (width &
// 7))` rows of `0x100 >> (width & 7)` dwords, each up to the first kRowEnd.
// A loaded texture's field holds a handle, whose placed bytes rows_memory
// supplies; any other texture is read where its memory is, as the title does. (A tracked
// texture's field is 0 on the console too, and the title passes over it.)
void rows_from_memory(u64 object) {
  LARP_FIRST_CALL("rows_from_memory");
  const At t = at();
  const auto& c = t.m.calls;
  const uptr o = static_cast<uptr>(object);
  // 0x14404D78E
  const u64 archetype = get<u64>(o + 8);
  if (archetype == 0) return;
  const uptr drawable = static_cast<uptr>(t.call1(c.archetype_drawable, archetype));
  if (drawable == 0) return;
  // 0x14404D7B1: the drawable's textures, a list ended by 0.
  uptr list = static_cast<uptr>(get<u64>(get<uptr>(drawable + 0x10) + 0x30) & ~u64{7});
  // 0x14404D7BD: the rows the object has go.
  {
    const usize had = get<u32>(o + 0x24);
    const uptr rows_at = get<uptr>(o + 0x28);
    for (usize i = 0; i < had; ++i) {
      const uptr e = rows_at + 16 * i;
      put<u32>(e + 4, 0);
      const u64 values = get<u64>(e + 8);
      if (values != 0) t.call1(c.free, values);
      put<u32>(e, 0);
      put<u64>(e + 8, 0);
    }
    put<u32>(o + 0x24, 0);
  }
  if (list == 0) return;
  // 0x14404D81C: the first texture with a view other than the default
  // texture's, memory, and a width that gives a row.
  const u64 default_view = get<u64>(t.g(t.m.globals.default_view));
  uptr tex = 0;
  u32 rows = 0;
  u32 row_len = 0;
  for (;;) {
    tex = get<uptr>(list);
    if (tex == 0) return;
    list += 8;
    if (get<u64>(tex + 0x28) != default_view && get<u64>(tex + 0x18) != 0) {
      std::tie(rows, row_len) = detail::row_dimensions(get<u16>(tex + 0x38));
      if (rows != 0) break;
    }
  }
  // 0x14404D87B
  if (get<u32>(o + 0x20) < rows) {
    // 0x14404D89A: room for the rows.
    const u64 room = t.call2(c.alloc_aligned, 8, static_cast<u64>(rows << 4));
    if (get<u32>(o + 0x24) != 0) unreached(0x1'4404'DA28, "the object has rows after they were cleared");
    const u64 old = get<u64>(o + 0x28);
    if (old != 0) t.call1(c.free, old);
    put<u64>(o + 0x28, room);
    put<u32>(o + 0x20, rows);
  }
  // 0x14404D8ED
  const uptr rows_at = get<uptr>(o + 0x28);
  if (rows_at == 0) unreached(0x1'4404'D8FF, "no memory for the object's rows");
  std::memset(reinterpret_cast<void*>(rows_at), 0, 16 * static_cast<usize>(rows));
  put<u32>(o + 0x24, rows);
  // The bytes the rows are read from: a loaded texture's from the layer, by
  // its handle.
  const u64 memory = get<u64>(tex + 0x18);
  std::shared_ptr<const std::vector<u8>> placed;
  if (layer().is_loaded(memory)) {
    placed = rows_memory(memory, 4 * static_cast<usize>(rows) * static_cast<usize>(row_len));
  } else if (layer().is_handle(memory)) {
    unreached(0x1'4404'D956, "the rows' texture is a mip texture, whose memory is a handle");
  }
  std::vector<u32> values;
  values.reserve(row_len);
  for (u32 row = 0; row < rows; ++row) {
    // 0x14404D934: the row's place, by the texture's fields again.
    const usize where = static_cast<usize>(static_cast<u64>((0x100u >> (get<u8>(tex + 0x38) & 7)) * row) << 2);
    values.clear();
    for (usize i = 0; i < row_len; ++i) {
      u32 value;
      if (placed) {
        if (where + 4 * i + 4 > placed->size())
          unreached(0x1'4404'D956, "a row read past the end of its loaded texture's memory");
        std::memcpy(&value, placed->data() + where + 4 * i, 4);
      } else {
        value = get<u32>(get<uptr>(tex + 0x18) + where + 4 * i);
      }
      if (value == kRowEnd) break;
      values.push_back(value);
    }
    // 0x14404D975
    const u32 count = static_cast<u32>(values.size());
    u64 kept_at = 0;
    if (count != 0) {
      // 0x14404D97D
      kept_at = t.call2(c.alloc_aligned, 4, static_cast<u64>(count) << 2);
      if (kept_at == 0) unreached(0x1'4404'DA0A, "no memory for a row's values");
      std::memcpy(reinterpret_cast<void*>(static_cast<uptr>(kept_at)), values.data(), 4 * static_cast<usize>(count));
    }
    // 0x14404D9B4
    const uptr e = get<uptr>(o + 0x28) + 16 * static_cast<usize>(row);
    put<u32>(e + 4, 0);
    const u64 old = get<u64>(e + 8);
    if (old != 0) t.call1(c.free, old);
    put<u32>(e, count);
    put<u32>(e + 4, count);
    put<u64>(e + 8, kept_at);
  }
}

// `gctx_texture_readback_sync_level_q(texture, level, copy out) -> item`:
// the item made, the card's work submitted and waited for.
uptr readback_item(const At& t, u64 texture, u32 level, bool copy_out) {
  return static_cast<uptr>(t.call3(t.m.calls.readback_sync_level, texture, level, copy_out ? 1 : 0));
}

// What the title's copy out (0x1456E1930, 0x140979D80) leaves in `item`,
// with the layer's plain image of the item's level (+0x40) of loaded
// `handle` in place of the title's detile of the texture's memory: the image
// in the title's allocation laid out by the item's layout object (its row
// and slice pitches, as the title's detile writes them), +0x18 the image,
// +0x24 its size, +0x4A (plain image) and +0x49 (copied out: the item frees
// the image with itself) set. `site` names the reader. `item` is a readback
// item the title made for the texture of `handle`.
void give_image(const At& t, uptr item, u64 handle, u64 site) {
  const auto& c = t.m.calls;
  if (get<u64>(item + 0x50) != 0)
    warn(Warn::LoadedCopy, "readback item {:#x} of loaded handle {:#x} has a GPU copy destination", item, handle);
  const uptr layout = get<uptr>(item + 0x38);
  if (layout == 0 || get<uptr>(layout) != t.g(t.m.globals.layout_vtable))
    unreached(site, "a loaded texture's readback item has no layout object of the title's");
  // 0x1456E1941: the plain image's size, layout vt+56.
  const auto plain_size = reinterpret_cast<u32 (*)(uptr)>(get<uptr>(get<uptr>(layout) + 56));
  const u32 size = plain_size(layout);
  put<u32>(item + 0x24, size);
  // 0x1456E195A
  const uptr to = static_cast<uptr>(t.call1(c.new16, size));
  if (to == 0) unreached(site, "xmem_new16 gave no memory for a readback item's image");
  // 0x140979D80: in place of the layout's detile (vt+40), the layer's image
  // of the level.
  const u32 level = get<u32>(item + 0x40);
  Bytes image;
  if (!layer().level_image(handle, level, &image))
    unreached(site, "a wind readback's texture has no plain image (the layer's premise line says why)");
  const Measures measures{.row = get<u32>(layout + 32),
                          .slice = get<u32>(layout + 36),
                          .rows = get<u32>(layout + 40),
                          .depth = get<u32>(layout + 44)};
  detail::lay_out(image, measures, reinterpret_cast<u8*>(to), size, "a wind readback item");
  // 0x140979DB7
  t.call1(c.item_free_source, item);
  put<u64>(item + 0x18, to);
  u32 bytes = get<u32>(item + 0x24);
  if (bytes == 0) {
    // 0x140979DE0
    bytes = static_cast<u32>(t.call1(c.plain_size, item + 8));
  }
  put<u32>(item + 0x24, bytes);
  put<u8>(item + 0x4A, 1);
  // 0x1456E1966
  put<u8>(item + 0x49, 1);
}

// In place of `tex_bc_readback_sync_level0_q(texture) -> cache`
// 0x1456E1990: the wind's block cache over level 0 of a block-format
// texture. A loaded texture's item is made with no copy out and given the
// layer's image of level 0 (give_image); another's as the title makes it,
// copied out.
u64 bc_level0(u64 texture) {
  LARP_FIRST_CALL("bc_level0");
  const At t = at();
  const uptr tex = static_cast<uptr>(texture);
  // 0x1456E199E
  const uptr cache = static_cast<uptr>(t.call1(t.m.calls.new16, 0x4508));
  const std::optional<u64> handle = loaded_handle(tex);
  // 0x1456E19AE
  const uptr item = readback_item(t, texture, 0, !handle.has_value());
  if (handle && item != 0) give_image(t, item, *handle, 0x1'456E'19AE);
  put<u64>(cache, item);
  // 0x1456E19B6
  if (!block_format(get<u8>(tex + 0x3F)))
    unreached(0x1'456E'1A3C, "the wind's level 0 readback of a texture of no block format");
  // 0x1456E19DE: the tags, then the locks.
  std::memset(reinterpret_cast<void*>(cache + 0x4008), 0xFF, 0x400);
  std::memset(reinterpret_cast<void*>(cache + 0x4408), 0, 0x100);
  return cache;
}

// In place of `tex_wind_entry_level_readbacks_create_q(entry)` 0x1409782F0:
// an entry's level caches (every level for entry +0xB9 == 1, else level 0),
// each with its readback item. A loaded texture's items are made with no
// copy out and given the layer's image of their level (give_image), where
// the title's read the texture's memory in place; another's as the title
// makes them. The title's entry, its array {+0xD8 capacity, +0xDC count,
// +0xE0 items} and texture.
u64 wind_levels(u64 entry) {
  LARP_FIRST_CALL("wind_levels");
  const At t = at();
  const auto& c = t.m.calls;
  const uptr e = static_cast<uptr>(entry);
  const u64 texture = get<u64>(e + 0xD0);
  if (texture == 0 || get<u32>(e + 0xDC) != 0) return texture;
  // 0x14097831C
  u32 levels = 1;
  if (get<u8>(e + 0xB9) == 1) {
    // 0x1409783FB
    levels = get<u8>(static_cast<uptr>(texture) + 0x42);
    if (levels == 0) {
      put<u32>(e + 0xDC, 0);
      return texture;
    }
  }
  // 0x140978331
  u32 count = 0;
  if (get<u32>(e + 0xD8) < levels) {
    // 0x140978342
    t.call2(c.array_reserve, e + 0xD8, levels);
    count = get<u32>(e + 0xDC);
  }
  if (count != levels) {
    // 0x140978371
    const uptr items = get<uptr>(e + 0xE0);
    std::memset(reinterpret_cast<void*>(items + 8 * static_cast<usize>(count)), 0,
                8 * static_cast<usize>(levels - count));
  }
  put<u32>(e + 0xDC, levels);
  const std::optional<u64> handle = loaded_handle(static_cast<uptr>(texture));
  for (u32 level = 0; level < levels; ++level) {
    // 0x140978391
    const uptr cache = static_cast<uptr>(t.call1(c.new16, 0x1010));
    if (cache != 0) {
      // 0x1409783AA
      const uptr item = readback_item(t, get<u64>(e + 0xD0), level, false);
      if (handle && item != 0) give_image(t, item, *handle, 0x1'4097'83AA);
      // 0x1409783B1: 256 tags {-1, 0xDEADBEEFDEADBEEF, 0}.
      for (usize i = 0; i < 0x1000; i += 16) {
        put<u32>(cache + i, ~u32{0});
        put<u16>(cache + i + 12, u16{0});
        put<u64>(cache + i + 4, 0xDEAD'BEEF'DEAD'BEEF);
      }
      put<u64>(cache + 0x1008, item);
      put<u32>(cache + 0x1000, 0x100);
    }
    // 0x1409783E9
    put<uptr>(get<uptr>(e + 0xE0) + 8 * static_cast<usize>(level), cache);
  }
  return get<u64>(e + 0xE0);
}

}  // namespace

uptr title_tls_block() noexcept {
  // The TEB's pointer to the calling thread's TLS array; it has a slot for
  // every TLS index of the process.
  const uptr array = static_cast<uptr>(__readgsqword(0x58));
  const usize index = tls::title_tls_index().value_or(0);
  return get<uptr>(array + index * 8);
}

namespace detail {

void lay_out(const Bytes& image, Measures m, u8* to, usize len, std::string_view what) {
  const usize slice = static_cast<usize>(image.row_bytes) * image.rows;
  const usize slices = slice != 0 ? image.len / slice : 0;
  if (image.row_bytes != m.row || image.rows != m.rows || slices < m.depth)
    warn(Warn::LoadedImage,
         "{}: the level's image has rows of {} bytes, {} a slice, {} slices; its layout {} bytes, {} rows, {} slices",
         what, image.row_bytes, image.rows, slices, m.row, m.rows, m.depth);
  const usize copy = std::min(image.row_bytes, m.row);
  for (usize z = 0; z < std::min<usize>(m.depth, slices); ++z) {
    for (usize y = 0; y < std::min(m.rows, image.rows); ++y) {
      const usize from = z * slice + y * image.row_bytes;
      const usize where = z * static_cast<usize>(m.slice) + y * static_cast<usize>(m.row);
      if (where + copy <= len && from + copy <= image.len) std::memcpy(to + where, image.at + from, copy);
    }
  }
}

const LayoutVtable& layout_vtable() noexcept { return kLayoutVtable; }

void set_for_test(const Mips* table, uptr base, const Layer* l) noexcept {
  g_m = table;
  g_base = base;
  g_layer = l;
}

std::vector<u8> rows_memory_for_test(u64 handle, usize len) { return *rows_memory(handle, len); }

Replacements replacements() noexcept {
  return {.residency_update = &residency_update,
          .release_levels = &release_levels,
          .release_ready = &release_ready,
          .drop_ready = &drop_ready,
          .swap_in = &swap_in,
          .slot_free_memory = &slot_free_memory,
          .gpu_address = &gpu_address};
}

}  // namespace detail

std::expected<void, std::string> install(std::string_view blake3_hex, uptr base, const Layer* l) {
  static constexpr std::string_view kOnly =
      "the layer serves mip levels only under handles, through their replacements";
  const Mips* const m = game::mips::mips(blake3_hex);
  if (!m)
    return std::unexpected(
        std::format("no table of mip streaming's functions for this build (mips): {}", kOnly));
  if (!l)
    return std::unexpected(std::string(
        "this build's GPU layer hands out no mip handles (mips): mip streaming's replacements need them"));
  struct Replacement {
    const char* name;
    const Function* function;
    uptr hook;
  };
  std::vector<Replacement> replacements = {
      {"tex_mip_residency_update_q", &m->residency_update, reinterpret_cast<uptr>(&residency_update)},
      {"tex_mip_release_levels_q", &m->release_levels, reinterpret_cast<uptr>(&release_levels)},
      {"tex_mip_release_ready_q", &m->release_ready, reinterpret_cast<uptr>(&release_ready)},
      {"tex_mip_drop_ready_q", &m->drop_ready, reinterpret_cast<uptr>(&drop_ready)},
      {"tex_mip_swap_in_levels", &m->swap_in, reinterpret_cast<uptr>(&swap_in)},
      {"tex_mip_slot_free_memory_q", &m->slot_free_memory, reinterpret_cast<uptr>(&slot_free_memory)},
      {"tex_get_gpu_address", &m->gpu_address, reinterpret_cast<uptr>(&gpu_address)},
      {"desc_write_texture_srv", &m->write_view, reinterpret_cast<uptr>(&write_view)},
      {"desc_rewrite_texture_srv_mip_range", &m->rewrite_view, reinterpret_cast<uptr>(&rewrite_view)},
      {"tex_hashed_texture_readback_once_q", &m->readback_once, reinterpret_cast<uptr>(&readback_once)},
      {"tex_init_loaded_q", &m->init_loaded, reinterpret_cast<uptr>(&init_loaded)},
      {"tex_release", &m->release, reinterpret_cast<uptr>(&release)},
      {"tex_bc_readback_sync_level0_q", &m->bc_level0, reinterpret_cast<uptr>(&bc_level0)},
      {"tex_wind_entry_level_readbacks_create_q", &m->wind_levels, reinterpret_cast<uptr>(&wind_levels)},
      {"tex_rows_u32_read_from_memory_q", &m->rows_from_memory, reinterpret_cast<uptr>(&rows_from_memory)},
  };
  for (usize i = 0; i < 8; ++i)
    replacements.push_back({kFills[i].name, &m->fills[i].function, reinterpret_cast<uptr>(kFills[i].hook)});
  // The image is mapped at `base`; each entry's bytes are read.
  for (const Replacement& r : replacements) {
    const Function& f = *r.function;
    if (std::memcmp(reinterpret_cast<const void*>(base + f.rva), f.entry.data(), f.entry.size()) != 0)
      return std::unexpected(
          std::format("{} at title+{:#x} is not the code the table names (mips): {}", r.name, f.rva, kOnly));
  }
  struct CallHook {
    const char* name;
    const game::mips::CallSite* site;
    uptr hook;
  };
  const CallHook sites[2] = {
      {"tex_cpu_address_of_q", &m->ramp_address, reinterpret_cast<uptr>(&ramp_address)},
      {"tex_xg_layout_create_q", &m->ramp_layout, reinterpret_cast<uptr>(&ramp_layout)},
  };
  for (const CallHook& s : sites) {
    if (std::memcmp(reinterpret_cast<const void*>(base + s.site->rva), s.site->bytes.data(), 5) != 0)
      return std::unexpected(
          std::format("the colour ramp's call of {} at title+{:#x} is not the code the table names (mips): {}", s.name,
                      s.site->rva, kOnly));
  }
  g_m = m;
  g_base = base;
  g_layer = l;
  for (const CallHook& s : sites) {
    // A direct call of this exact image, compared above; the hook has the
    // called function's signature; no title code runs yet.
    if (const detour::Res<> r = detour::call_site(base + s.site->rva, s.site->bytes, s.hook); !r) {
      say(Level::Error, "the colour ramp's call of {} at title+{:#x} not changed after it was compared: {}", s.name,
          s.site->rva, detour_text(r.error()));
      log_flush();
      std::abort();
    }
    say(Level::Debug, "hook: the colour ramp's call of {} at title+{:#x} calls the layer (mips)", s.name, s.site->rva);
  }
  for (const Replacement& r : replacements) {
    // The table is for this exact image (its hash), mapped at `base`, its
    // entries compared above, and no title code runs yet.
    if (const detour::Res<> res = detour::replace(base + r.function->rva, r.function->entry, r.hook); !res) {
      // With some replaced and not all, a handle would reach title code that
      // takes it for an address.
      say(Level::Error,
          "{} at title+{:#x} not replaced after its entry was compared: {}; mip streaming would be half replaced",
          r.name, r.function->rva, detour_text(res.error()));
      log_flush();
      std::abort();
    }
    say(Level::Debug, "hook: {} at title+{:#x} replaced (mips)", r.name, r.function->rva);
  }
  return {};
}

}  // namespace larp::app::mips
