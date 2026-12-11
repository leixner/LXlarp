// Buffer objects of the write-combined and coherent heaps that the CPU writes
// and the GPU only reads, "uploaded" (port of larp-gpu bufobj.rs at 06c7b857).
//
// The class, decided at the title's creation of a buffer (`decide`): the
// creation allocated the object's memory, all of it lies in the
// write-combined heap or in a reservation labelled GPU coherent
// (`gpu/regions.h`), it has no GPU-write bind and no "the CPU reads this"
// mark. A creation on borrowed memory starting in one of the two heaps is a
// candidate by the same rule and two more: the API made no resource for it
// inside the creation, and no registered buffer or object holds a byte of it.
//
// What is done with it (by shadow, the lists and the write-combined heap's
// hooks, not here): the object is registered once; its host copy is made at
// its first use, in the card's memory, and title memory's bytes go up to it
// ahead of the next submission; the whole object goes up again at each close
// of a write lock on it. Nothing asks the write watch, refreshes, snapshots,
// compares or writes back for it. A table's entry of its copy is asked at a
// list's first take of it and again after any write lock on an object opens
// (`opened`).
//
// Leaving the class (`Leave`): a read lock on it, shader writes a list
// declares on its copy, a copy of the title's into it, a write of the layer's
// into its title memory. The object is mirrored from then on.
//
// This is the registry: the objects by start, with the live bounds of each
// heap behind a sequence count so that an ask outside them (the graphics
// heap, the alias pool, the gap between the heaps) takes no lock, and the
// counts since the start.
//
// Not ported: what only the Rust's `diagnostics` feature builds (`seen`,
// `rings`, the miss count, the open-lock count, the check of title bytes and
// `report`).
#pragma once

#include <array>
#include <atomic>
#include <expected>
#include <map>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <span>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::bufobj {

// The heap an object of the class lies in.
enum class Heap : u8 { WcHeap = 0, Coherent = 1 };

// Why a candidate (a creation that allocated its memory, or one on borrowed
// memory in the two heaps) is not in the class.
enum class Out : u8 {
  GpuWrite = 0,        // a GPU-write bind (0x80, 0x104, 0x108)
  Readback = 1,        // marked "the CPU reads this" (a readback ring)
  Elsewhere = 2,       // memory outside the two heaps, or partly outside
  Over = 3,            // borrowed memory another registered buffer or object holds
  Api = 4,             // borrowed memory the API made a resource for inside the creation
  ReadbackObject = 5,  // a readback object: the GPU's from its creation
};

// Why an object left the class.
enum class Leave : u8 {
  ReadLock = 1,      // a read lock on it (the CPU reads GPU output there)
  ShaderWrites = 2,  // a list declares shader writes to its copy
  CopyDest = 3,      // a copy of the title's names it as the destination, or a bottom-of-pipe write lands in it
  LayerWrite = 4,    // a write of the layer's into its title memory
};

// A buffer object of the class (or one that left it).
class Object {
 public:
  // A new object over `[start, start + len)` of `heap`, with the creator's
  // bind and mem_flags; `by_api`: the API's creation inside the title's call
  // registers it; `borrowed`: its memory is the caller's.
  [[nodiscard]] static std::shared_ptr<Object> make(usize start, usize len, u16 bind, u16 mem_flags, Heap heap,
                                                    bool by_api, bool borrowed);

  // Whether it is in the class still.
  [[nodiscard]] bool in_class() const noexcept { return left_.load(std::memory_order_relaxed) == 0; }
  // Whether a write lock on it is open now.
  [[nodiscard]] bool lock_open() const noexcept { return open_.load(std::memory_order_relaxed) > 0; }
  // It leaves the class for `why` (the first reason only): counted, and the
  // staged views over it are made again at their next use, whose lookup gives
  // them its mirrored copy.
  void leave(Leave why) const;
  // Its copy is made: the first use.
  void first_use() const noexcept { used_.store(true, std::memory_order_relaxed); }

  [[nodiscard]] usize end() const noexcept { return len > ~usize{0} - start ? ~usize{0} : start + len; }
  [[nodiscard]] Heap heap() const noexcept { return heap_; }
  [[nodiscard]] bool by_api() const noexcept { return by_api_; }
  [[nodiscard]] bool borrowed() const noexcept { return borrowed_; }
  // Lock openings, closes and uploads so far.
  [[nodiscard]] u64 events() const noexcept { return events_.load(std::memory_order_relaxed); }
  // The reason it left by, none while in the class.
  [[nodiscard]] std::optional<Leave> left() const noexcept;

  const usize start;
  const usize len;

  Object(usize start_, usize len_, u16 bind, u16 mem_flags, Heap in_heap, bool api, bool lent) noexcept
      : start(start_), len(len_), bind_(bind), mem_flags_(mem_flags), heap_(in_heap), by_api_(api), borrowed_(lent) {}

 private:
  friend void lock_opened(const Object& object);
  friend bool lock_closing(const Object& object);
  friend bool lock_closing_left(const Object& object);
  friend void lock_event(const Object& object);

  u16 bind_;
  u16 mem_flags_;
  Heap heap_;
  // 0 while in the class, else the `Leave` it left by.
  mutable std::atomic<u8> left_{0};
  // Write locks open on it now.
  mutable std::atomic<u32> open_{0};
  mutable std::atomic<u64> events_{0};
  bool by_api_;
  bool borrowed_;
  mutable std::atomic<bool> used_{false};
};

using ObjectRef = std::shared_ptr<Object>;

// Whether any object was registered (asked first by the hot paths).
[[nodiscard]] bool any() noexcept;
// Another title buffer is registered over `[start, start + len)`, which an
// object of the class's entry covers (counted, must be 0; said once).
void registered_over(usize start, usize len);
// The class's rule for a creation that allocated `[start, start + len)` with
// these bind flags and mem_flags: the heap it lies in, or why it is left out.
[[nodiscard]] std::expected<Heap, Out> decide(u16 bind, u16 mem_flags, usize start, usize len);
// A candidate of the class was left out for `why` (counted).
void left_out(Out why);
// The title's creation of `object` returned true: it is in the registry from
// now on, in place of any other object over its bytes (one whose release was
// not seen: counted, must be 0), which are returned for the caller to let
// their entries go.
std::vector<ObjectRef> created(const ObjectRef& object);
// Another creation that allocated `[start, start + len)` and is not of the
// class: objects still registered over it are taken out and returned.
std::vector<ObjectRef> allocated_over(usize start, usize len);
// Whether a registered object, in the class or not, shares a byte with
// `[start, start + len)`.
[[nodiscard]] bool meets(usize start, usize len);
// The title's creation of `object` on borrowed memory returned true: it is in
// the registry from now on, unless another object holds a byte of its memory
// (false: nothing is let go, the memory has a live owner).
bool created_borrowed(const ObjectRef& object);
// A creation on borrowed memory in the two heaps was left out for `why`.
void borrowed_out(Out why);
// The release of the object at `start` (memory the buffer owned): out of the
// registry. An object on borrowed memory there stays.
ObjectRef released(usize start);
// The release of a buffer on borrowed memory at `start`: the object on
// borrowed memory there, if any, out of the registry.
ObjectRef released_borrowed(usize start);
// The object at `start`, in the class or not.
[[nodiscard]] ObjectRef at(usize start);
// The object holding `address`, in the class or not.
[[nodiscard]] ObjectRef holding(usize address);
// Whether all of `[at, at + len)` lies in one object of the class.
[[nodiscard]] bool in_one(usize at, usize len);
// The objects of the class sharing a byte with `[at, at + len)` leave it for
// `why`.
void leave_over(usize at, usize len, Leave why);
// The layer is about to write title memory `[at, at + len)`: the objects of
// the class there leave it.
void layer_writes(usize at, usize len);
// A list of the title's names `[at, at + len)` as a copy's destination, or a
// bottom-of-pipe write lands there: the objects of the class there leave it
// before the copy is recorded, so the copy finds their mirrored copies.
void destination(usize at, usize len);

// A write lock (any mode but read) was opened on `object`.
void lock_opened(const Object& object);
// Write locks opened on objects so far. Read before an object's `lock_open`:
// that shows every lock this count includes. While it stands, no lock on any
// object opened, so one open now was open since the count was read.
[[nodiscard]] u64 opened() noexcept;
// A write lock on `object` closes: whether one was seen open.
bool lock_closing(const Object& object);
// A write lock closes on `object` after it left the class: its open count is balanced (one seen open: true), not
// counted as a close unseen (upstream larp #5591).
bool lock_closing_left(const Object& object);
// What a close of a write lock did with the object's bytes: they went up to
// its copy, or there is no copy yet and its first use reads title memory.
enum class Closed : u8 { Sent, BeforeUse };
// A close of a write lock on `object` was handled.
void closed(const Object& object, Closed how);
// Why an object's bytes went up: its first use, or a write lock closed.
enum class Sent : u8 { First, Close };
// `object`'s bytes, `bytes` (read from title memory now), go up to its copy
// for `why` (counted).
void sent(const Object& object, Sent why, std::span<const u8> bytes);
// A list declared every copy in the by-address directory written, and one is
// an object's: not acted on, counted.
void directory_declared();
// An upload of `object` at a submission is an event of its bytes.
void lock_event(const Object& object);
// An object's bytes went up at the submission of a list that used it under an
// open write lock (counted).
void sent_at_submission(u64 bytes);
// An upload of an object's bytes found no upload memory (counted).
void no_upload();
// An upload arena was made, or an upload over an arena's piece got a buffer
// of its own (counted).
void upload_memory(bool arena, u64 bytes);

namespace detail {

// The counts since the start, by place.
inline constexpr usize kOuts = 6;
inline constexpr usize kLeaves = 4;
inline constexpr usize kMisses = 2;
inline constexpr usize kCreated = 0;
inline constexpr usize kCreatedBytes = kCreated + 2;
inline constexpr usize kByApi = kCreatedBytes + 2;
inline constexpr usize kAtReturn = kByApi + 1;
inline constexpr usize kOut = kAtReturn + 1;
inline constexpr usize kReleased = kOut + kOuts;
inline constexpr usize kStale = kReleased + 1;
inline constexpr usize kFirstUses = kStale + 1;
inline constexpr usize kFirstBytes = kFirstUses + 1;
inline constexpr usize kCloses = kFirstBytes + 1;
inline constexpr usize kCloseBytes = kCloses + 1;
inline constexpr usize kClosesBeforeUse = kCloseBytes + 1;
inline constexpr usize kClosesUnseen = kClosesBeforeUse + 1;
inline constexpr usize kLocks = kClosesUnseen + 1;
inline constexpr usize kLeft = kLocks + 1;
inline constexpr usize kUsesOpen = kLeft + kLeaves;
inline constexpr usize kSubmittedOpen = kUsesOpen + 1;
inline constexpr usize kMiss = kSubmittedOpen + 1;
inline constexpr usize kNoUpload = kMiss + kMisses;
inline constexpr usize kArenas = kNoUpload + 1;
inline constexpr usize kArenaBytes = kArenas + 1;
inline constexpr usize kOwnUploads = kArenaBytes + 1;
inline constexpr usize kOwnUploadBytes = kOwnUploads + 1;
inline constexpr usize kChecks = kOwnUploadBytes + 1;
inline constexpr usize kCheckBytes = kChecks + 1;
inline constexpr usize kChanged = kCheckBytes + 1;
inline constexpr usize kUnreadable = kChanged + 1;
inline constexpr usize kOverlaid = kUnreadable + 1;
inline constexpr usize kDirectory = kOverlaid + 1;
inline constexpr usize kAtSubmit = kDirectory + 1;
inline constexpr usize kAtSubmitBytes = kAtSubmit + 1;
inline constexpr usize kBorrowedIn = kAtSubmitBytes + 1;
inline constexpr usize kBorrowedInBytes = kBorrowedIn + 2;
inline constexpr usize kBorrowedOut = kBorrowedInBytes + 2;
inline constexpr usize kBorrowedReleased = kBorrowedOut + kOuts;
inline constexpr usize kCountsN = kBorrowedReleased + 1;
[[nodiscard]] std::array<u64, kCountsN> counts() noexcept;

struct HeapBounds {
  usize count = 0;
  usize min = ~usize{0};
  usize max = 0;
  friend bool operator==(const HeapBounds&, const HeapBounds&) = default;
};

using ObjectMap = std::map<usize, ObjectRef>;
// The objects of `map` sharing a byte with `[at, end)`, highest first.
[[nodiscard]] std::vector<const ObjectRef*> meeting(const ObjectMap& map, usize at, usize end);

// The objects by start (they do not overlap), with the live count and
// `[min, max)` bounds of each heap kept beside them.
struct ObjectsTable {
  ObjectMap map;
  std::array<HeapBounds, 2> heaps{};
  // The keys of a range removal or a replacement, kept for the next one.
  std::vector<usize> meeting_scratch;
  // How often a heap's `min` or `max` was looked for again (tests).
  usize boundary_rescans = 0;

  // The bounds after `removed` went from `map`: a heap's `min` or `max` is
  // looked for again only when the object at that end was removed.
  void note_removed(std::span<const ObjectRef> removed);
  // `object` in, in place of the others over its bytes (returned), and
  // whether the table changed.
  std::pair<std::vector<ObjectRef>, bool> insert_replacing(const ObjectRef& object);
  bool insert_if_disjoint(const ObjectRef& object);
  ObjectRef remove_key(usize start, bool want_borrowed);
  std::vector<ObjectRef> remove_meeting(usize start, usize end);
};

// The heaps' live bounds behind a sequence count, on a cache line of its own.
// Writers hold the table's lock; a reader that sees a publish under way gets
// nothing and takes the table.
struct alignas(64) ObjectsFast {
  std::atomic<u64> seq{0};
  std::atomic<usize> wc_count{0};
  std::atomic<usize> wc_min{~usize{0}};
  std::atomic<usize> wc_max{0};
  std::atomic<usize> coh_count{0};
  std::atomic<usize> coh_min{~usize{0}};
  std::atomic<usize> coh_max{0};

  void publish(const ObjectsTable& table) noexcept;
  [[nodiscard]] std::optional<std::array<HeapBounds, 2>> snapshot() const noexcept;
};

struct ObjectIndex {
  mutable std::shared_mutex lock;
  ObjectsTable table;
  ObjectsFast fast;

  // Whether a registered object could have the start `start`, hold the byte
  // `address`, contain all of `[at, end)`, share a byte with `[at, end)`
  // (true while a publish is under way).
  [[nodiscard]] bool may_hold_key(usize start) const noexcept;
  [[nodiscard]] bool may_hold_addr(usize address) const noexcept;
  [[nodiscard]] bool may_contain(usize at, usize end) const noexcept;
  [[nodiscard]] bool may_meet(usize at, usize end) const noexcept;

  std::vector<ObjectRef> insert_replacing(const ObjectRef& object);
  bool insert_borrowed(const ObjectRef& object);
  std::vector<ObjectRef> allocated_over(usize start, usize len);
  ObjectRef remove_key(usize start, bool want_borrowed);
  [[nodiscard]] bool meets(usize start, usize len) const;
  [[nodiscard]] ObjectRef at(usize start) const;
  [[nodiscard]] ObjectRef holding(usize address) const;
  [[nodiscard]] bool in_one(usize at, usize len) const;
  void leave_over(usize at, usize len, Leave why) const;
};

// Everything back to the start (tests).
void reset();

}  // namespace detail

}  // namespace larp::gpu::bufobj
