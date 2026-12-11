#include "larp/gpu/bufobj.h"

#include <algorithm>
#include <format>
#include <mutex>
#include <string_view>

#include "larp/core/log.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/regions.h"

namespace larp::gpu::bufobj {

namespace {

using namespace detail;

constexpr std::string_view kModule = "larp_gpu::bufobj";
constexpr auto kRelaxed = std::memory_order_relaxed;
constexpr usize kMax = ~usize{0};

// Since the start.
std::atomic<u64> g_ever[kCountsN]{};

void add(usize what, u64 n) { g_ever[what].fetch_add(n, kRelaxed); }

// The objects by start; they do not overlap.
ObjectIndex g_objects;
std::atomic<bool> g_any{false};
// Write locks opened on objects so far, counted after the object's own count
// (`opened`).
std::atomic<u64> g_opened{0};

usize saturating_end(usize from, usize len) noexcept { return len > kMax - from ? kMax : from + len; }

// The last object of `map` starting at or below `from`.
const ObjectRef* at_or_below(const ObjectMap& map, usize from) {
  auto it = map.upper_bound(from);
  if (it == map.begin()) return nullptr;
  return &std::prev(it)->second;
}

void grow(HeapBounds& h, usize start, usize end) {
  h.count += 1;
  h.min = std::min(h.min, start);
  h.max = std::max(h.max, end);
}

}  // namespace

std::shared_ptr<Object> Object::make(usize start_, usize len_, u16 bind, u16 mem_flags, Heap in_heap, bool api,
                                     bool lent) {
  return std::make_shared<Object>(start_, len_, bind, mem_flags, in_heap, api, lent);
}

void Object::leave(Leave why) const {
  u8 in = 0;
  if (!left_.compare_exchange_strong(in, static_cast<u8>(why), kRelaxed, kRelaxed)) return;
  add(kLeft + static_cast<usize>(why) - 1, 1);
  descriptor::stage::changed(start, start + len);
}

std::optional<Leave> Object::left() const noexcept {
  const u8 why = left_.load(kRelaxed);
  if (why == 0) return std::nullopt;
  return static_cast<Leave>(why);
}

namespace detail {

std::array<u64, kCountsN> counts() noexcept {
  std::array<u64, kCountsN> out{};
  for (usize i = 0; i < kCountsN; ++i) out[i] = g_ever[i].load(kRelaxed);
  return out;
}

std::vector<const ObjectRef*> meeting(const ObjectMap& map, usize from, usize end) {
  std::vector<const ObjectRef*> out;
  for (auto it = map.lower_bound(end); it != map.begin();) {
    --it;
    if (it->second->end() <= from) break;
    out.push_back(&it->second);
  }
  return out;
}

void ObjectsTable::note_removed(std::span<const ObjectRef> removed) {
  bool need_min[2] = {false, false};
  bool need_max[2] = {false, false};
  for (const ObjectRef& gone : removed) {
    const usize hi = static_cast<usize>(gone->heap());
    HeapBounds& h = heaps[hi];
    h.count -= 1;
    if (h.count == 0) {
      h = HeapBounds{};
      need_min[hi] = false;
      need_max[hi] = false;
    } else {
      if (gone->start == h.min) need_min[hi] = true;
      if (gone->end() == h.max) need_max[hi] = true;
    }
  }
  // Objects do not overlap, so starts and ends both rise in key order.
  for (const Heap heap : {Heap::WcHeap, Heap::Coherent}) {
    const usize hi = static_cast<usize>(heap);
    if (heaps[hi].count == 0) continue;
    if (need_min[hi]) {
      boundary_rescans += 1;
      heaps[hi].min = kMax;
      for (const auto& [start, o] : map) {
        if (o->heap() == heap) {
          heaps[hi].min = o->start;
          break;
        }
      }
    }
    if (need_max[hi]) {
      boundary_rescans += 1;
      heaps[hi].max = 0;
      for (auto it = map.rbegin(); it != map.rend(); ++it) {
        if (it->second->heap() == heap) {
          heaps[hi].max = it->second->end();
          break;
        }
      }
    }
  }
}

std::pair<std::vector<ObjectRef>, bool> ObjectsTable::insert_replacing(const ObjectRef& object) {
  const usize end = object->end();
  std::vector<usize> over = std::move(meeting_scratch);
  over.clear();
  for (const ObjectRef* o : meeting(map, object->start, end))
    if (*o != object) over.push_back((*o)->start);
  std::vector<ObjectRef> stale;
  for (const usize s : over) {
    if (auto node = map.extract(s)) stale.push_back(std::move(node.mapped()));
  }
  over.clear();
  meeting_scratch = std::move(over);
  if (!stale.empty()) note_removed(stale);
  bool changed = true;
  const auto [slot, fresh] = map.try_emplace(object->start, object);
  if (!fresh) {
    if (slot->second == object) {
      changed = !stale.empty();
    } else {
      const ObjectRef prev = std::move(slot->second);
      slot->second = object;
      note_removed(std::span(&prev, 1));
      grow(heaps[static_cast<usize>(object->heap())], object->start, end);
    }
  } else {
    grow(heaps[static_cast<usize>(object->heap())], object->start, end);
  }
  return {std::move(stale), changed};
}

bool ObjectsTable::insert_if_disjoint(const ObjectRef& object) {
  const usize end = object->end();
  if (!meeting(map, object->start, end).empty()) return false;
  map[object->start] = object;
  grow(heaps[static_cast<usize>(object->heap())], object->start, end);
  return true;
}

ObjectRef ObjectsTable::remove_key(usize start, bool want_borrowed) {
  const auto found = map.find(start);
  if (found == map.end() || found->second->borrowed() != want_borrowed) return nullptr;
  const ObjectRef gone = std::move(found->second);
  map.erase(found);
  note_removed(std::span(&gone, 1));
  return gone;
}

std::vector<ObjectRef> ObjectsTable::remove_meeting(usize start, usize end) {
  std::vector<usize> over = std::move(meeting_scratch);
  over.clear();
  for (const ObjectRef* o : meeting(map, start, end)) over.push_back((*o)->start);
  std::vector<ObjectRef> stale;
  for (const usize s : over) {
    if (auto node = map.extract(s)) stale.push_back(std::move(node.mapped()));
  }
  over.clear();
  meeting_scratch = std::move(over);
  if (!stale.empty()) note_removed(stale);
  return stale;
}

// The writer's order (C++ [atomics.fences], Boehm 2012 section 4): the odd
// count, a release fence so that store cannot sink past the six below, the
// six, then the even count published.
void ObjectsFast::publish(const ObjectsTable& table) noexcept {
  const u64 s = seq.load(kRelaxed);
  seq.store(s + 1, kRelaxed);
  std::atomic_thread_fence(std::memory_order_release);
  const HeapBounds& wc = table.heaps[0];
  const HeapBounds& coh = table.heaps[1];
  wc_count.store(wc.count, kRelaxed);
  wc_min.store(wc.min, kRelaxed);
  wc_max.store(wc.max, kRelaxed);
  coh_count.store(coh.count, kRelaxed);
  coh_min.store(coh.min, kRelaxed);
  coh_max.store(coh.max, kRelaxed);
  seq.store(s + 2, std::memory_order_release);
}

// The reader's: the count (nothing if odd), the six with acquire loads, an
// acquire fence, and the count again, which must be the same.
std::optional<std::array<HeapBounds, 2>> ObjectsFast::snapshot() const noexcept {
  constexpr auto kAcquire = std::memory_order_acquire;
  const u64 s1 = seq.load(kAcquire);
  if ((s1 & 1) != 0) return std::nullopt;
  const HeapBounds wc{wc_count.load(kAcquire), wc_min.load(kAcquire), wc_max.load(kAcquire)};
  const HeapBounds coh{coh_count.load(kAcquire), coh_min.load(kAcquire), coh_max.load(kAcquire)};
  std::atomic_thread_fence(kAcquire);
  if (seq.load(kAcquire) != s1) return std::nullopt;
  return std::array<HeapBounds, 2>{wc, coh};
}

bool ObjectIndex::may_hold_key(usize start) const noexcept {
  const auto snap = fast.snapshot();
  if (!snap) return true;
  const auto& [wc, coh] = *snap;
  return (wc.count > 0 && wc.min <= start && start <= wc.max) || (coh.count > 0 && coh.min <= start && start <= coh.max);
}

bool ObjectIndex::may_hold_addr(usize address) const noexcept {
  const auto snap = fast.snapshot();
  if (!snap) return true;
  const auto& [wc, coh] = *snap;
  return (wc.count > 0 && wc.min <= address && address < wc.max) ||
         (coh.count > 0 && coh.min <= address && address < coh.max);
}

bool ObjectIndex::may_contain(usize from, usize end) const noexcept {
  const auto snap = fast.snapshot();
  if (!snap) return true;
  const auto& [wc, coh] = *snap;
  return (wc.count > 0 && wc.min <= from && from < wc.max && end <= wc.max) ||
         (coh.count > 0 && coh.min <= from && from < coh.max && end <= coh.max);
}

bool ObjectIndex::may_meet(usize from, usize end) const noexcept {
  const auto snap = fast.snapshot();
  if (!snap) return true;
  const auto& [wc, coh] = *snap;
  return (wc.count > 0 && wc.min < end && from < wc.max) || (coh.count > 0 && coh.min < end && from < coh.max);
}

std::vector<ObjectRef> ObjectIndex::insert_replacing(const ObjectRef& object) {
  const std::unique_lock guard(lock);
  auto [stale, changed] = table.insert_replacing(object);
  if (changed) fast.publish(table);
  return std::move(stale);
}

bool ObjectIndex::insert_borrowed(const ObjectRef& object) {
  const std::unique_lock guard(lock);
  if (!table.insert_if_disjoint(object)) return false;
  fast.publish(table);
  return true;
}

std::vector<ObjectRef> ObjectIndex::allocated_over(usize start, usize len) {
  if (len == 0) return {};
  const usize end = saturating_end(start, len);
  if (!may_meet(start, end)) return {};
  {
    const std::shared_lock guard(lock);
    if (meeting(table.map, start, end).empty()) return {};
  }
  const std::unique_lock guard(lock);
  std::vector<ObjectRef> stale = table.remove_meeting(start, end);
  if (!stale.empty()) fast.publish(table);
  return stale;
}

ObjectRef ObjectIndex::remove_key(usize start, bool want_borrowed) {
  if (!may_hold_key(start)) return nullptr;
  {
    const std::shared_lock guard(lock);
    const auto found = table.map.find(start);
    if (found == table.map.end() || found->second->borrowed() != want_borrowed) return nullptr;
  }
  const std::unique_lock guard(lock);
  ObjectRef gone = table.remove_key(start, want_borrowed);
  if (gone) fast.publish(table);
  return gone;
}

bool ObjectIndex::meets(usize start, usize len) const {
  const usize end = saturating_end(start, std::max<usize>(len, 1));
  if (!may_meet(start, end)) return false;
  const std::shared_lock guard(lock);
  return !meeting(table.map, start, end).empty();
}

ObjectRef ObjectIndex::at(usize start) const {
  if (!may_hold_key(start)) return nullptr;
  const std::shared_lock guard(lock);
  const auto found = table.map.find(start);
  return found != table.map.end() ? found->second : nullptr;
}

ObjectRef ObjectIndex::holding(usize address) const {
  if (!may_hold_addr(address)) return nullptr;
  const std::shared_lock guard(lock);
  const ObjectRef* o = at_or_below(table.map, address);
  return o != nullptr && address < (*o)->end() ? *o : nullptr;
}

bool ObjectIndex::in_one(usize from, usize len) const {
  const usize end = saturating_end(from, std::max<usize>(len, 1));
  if (!may_contain(from, end)) return false;
  const std::shared_lock guard(lock);
  const ObjectRef* o = at_or_below(table.map, from);
  if (o == nullptr) return false;
  const usize obj_end = (*o)->end();
  return from < obj_end && (*o)->in_class() && end <= obj_end;
}

void ObjectIndex::leave_over(usize from, usize len, Leave why) const {
  if (len == 0) return;
  const usize end = saturating_end(from, len);
  if (!may_meet(from, end)) return;
  std::vector<ObjectRef> leaving;
  {
    const std::shared_lock guard(lock);
    for (const ObjectRef* o : meeting(table.map, from, end))
      if ((*o)->in_class()) leaving.push_back(*o);
  }
  // (Outside the lock: a leave tells the staged views.)
  for (const ObjectRef& o : leaving) o->leave(why);
}

void reset() {
  {
    const std::unique_lock guard(g_objects.lock);
    g_objects.table = ObjectsTable{};
    g_objects.fast.publish(g_objects.table);
  }
  g_any.store(false, std::memory_order_release);
  g_opened.store(0, std::memory_order_release);
  for (auto& v : g_ever) v.store(0, kRelaxed);
}

}  // namespace detail

bool any() noexcept { return g_any.load(kRelaxed); }

void registered_over(usize start, usize len) {
  if (g_ever[kOverlaid].fetch_add(1, kRelaxed) == 0) {
    log_text(Level::Warn, kModule,
             std::format("buffer objects: another buffer was registered over an object of the class, whose copy is not "
                         "its own (said once; counted) start={:#x} len={}",
                         start, len));
  }
}

std::expected<Heap, Out> decide(u16 bind, u16 mem_flags, usize start, usize len) {
  if ((bind & 0x80) != 0 || bind == 0x104 || bind == 0x108) return std::unexpected(Out::GpuWrite);
  if (((mem_flags >> 3) & 2) != 0) return std::unexpected(Out::Readback);
  if (regions::in_wc_heap(start, len)) return Heap::WcHeap;
  if (regions::in_coherent(start, len)) return Heap::Coherent;
  return std::unexpected(Out::Elsewhere);
}

void left_out(Out why) { add(kOut + static_cast<usize>(why), 1); }

std::vector<ObjectRef> created(const ObjectRef& object) {
  std::vector<ObjectRef> stale = g_objects.insert_replacing(object);
  g_any.store(true, std::memory_order_release);
  const usize heap = static_cast<usize>(object->heap());
  add(kCreated + heap, 1);
  add(kCreatedBytes + heap, object->len);
  add(object->by_api() ? kByApi : kAtReturn, 1);
  add(kStale, stale.size());
  return stale;
}

std::vector<ObjectRef> allocated_over(usize start, usize len) {
  std::vector<ObjectRef> stale = g_objects.allocated_over(start, len);
  if (!stale.empty()) add(kStale, stale.size());
  return stale;
}

bool meets(usize start, usize len) { return g_objects.meets(start, len); }

bool created_borrowed(const ObjectRef& object) {
  if (!g_objects.insert_borrowed(object)) return false;
  g_any.store(true, std::memory_order_release);
  const usize heap = static_cast<usize>(object->heap());
  add(kBorrowedIn + heap, 1);
  add(kBorrowedInBytes + heap, object->len);
  return true;
}

void borrowed_out(Out why) { add(kBorrowedOut + static_cast<usize>(why), 1); }

ObjectRef released(usize start) {
  ObjectRef gone = g_objects.remove_key(start, false);
  if (gone) add(kReleased, 1);
  return gone;
}

ObjectRef released_borrowed(usize start) {
  ObjectRef gone = g_objects.remove_key(start, true);
  if (gone) add(kBorrowedReleased, 1);
  return gone;
}

ObjectRef at(usize start) { return g_objects.at(start); }
ObjectRef holding(usize address) { return g_objects.holding(address); }
bool in_one(usize from, usize len) { return g_objects.in_one(from, len); }
void leave_over(usize from, usize len, Leave why) { g_objects.leave_over(from, len, why); }
void layer_writes(usize from, usize len) { leave_over(from, len, Leave::LayerWrite); }
void destination(usize from, usize len) { leave_over(from, len, Leave::CopyDest); }

void lock_opened(const Object& object) {
  object.open_.fetch_add(1, kRelaxed);
  g_opened.fetch_add(1, std::memory_order_release);
  object.events_.fetch_add(1, kRelaxed);
  add(kLocks, 1);
}

u64 opened() noexcept { return g_opened.load(std::memory_order_acquire); }

bool lock_closing(const Object& object) {
  u32 n = object.open_.load(kRelaxed);
  bool seen = false;
  while (n != 0 && !seen) seen = object.open_.compare_exchange_weak(n, n - 1, kRelaxed, kRelaxed);
  object.events_.fetch_add(1, kRelaxed);
  if (!seen) add(kClosesUnseen, 1);
  return seen;
}

bool lock_closing_left(const Object& object) {
  u32 n = object.open_.load(kRelaxed);
  bool seen = false;
  while (n != 0 && !seen) seen = object.open_.compare_exchange_weak(n, n - 1, kRelaxed, kRelaxed);
  if (seen) object.events_.fetch_add(1, kRelaxed);
  return seen;
}

void closed(const Object&, Closed how) {
  if (how == Closed::BeforeUse) add(kClosesBeforeUse, 1);
}

void sent(const Object&, Sent why, std::span<const u8> bytes) {
  add(why == Sent::First ? kFirstUses : kCloses, 1);
  add(why == Sent::First ? kFirstBytes : kCloseBytes, bytes.size());
}

void directory_declared() { add(kDirectory, 1); }
void lock_event(const Object& object) { object.events_.fetch_add(1, kRelaxed); }

void sent_at_submission(u64 bytes) {
  add(kAtSubmit, 1);
  add(kAtSubmitBytes, bytes);
}

void no_upload() { add(kNoUpload, 1); }

void upload_memory(bool arena, u64 bytes) {
  add(arena ? kArenas : kOwnUploads, 1);
  add(arena ? kArenaBytes : kOwnUploadBytes, bytes);
}

}  // namespace larp::gpu::bufobj
