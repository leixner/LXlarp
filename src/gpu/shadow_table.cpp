#include "larp/gpu/shadow_table.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <vector>

#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/regions.h"

namespace larp::gpu::shadow {

namespace {

using detail::Buffers;
using detail::Entry;
using detail::Key;

constexpr usize kAnyResource = ~usize{0};

// Title buffers by (start address, resource), with their copy once made.
// Read by every lookup of every recording thread; written where an entry is
// registered, removed or reclassed, or its copy is made or let go.
std::shared_mutex g_lock;
Buffers g_buffers;
std::atomic<u64> g_opened{0};

std::mutex g_hooks_lock;
ShadowHooks g_hooks;

ShadowHooks hooks() {
  const std::lock_guard guard(g_hooks_lock);
  return g_hooks;
}

void retire(const ShadowHooks& h, ShadowRef copy) {
  if (h.retire != nullptr) h.retire(std::move(copy));
}

void owned_upload(const ShadowRef& copy, Upload why) {
  const ShadowHooks h = hooks();
  if (h.owned_upload != nullptr) h.owned_upload(copy, why);
}

// The thread's kept answers and the place of the next one.
struct KeptAnswers {
  std::vector<detail::Kept> kept;
  usize next = 0;
};
thread_local KeptAnswers t_kept;

// The entries below `(end, 0)`, highest first, at most 256 of them: `f` of
// each until it says stop.
template <class Map, class F>
void below(Map& map, u64 end, F&& f) {
  usize seen = 0;
  for (auto it = map.lower_bound(Key{end, 0}); it != map.begin() && seen < 256; ++seen) {
    --it;
    if (!f(it)) return;
  }
}

// The entries whose buffer starts at `start`, whatever the resource.
template <class Map>
auto at_start(Map& map, u64 start) {
  return std::pair{map.lower_bound(Key{start, 0}), map.upper_bound(Key{start, kAnyResource})};
}

void insert(usize resource, u64 start, u64 len, Registered cls) {
  const ShadowHooks h = hooks();
  const u64 end = start + len;
  const bool take = cls.kind == Registered::Kind::Taken;
  const bool uploaded = cls.kind == Registered::Kind::Uploaded;
  std::vector<ShadowRef> stale;
  // The end of an entry this one replaces under the same key, if longer:
  // its range is told changed too.
  u64 told = end;
  {
    const detail::Writing table = detail::buffers_mut();
    Buffers& map = table.map;
    // Another buffer registered over a buffer object in its class: its
    // entry is not the object's (counted, must be 0).
    if (!uploaded && bufobj::any()) {
      bool over_object = false;
      below(map, end, [&](Buffers::iterator it) {
        over_object = it->second.end > start && it->second.object != nullptr && it->second.object->in_class();
        return !over_object;
      });
      if (over_object) bufobj::registered_over(static_cast<usize>(start), static_cast<usize>(len));
    }
    if (take || uploaded) {
      std::vector<Key> over;
      below(map, end, [&](Buffers::iterator it) {
        if (it->second.end > start && (it->first.second != resource || uploaded)) over.push_back(it->first);
        return true;
      });
      for (const Key& key : over) {
        const auto found = map.find(key);
        if (found == map.end()) continue;
        descriptor::stage::changed(key.first, found->second.end);
        ShadowRef gone = std::move(found->second.shadow);
        map.erase(found);
        if (take && h.stale_entry != nullptr) h.stale_entry(gone != nullptr);
        if (gone != nullptr) stale.push_back(std::move(gone));
      }
    }
    Entry entry;
    entry.end = end;
    entry.taken = take;
    entry.upload = take && cls.data;
    if (uploaded) entry.object = std::move(cls.object);
    const auto [slot, fresh] = map.try_emplace(Key{start, resource});
    if (!fresh) {
      told = std::max(told, slot->second.end);
      // The copy of the entry replaced is retired with the others, after the
      // lock (upstream larp #5470): never dropped under it.
      if (slot->second.shadow != nullptr) stale.push_back(std::move(slot->second.shadow));
    }
    slot->second = std::move(entry);
    // The buffer answers for its range from now on (and the one it replaced
    // no more for its own). Told under the lock, as every other change is:
    // no find sees the new map with the old count.
    descriptor::stage::changed(start, told);
  }
  for (ShadowRef& copy : stale) retire(h, std::move(copy));
  if (take) {
    const usize windows = h.windows_over != nullptr ? h.windows_over(start, end) : 0;
    for (usize i = 0; i < windows; ++i)
      regions::refused(regions::Refused::WindowBefore, static_cast<usize>(start), static_cast<usize>(len));
  }
}

}  // namespace

void set_shadow_hooks(const ShadowHooks& hooks_) noexcept {
  const std::lock_guard guard(g_hooks_lock);
  g_hooks = hooks_;
}

ShadowHooks shadow_hooks() noexcept { return hooks(); }

void register_buffer(usize resource, u64 start, u64 len) {
  const ShadowHooks h = hooks();
  Registered cls;
  if (h.registering != nullptr) cls = h.registering(static_cast<usize>(start), static_cast<usize>(len));
  insert(resource, start, len, std::move(cls));
}

void register_object(const bufobj::ObjectRef& object) {
  Registered cls;
  cls.kind = Registered::Kind::Uploaded;
  cls.object = object;
  insert(0, object->start, object->len, std::move(cls));
}

bool meets_registered(usize start, usize len) {
  const u64 end = u64{start} + std::max<usize>(len, 1);
  const detail::Reading table = detail::buffers();
  bool meets = false;
  below(table.map, end, [&](Buffers::const_iterator it) {
    meets = it->second.end > start;
    return !meets;
  });
  return meets;
}

void let_go_object(const bufobj::ObjectRef& object) {
  const u64 start = object->start;
  std::vector<ShadowRef> gone;
  {
    const detail::Writing table = detail::buffers_mut();
    auto [it, last] = at_start(table.map, start);
    while (it != last) {
      if (it->second.object != object) {
        ++it;
        continue;
      }
      descriptor::stage::changed(start, it->second.end);
      if (it->second.shadow != nullptr) gone.push_back(std::move(it->second.shadow));
      it = table.map.erase(it);
    }
  }
  const ShadowHooks h = hooks();
  for (ShadowRef& copy : gone) retire(h, std::move(copy));
}

bufobj::Closed object_written(const bufobj::ObjectRef& object) {
  ShadowRef copy;
  {
    const detail::Reading table = detail::buffers();
    for (auto [it, last] = at_start(table.map, object->start); it != last; ++it) {
      if (it->second.object != object) continue;
      if (it->second.shadow != nullptr && it->second.shadow->uploaded != nullptr) copy = it->second.shadow;
      break;
    }
  }
  if (copy == nullptr) return bufobj::Closed::BeforeUse;
  owned_upload(copy, Upload::Written);
  return bufobj::Closed::Sent;
}

std::optional<bool> taken_written(u64 start) {
  ShadowRef copy;
  {
    // Its copy made, as at most closes: found with the table left as it is.
    const detail::Reading table = detail::buffers();
    for (auto [it, last] = at_start(table.map, start); it != last; ++it) {
      if (!it->second.taken) continue;
      if (it->second.shadow != nullptr && it->second.shadow->taken) copy = it->second.shadow;
      break;
    }
  }
  if (copy == nullptr) {
    const detail::Writing table = detail::buffers_mut();
    auto [it, last] = at_start(table.map, start);
    while (it != last && !it->second.taken) ++it;
    if (it == last) return std::nullopt;
    if (it->second.shadow == nullptr || !it->second.shadow->taken) {
      it->second.upload = true;
      return false;
    }
    copy = it->second.shadow;
  }
  owned_upload(copy, Upload::Written);
  return true;
}

bool readback_written(u64 start) {
  ShadowRef copy;
  {
    const detail::Writing table = detail::buffers_mut();
    auto [it, last] = at_start(table.map, start);
    while (it != last && !it->second.taken) ++it;
    if (it == last) return false;
    if (it->second.shadow == nullptr || !it->second.shadow->readback) {
      it->second.upload = true;
      return false;
    }
    copy = it->second.shadow;
  }
  owned_upload(copy, Upload::Readback);
  return true;
}

bool let_go_taken(u64 start) {
  std::vector<ShadowRef> gone;
  bool any = false;
  {
    const detail::Writing table = detail::buffers_mut();
    auto [it, last] = at_start(table.map, start);
    while (it != last) {
      if (!it->second.taken) {
        ++it;
        continue;
      }
      any = true;
      descriptor::stage::changed(start, it->second.end);
      if (it->second.shadow != nullptr) gone.push_back(std::move(it->second.shadow));
      it = table.map.erase(it);
    }
  }
  const ShadowHooks h = hooks();
  for (ShadowRef& copy : gone) retire(h, std::move(copy));
  return any;
}

void unregister(usize resource, u64 start) {
  ShadowRef gone;
  {
    const detail::Writing table = detail::buffers_mut();
    // Another buffer or a window answers for its range from now on (told
    // under the lock).
    const auto found = table.map.find(Key{start, resource});
    if (found == table.map.end()) return;
    const u64 end = found->second.end;
    gone = std::move(found->second.shadow);
    table.map.erase(found);
    descriptor::stage::changed(start, end);
  }
  // Its copy is retired (lists that still hold it keep it alive), after the
  // lock as every other retirement is (upstream larp #5470).
  if (gone != nullptr) retire(hooks(), std::move(gone));
}

u64 view_extent(u64 base, u64 width, u64 read_end) {
  if (width == 0 || width % 16 != 0) return width;
  if (width > ~u64{0} - base) return width;
  const u64 end = base + width;
  // (A kept answer: a registered buffer holds it.)
  if (detail::kept(base, end) != nullptr) return width;
  const detail::Reading table = detail::buffers();
  if (detail::holding(table.map, base, end)) return width;
  const auto [first, last] = at_start(table.map, base);
  if (first == last) return width;
  u64 longest = 0;
  for (auto it = first; it != last; ++it) longest = std::max(longest, it->second.end);
  const u64 len = longest - base;
  const bool padded = (len + 15) / 16 * 16 == width;
  const bool inside = read_end <= longest;
  return padded && inside ? len : width;
}

namespace detail {

Reading buffers() { return Reading{std::shared_lock(g_lock), g_buffers}; }

Writing buffers_mut() {
  std::unique_lock guard(g_lock);
  // Under the lock, before anything changes: an answer a thread kept is
  // given no more.
  g_opened.fetch_add(1, std::memory_order_release);
  return Writing{std::move(guard), g_buffers};
}

u64 opened() noexcept { return g_opened.load(std::memory_order_acquire); }

std::optional<Key> holding(const Buffers& map, u64 address, u64 end) {
  usize seen = 0;
  for (auto it = map.upper_bound(Key{address, kAnyResource}); it != map.begin() && seen < 64; ++seen) {
    --it;
    if (it->second.end >= end) return it->first;
  }
  return std::nullopt;
}

std::optional<std::pair<u64, u64>> heap_buffer(const Buffers& map, Key key) {
  const auto self = map.find(key);
  if (self == map.end()) return std::nullopt;
  const u64 end = self->second.end;
  if (!regions::in_graphics_heap(static_cast<usize>(key.first), static_cast<usize>(end))) return std::nullopt;
  // The lowest start, and of those the furthest end.
  std::optional<std::pair<u64, u64>> best;
  const auto last = map.upper_bound(Key{key.first, kAnyResource});
  for (auto it = map.begin(); it != last; ++it) {
    const u64 s = it->first.first;
    const u64 e = it->second.end;
    if (e < end || !regions::in_graphics_heap(static_cast<usize>(s), static_cast<usize>(e))) continue;
    if (!best || s < best->first || (s == best->first && e > best->second)) best = std::pair{s, e};
  }
  return best;
}

std::optional<Span> holding_span(const Buffers& map, u64 address, u64 end) {
  std::optional<u64> from;
  u64 passed = 0;
  usize seen = 0;
  const auto above = map.upper_bound(Key{address, kAnyResource});
  for (auto it = above; it != map.begin() && seen < 64; ++seen) {
    --it;
    if (!from) from = it->first.first;
    if (it->second.end >= end) {
      const u64 until = above != map.end() ? above->first.first : ~u64{0};
      return Span{it->first, std::max(*from, passed), until};
    }
    passed = std::max(passed, it->second.end);
  }
  return std::nullopt;
}

ShadowRef kept(u64 address, u64 end) {
  const u64 now = opened();
  for (const Kept& k : t_kept.kept)
    if (k.opened == now && k.from <= address && address < k.until && end <= k.end) return k.copy;
  return nullptr;
}

void keep(Kept answer) {
  KeptAnswers& mine = t_kept;
  std::erase_if(mine.kept, [&](const Kept& k) { return k.opened != answer.opened; });
  if (mine.kept.size() < kKept) {
    mine.kept.push_back(std::move(answer));
  } else {
    mine.next %= kKept;
    mine.kept[mine.next] = std::move(answer);
    mine.next = (mine.next + 1) % kKept;
  }
}

void let_go_ended() {
  const u64 now = opened();
  std::erase_if(t_kept.kept, [&](const Kept& k) { return k.opened != now; });
}

void reset() {
  {
    const Writing table = buffers_mut();
    table.map.clear();
  }
  t_kept = KeptAnswers{};
  set_shadow_hooks(ShadowHooks{});
}

}  // namespace detail

}  // namespace larp::gpu::shadow
