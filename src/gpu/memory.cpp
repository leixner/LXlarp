// larp-gpu memory.rs (see memory.h).
#include "larp/gpu/memory.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <format>
#include <map>
#include <mutex>
#include <set>
#include <tuple>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/bufobj.h"
#include "larp/gpu/frame.h"
// minwindef.h defines `near`, a function name of shadow_lookup.h.
#pragma push_macro("near")
#undef near
#include "larp/gpu/shadow_lookup.h"
#pragma pop_macro("near")
#include "larp/shader/emit/shader.h"

namespace larp::gpu::memory {
namespace {

using shader::emit::shader::kMemoryFaults;
using shader::emit::shader::kMemoryPages;
using CopyNumber = u16;
static_assert(kCopies <= 0xFFFF);

constexpr std::string_view kModule = "larp_gpu::memory";
// A buffer of pieces is numbered by section of this size.
constexpr u64 kSection = u64{256} << 20;

MemoryHooks g_hooks;

std::atomic<u64> g_given_back{0};
std::atomic<u64> g_no_number{0};
std::array<std::atomic<u64>, 2> g_orphans{};

u64 now_frame() { return g_hooks.frame != nullptr ? g_hooks.frame() : frame::current(); }

bool orphans_let_go() {
  static const bool on = [] {
    const char* v = std::getenv("LARP_MEMORY_ORPHANS");
    return v != nullptr && std::string_view(v) == "1";
  }();
  return on;
}

struct Numbered {
  shadow::ShadowRef copy;
  // Its handing out's number: a heap's run shows it while it is the same.
  u64 id = 0;
  // The frame something last named it in.
  u64 used = 0;
  // The directory pages filled with its number.
  std::vector<u32> pages;
  // Of a buffer of pieces: the section numbered (offset, length).
  std::optional<std::pair<u64, u64>> section;

  [[nodiscard]] std::pair<u64, u64> span() const {
    const auto [start, len] = copy->span();
    return section ? std::pair{start + section->first, section->second} : std::pair{start, len};
  }
  [[nodiscard]] std::pair<usize, u64> key() const {
    return {reinterpret_cast<usize>(copy.get()), section ? section->first : ~u64{0}};
  }
};

struct HeapRun {
  u32 base = 0;
  std::vector<u64> shown;
  u64 handed = 0;
};

struct Memory {
  Mapped directory;
  std::vector<CopyNumber> copy_numbers;
  Mapped faults;
  std::vector<std::optional<Numbered>> copies;
  std::map<std::pair<usize, u64>, CopyNumber> by_shadow;
  std::vector<CopyNumber> free;
  // Bumped whenever the numbered copies change: the heaps' runs look again.
  u64 handed = 0;
  std::map<usize, HeapRun> heaps;
  u64 frame = ~u64{0};
  u64 now = 0;
  // Pages found not the title's memory this frame.
  std::set<u64> refused;

  CopyNumber copy_number(u64 page) const { return copy_numbers[page]; }

  void fill(u64 page, CopyNumber n, u32 offset) {
    copy_numbers[page] = n;
    volatile u32* const entry = directory.data + page * 2;
    entry[1] = offset;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    entry[0] = n;
  }

  void empty(u64 page) {
    copy_numbers[page] = 0;
    volatile u32* const entry = directory.data + page * 2;
    entry[0] = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    entry[1] = 0;
  }

  // A free copy index; else the one named least recently, if idle.
  std::optional<usize> number() {
    if (!free.empty()) {
      const usize n = free.back();
      free.pop_back();
      return n;
    }
    if (copies.size() < kCopies) {
      copies.emplace_back();
      return copies.size() - 1;
    }
    std::optional<usize> oldest;
    for (usize n = 0; n < copies.size(); ++n) {
      const auto& c = copies[n];
      if (!c || c->used + kIdleFrames > now) continue;
      if (!oldest || c->used < copies[*oldest]->used) oldest = n;
    }
    if (!oldest) return std::nullopt;
    (void)take_back(*oldest);
    if (free.empty()) return std::nullopt;
    const usize n = free.back();
    free.pop_back();
    return n;
  }

  std::optional<Numbered> take_back(usize n) {
    if (n >= copies.size() || !copies[n]) return std::nullopt;
    Numbered c = std::move(*copies[n]);
    copies[n].reset();
    const auto number = static_cast<CopyNumber>(n + 1);
    for (const u32 page : c.pages)
      if (copy_number(page) == number) empty(page);
    by_shadow.erase(c.key());
    free.push_back(static_cast<CopyNumber>(n));
    g_given_back.fetch_add(1, std::memory_order_relaxed);
    return c;
  }

  std::vector<shadow::ShadowRef> orphans() {
    std::vector<shadow::ShadowRef> gone;
    for (usize n = 0; n < copies.size(); ++n) {
      const auto& c = copies[n];
      // The table's own reference, and this loop's none.
      if (c && detail::orphaned(static_cast<usize>(c->copy.use_count()), c->used, now))
        if (auto taken = take_back(n)) gone.push_back(std::move(taken->copy));
    }
    if (!gone.empty()) {
      ++handed;
      u64 bytes = 0;
      for (const auto& s : gone) bytes += s->span().second;
      g_orphans[0].fetch_add(gone.size(), std::memory_order_relaxed);
      g_orphans[1].fetch_add(bytes, std::memory_order_relaxed);
    }
    return gone;
  }

  void used(Numbered& c) const { c.used = std::max(c.used, now); }

  // The page holding `address` given its copy's number, if one holds it.
  std::expected<void, std::string_view> map(u64 address) {
    const u64 page = address / kPage;
    if (page >= u64{kMemoryPages} - 1) return std::unexpected("past the directory");
    if (const CopyNumber n = copy_number(page); n != 0) {
      if (n - 1u < copies.size() && copies[n - 1]) used(*copies[n - 1]);
      return {};
    }
    const u64 start = page * kPage;
    if (refused.contains(page)) return std::unexpected("not the title's memory");
    if (g_hooks.title_memory != nullptr && !g_hooks.title_memory(start, kPage)) {
      refused.insert(page);
      return std::unexpected("not the title's memory");
    }
    const auto find = [](u64 at, u64 len) {
      return g_hooks.find != nullptr ? g_hooks.find(at, len) : shadow::find(at, len);
    };
    const auto whole = [&](const shadow::ShadowRef& s) {
      return s != nullptr && s->offset_in(start).has_value() && s->left(start) >= kPage;
    };
    shadow::ShadowRef copy = find(start, 1);
    if (!whole(copy)) copy = find(start, kPage);
    if (!whole(copy)) return std::unexpected("no copy holds the page");
    if (g_hooks.writable_by_shaders != nullptr && !g_hooks.writable_by_shaders(copy))
      return std::unexpected("its copy cannot be written by shaders");
    std::optional<std::pair<u64, u64>> section;
    if (copy->pieces_buffer()) {
      const auto [first, len] = copy->span();
      const u64 at = (start - first) / kSection * kSection;
      section = std::pair{at, std::min(kSection, len - at)};
    }
    const std::pair<usize, u64> key{reinterpret_cast<usize>(copy.get()), section ? section->first : ~u64{0}};
    usize n = 0;
    if (const auto it = by_shadow.find(key); it != by_shadow.end()) {
      n = it->second;
    } else {
      const std::optional<usize> got = number();
      if (!got) {
        g_no_number.fetch_add(1, std::memory_order_relaxed);
        static std::once_flag once;
        std::call_once(once, [] {
          log_text(Level::Warn, kModule,
                   std::format("title memory by address: no number left for another copy (none given back: every "
                               "numbered copy was named in the last frames); its pages read zeros COPIES={}",
                               kCopies));
        });
        return std::unexpected("no number left for another copy");
      }
      n = *got;
      ++handed;
      by_shadow.emplace(key, static_cast<CopyNumber>(n));
      // Every whole page of the copy (or section) the directory has no copy
      // for gets this one.
      std::vector<u32> pages;
      auto [first, len] = copy->span();
      if (section) first += section->first, len = section->second;
      for (u64 at = (first + kPage - 1) / kPage * kPage; at + kPage <= first + len && at / kPage < u64{kMemoryPages} - 1;
           at += kPage) {
        if (copy_number(at / kPage) == 0) {
          fill(at / kPage, static_cast<CopyNumber>(n + 1), static_cast<u32>(at - first));
          pages.push_back(static_cast<u32>(at / kPage));
        }
      }
      copies[n] = Numbered{copy, handed, now, std::move(pages), section};
    }
    const u64 offset = copy->offset_in(start).value_or(0) - (section ? section->first : 0);
    if (copy_number(page) == 0) {
      fill(page, static_cast<CopyNumber>(n + 1), static_cast<u32>(offset));
      if (copies[n]) copies[n]->pages.push_back(static_cast<u32>(page));
    }
    if (copies[n]) used(*copies[n]);
    return {};
  }

  // The pages shaders found without a copy: given one now.
  void take_faults() {
    std::vector<u32> pages;
    volatile u32* const notes = faults.data;
    for (usize i = 1; i < kMemoryFaults; ++i) {
      const u32 page = notes[i];
      if (page != 0) {
        pages.push_back(page);
        notes[i] = 0;
      }
    }
    if (!pages.empty()) {
      static std::atomic<u32> said{0};
      if (said.fetch_add(1, std::memory_order_relaxed) < 50)
        log_text(Level::Warn, kModule,
                 std::format("title memory by address: shaders touched pages that had no copy (those accesses read 0 "
                             "or were dropped); the copies are made now pages={} first={:#x}",
                             pages.size(), u64{pages[0]} * kPage));
    }
    for (const u32 page : pages) (void)map(u64{page} * kPage);
  }

  // An address something names: its page, and the next 4 MiB cell's.
  void name(u64 address) {
    (void)map(address);
    (void)map((address & ~(kCell - 1)) + kCell);
  }
};

std::mutex g_lock;
std::optional<Memory> g_memory;

std::optional<Memory> make_memory() {
  const auto zeroed = [](std::optional<Mapped> m, u64 bytes) {
    if (m && m->data != nullptr) std::memset(m->data, 0, static_cast<usize>(bytes));
    return m;
  };
  log_text(Level::Debug, kModule, "title memory by address: a shader reads or writes through raw addresses");
  const u64 dir_bytes = u64{kMemoryPages} * 2 * 4;
  std::optional<Mapped> directory =
      zeroed(g_hooks.card_mapped_buffer != nullptr ? g_hooks.card_mapped_buffer(dir_bytes) : std::nullopt, dir_bytes);
  if (directory) {
    log_text(Level::Debug, kModule, "title memory by address: the directory is in the card's memory");
  } else {
    log_text(Level::Debug, kModule,
             "title memory by address: the host maps no buffer in the card's memory; the directory is in the PC's");
    directory = zeroed(g_hooks.shared_buffer != nullptr ? g_hooks.shared_buffer(dir_bytes) : std::nullopt, dir_bytes);
  }
  if (!directory || directory->data == nullptr) return std::nullopt;
  const u64 fault_bytes = u64{kMemoryFaults} * 4;
  const std::optional<Mapped> faults =
      zeroed(g_hooks.shared_buffer != nullptr ? g_hooks.shared_buffer(fault_bytes) : std::nullopt, fault_bytes);
  if (!faults || faults->data == nullptr) return std::nullopt;
  Memory m;
  m.directory = *directory;
  m.copy_numbers.assign(kMemoryPages, 0);
  m.faults = *faults;
  m.now = now_frame();
  return m;
}

}  // namespace

void set_memory_hooks(const MemoryHooks& hooks) noexcept { g_hooks = hooks; }

std::optional<Ready> ready(void* list, const void* heap, std::span<const u64> addresses,
                           std::span<const u32> constants, bool writes) {
  std::vector<shadow::ShadowRef> let_go;
  std::optional<Ready> out;
  {
    const std::lock_guard held(g_lock);
    if (!g_memory) g_memory = make_memory();
    if (!g_memory) return std::nullopt;
    Memory& m = *g_memory;
    const u64 frame = now_frame();
    m.now = frame;
    if (m.frame != frame) {
      m.frame = frame;
      m.refused.clear();
      m.take_faults();
      if (orphans_let_go()) let_go = m.orphans();
    }
    for (const u64 address : addresses) m.name(address);
    for (usize i = 0; i < constants.size(); ++i) {
      const u32 c = constants[i];
      // A pair: the low half and a high half of 1 to 0xFF (40 bits).
      if (i + 1 < constants.size() && constants[i + 1] >= 1 && constants[i + 1] <= 0xFF && c >= 0x1'0000)
        m.name(u64{c} | u64{constants[i + 1]} << 32);
      // An address in 256-byte units.
      if (c >= 0x0100'0000) m.name(u64{c} << 8);
    }
    const usize key = reinterpret_cast<usize>(heap);
    if (!m.heaps.contains(key)) {
      const std::optional<u32> base =
          g_hooks.heap_dynamic != nullptr ? g_hooks.heap_dynamic(heap, kCopies + 1) : std::nullopt;
      if (!base) return std::nullopt;
      if (g_hooks.null_raw_uav_at != nullptr) g_hooks.null_raw_uav_at(heap, *base);
      m.heaps.emplace(key, HeapRun{*base, {}, 0});
    }
    HeapRun& run = m.heaps.at(key);
    if (run.handed != m.handed) {
      run.shown.resize(m.copies.size(), 0);
      for (usize n = 0; n < m.copies.size(); ++n) {
        const auto& c = m.copies[n];
        const u64 id = c ? c->id : 0;
        if (run.shown[n] == id) continue;
        const u32 slot = run.base + 1 + static_cast<u32>(n);
        if (c) {
          if (g_hooks.raw_uav_at != nullptr)
            g_hooks.raw_uav_at(heap, slot, c->copy->buffer, c->section ? c->section->first : 0, c->span().second);
        } else if (g_hooks.null_raw_uav_at != nullptr) {
          g_hooks.null_raw_uav_at(heap, slot);
        }
        run.shown[n] = id;
      }
      run.handed = m.handed;
    }
    const auto first_use = [&](usize k) { return g_hooks.first_use == nullptr || g_hooks.first_use(list, k); };
    constexpr usize kRead = ~usize{0} - 0x6d;
    const bool first_read = first_use(kRead);
    const auto use_key = [](usize kind, u64 value) {
      return usize{3} << 62 | kind << 59 | (static_cast<usize>(value) & ((usize{1} << 59) - 1));
    };
    // Once per list and handing: the numbered copies brought up to date, and
    // with stores, declared written.
    const std::array<std::tuple<usize, usize, bool>, 2> looks{{{0, 2, true}, {1, 3, writes}}};
    for (const auto& [epoch, each, wanted] : looks) {
      if (!wanted || !first_use(use_key(epoch, m.handed))) continue;
      for (const auto& c : m.copies) {
        if (!c || !first_use(use_key(each, c->id))) continue;
        if (c->used + kIdleFrames <= m.now) continue;
        const auto [start, len] = c->span();
        if (each == 2) {
          if (g_hooks.refresh != nullptr) g_hooks.refresh(list, c->copy, start, len);
        } else if (c->copy->is_uploaded()) {
          bufobj::directory_declared();
        } else if (g_hooks.gpu_writes != nullptr) {
          g_hooks.gpu_writes(list, c->copy, start, len);
        }
      }
    }
    if (first_read && g_hooks.keep != nullptr) {
      g_hooks.keep(list, m.directory.resource);
      g_hooks.keep(list, m.faults.resource);
    }
    out = Ready{m.directory.gpu, m.faults.gpu, run.base};
  }
  // Let go outside the lock.
  for (auto& copy : let_go)
    if (g_hooks.retire != nullptr) g_hooks.retire(std::move(copy));
  return out;
}

void forget_heap(const void* heap) {
  const std::lock_guard held(g_lock);
  if (g_memory) g_memory->heaps.erase(reinterpret_cast<usize>(heap));
}

std::array<u64, 6> held() {
  std::array<u64, 6> out{};
  {
    const std::lock_guard lock(g_lock);
    if (g_memory) {
      const u64 now = now_frame();
      for (const auto& c : g_memory->copies) {
        if (!c) continue;
        const u64 len = c->span().second;
        ++out[0];
        out[1] += len;
        if (c->used + kIdleFrames <= now) {
          ++out[2];
          out[3] += len;
        }
      }
    }
  }
  out[4] = g_orphans[0].load(std::memory_order_relaxed);
  out[5] = g_orphans[1].load(std::memory_order_relaxed);
  return out;
}

std::pair<u32, u32> detail::entry(u64 page) {
  const std::lock_guard held(g_lock);
  if (!g_memory) return {0, 0};
  return {g_memory->directory.data[page * 2], g_memory->directory.data[page * 2 + 1]};
}

std::optional<std::pair<u64, u64>> detail::numbered(u32 n) {
  const std::lock_guard held(g_lock);
  if (!g_memory || n == 0 || n - 1 >= g_memory->copies.size() || !g_memory->copies[n - 1]) return std::nullopt;
  return g_memory->copies[n - 1]->span();
}

u32* detail::faults() {
  const std::lock_guard held(g_lock);
  return g_memory ? g_memory->faults.data : nullptr;
}

void detail::reset_for_test() {
  const std::lock_guard held(g_lock);
  g_memory.reset();
}

}  // namespace larp::gpu::memory
