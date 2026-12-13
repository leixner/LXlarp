// draw.rs's view tables of a stage put together for a bind (gpu-draw-6b):
// table_entry (a table entry's host slot made from the title's record and
// its memory made readable), past_host, sampler_tables (a stage that reads
// no table through lists), table_lists and stage_lists (the stage's tables
// as lists of host view slots in one scratch chunk, its own lists made where
// it reads twins, bytes' views or entries past a table's size).
//
// The walks are templates over what they ask (`A`), so the refdiff runs the
// same code with stand-ins; draw_tables.cpp instantiates them with the
// layer's modules, and ListsHooks for gpu-draw-7's view_entry and
// twin_entry.
#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <optional>
#include <span>
#include <utility>
#include <variant>
#include <vector>

#include "larp/gpu/draw.h"
#include "larp/gpu/draw_lists.h"
#include "larp/gpu/perf_flags.h"
#include "larp/gpu/pipeline.h"
#include "larp/shader/native.h"

namespace larp::gpu::draw {

// at[] is one-based and stores the last entry. Duplicate layouts need
// the original first-match semantics, including mixed view classes.
inline std::optional<ViewKind> twin_kind(const Built& b, u32 slot, bool indexed) {
  if (indexed && b.unique_slots && slot < b.at.size()) {
    const usize pos = b.at[slot];
    if (pos == 0) return std::nullopt;
    if (pos <= b.entries.size() && (b.entries[pos - 1] & kTableIndex) == slot)
      return entry_kind(b.entries[pos - 1]);
  }
  for (const u32 e : b.entries) {
    if ((e & kTableIndex) == slot) return entry_kind(e);
  }
  return std::nullopt;
}

// tablefill.rs's counters (`N`, release build order) the tables add to, and
// halves.rs's (no-ops in the release build).
namespace filled {
inline constexpr u32 kDropped = 24;
}  // namespace filled
namespace halved {
inline constexpr u32 kBinds = 3;
inline constexpr u32 kFresh = 6;
}  // namespace halved

// A used resource's kind as readable takes it.
[[nodiscard]] constexpr ViewKind view_kind(shader::ResourceType kind) noexcept {
  switch (kind) {
    case shader::ResourceType::Srv: return ViewKind::Srv;
    case shader::ResourceType::Uav: return ViewKind::Uav;
    case shader::ResourceType::Cbv: return ViewKind::Cbv;
    default: return ViewKind::Sampler;
  }
}

// The table bound at root parameter `slot`, if a table is.
[[nodiscard]] inline std::optional<u64> root_table(const State& st, bool compute, usize slot) noexcept {
  const std::vector<Root>& roots = st.roots_ref(compute);
  if (slot >= roots.size()) return std::nullopt;
  if (const auto* t = std::get_if<RootTable>(&roots[slot])) return t->handle;
  return std::nullopt;
}

// heap_of: the first bound heap that holds `handle`. `a`: heap(h), index(heap, handle).
template <class A>
[[nodiscard]] auto heap_of_by(A& a, const State& st, u64 handle) -> decltype(a.heap(usize{})) {
  for (const usize h : st.heaps) {
    if (h == 0) continue;
    const auto* heap = a.heap(h);
    if (a.index(*heap, handle)) return heap;
  }
  return nullptr;
}

// table_entry: the host slot of the title's slot that table entry `u`
// names, made from the title's record, and the memory of its view made
// readable. `a`: heap_of's, host(heap), mirror(host, index, handle),
// readable(list, kind, view).
template <class A>
void table_entry_by(A& a, const State& st, const HostList* list, const shader::UsedResource& u, bool compute) {
  const std::optional<u64> table = root_table(st, compute, u.slot);
  if (!table) return;
  const u64 handle = *table + u64{u.table_offset_dwords} * 4;
  const auto* heap = heap_of_by(a, st, handle);
  if (heap == nullptr) return;
  const auto* host = a.host(*heap);
  const std::optional<u32> index = a.index(*heap, handle);
  if (host == nullptr || !index) return;
  if (const auto view = a.mirror(*host, *index, handle)) a.readable(list, view_kind(u.kind), *view);
}

// past_host: whether the table entry `u` names lies at or past the host
// heap's count. `a`: as table_entry's, count(host).
template <class A>
[[nodiscard]] bool past_host_by(A& a, const State& st, const shader::UsedResource& u, bool compute) {
  const std::optional<u64> table = root_table(st, compute, u.slot);
  if (!table) return false;
  const u64 end = *table + u64{u.table_offset_dwords} * 4;
  const auto* heap = heap_of_by(a, st, *table);
  if (heap == nullptr) return false;
  const auto* host = a.host(*heap);
  const std::optional<u32> index = a.index(*heap, end);
  if (host == nullptr || !index) return false;
  return *index >= a.count(*host);
}

// sampler_tables: for a stage that reads no table through lists, the host
// slots of the entries `used` names in sampler tables. `a`: as above,
// samplers(heap).
template <class A>
void sampler_tables_by(A& a, const State& st, const HostList* list, std::span<const shader::UsedResource> used,
                       bool compute) {
  for (const shader::UsedResource& u : used) {
    const std::optional<u64> table = root_table(st, compute, u.slot);
    if (!table) continue;
    const auto* heap = heap_of_by(a, st, *table);
    if (heap != nullptr && a.samplers(*heap) && !past_host_by(a, st, u, compute)) table_entry_by(a, st, list, u, compute);
  }
}

// stage_lists (draw.rs's State::stage_lists; see there): the view tables
// the stage reads, as lists in one scratch chunk; the handle of the chunk's
// raw view, `made` given each table's user-data dword (none: the stage
// cannot run, `made` as it was). `half_views`: the stage's program shows
// unsigned twins. `a`: as above, and key(heap), region_in(host),
// counts_now(list) (live.begin, seen.begin, stage::moved, Seen's
// refreshes_now/textures_now/objects_now), halves_add(n, by),
// user_value(compute, slot, dword), stand(list, host, heap, heap_key,
// staged_here, table, first, described, now, reads, built),
// half_twins(heap, table, dwords) (each .entry, .view, .twin),
// title_null(host), twin_entry(list, host, heap_key, view, twin, kind),
// view_entry(list, host, heap_key, handle, kind), put(list, heap_key, host,
// words), place(list, heap_key, host, n), add(n, by), gpu_handle(host,
// view), and the once notes no_view_heap(), undescribed(slot, table),
// past_most(slot), past_size(slot, reach, count), not_one_chunk().
template <class A>
[[nodiscard]] std::optional<u64> stage_lists_by(A& a, State& st, const HostList* list, bool half_views,
                                                const pipeline::Plan& plan, bool compute,
                                                std::vector<std::pair<u8, u32>>& made, std::vector<u32>& words,
                                                std::vector<Placed>& starts, std::vector<u32>& selected) {
  if (st.heaps[0] == 0) {
    a.no_view_heap();
    return std::nullopt;
  }
  const auto* heap = a.heap(st.heaps[0]);
  const auto* host = a.host(*heap);
  if (host == nullptr) return std::nullopt;
  const usize heap_key = a.key(*heap);
  const bool staged_here = a.region_in(*host);
  const Counts now = a.counts_now(list);
  if (half_views) a.halves_add(halved::kBinds, 1);
  const usize c = compute ? 1 : 0;
  for (const pipeline::TablePlan& tp : plan.tables) {
    const u8 slot = tp.slot;
    const std::optional<u64> root = root_table(st, compute, slot);
    if (!root) continue;
    const u64 table = *root;
    const std::optional<u32> first = a.index(*heap, table);
    if (!first) {
      for (const shader::UsedResource& u : tp.used) {
        if (!past_host_by(a, st, u, compute)) table_entry_by(a, st, list, u, compute);
      }
      continue;
    }
    Described described;
    if (slot < st.table_slots[c].size() && st.table_slots[c][slot].table == table) {
      described = st.table_slots[c][slot].described;
    }
    At at;
    switch (described.kind) {
      case Described::Kind::None:
        a.undescribed(slot, table);
        a.add(filled::kDropped, 1);
        return std::nullopt;
      case Described::Kind::Transient: at = At{false, slot}; break;
      case Described::Kind::Persistent: at = At{true, static_cast<u32>(described.value)}; break;
    }
    // The entries the stage reads beside those it names.
    std::span<const u32> picks;
    if (tp.indexed.empty() && (tp.halves.empty() || tp.halves.back() < kListMost)) {
      picks = tp.halves;
    } else {
      selected.clear();
      for (const shader::resource::RootIndexedView& index : tp.indexed) {
        const u32 constant = a.user_value(compute, index.constant_slot, index.constant_dword);
        // The shader adds i32 byte offsets and shifts by 5.
        selected.push_back((index.byte_offset + (constant << (index.shift & 31u))) / 32);
      }
      selected.insert(selected.end(), tp.halves.begin(), tp.halves.end());
      std::sort(selected.begin(), selected.end());
      selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
      if (!selected.empty() && selected.back() >= kListMost) {
        a.past_most(slot);
        std::erase_if(selected, [](u32 k) { return k >= kListMost; });
      }
      picks = selected;
    }
    const Reads reads{tp.named, tp.named_bits, picks};
    std::unique_ptr<Built> lent = st.lent ? std::move(st.lent) : std::make_unique<Built>();
    std::unique_ptr<Built> built = std::exchange(built_mut(st, compute, at), std::move(lent));
    const bool stood =
        a.stand(list, *host, *heap, heap_key, staged_here, table, *first, described, now, reads, *built);
    st.lent = std::exchange(built_mut(st, compute, at), std::move(built));
    if (!stood) return std::nullopt;
    const u32 reach = std::max(static_cast<u32>(tp.named.size()), picks.empty() ? 0u : picks.back() + 1);
    // The entries at which the shader is shown the unsigned twin of a view.
    decltype(a.half_twins(*heap, table, std::span<const u32>{})) twins;
    if (!tp.half_dwords.empty()) twins = a.half_twins(*heap, table, std::span<const u32>(tp.half_dwords));
    const Built& b = built_ref(st, compute, at);
    const usize len = b.words.size();
    // The entries named by their bytes' place that the stage reads and whose
    // word its program takes as a slot alone: each with its class.
    std::array<std::pair<u32, ViewKind>, 16> viewed_stack{};
    usize viewed_stack_n = 0;
    std::vector<std::pair<u32, ViewKind>> viewed_heap;
    for (const TableSlot k : b.bytes) {
      const bool slot_bit = usize{k} / 64 < tp.slot_bits.size() && (tp.slot_bits[k / 64] & u64{1} << (k % 64)) != 0;
      if (!((tp.every_slot || slot_bit) && reads.has(k))) continue;
      if (k >= b.at.size() || b.at[k] == 0 || usize{b.at[k]} - 1 >= b.entries.size()) continue;
      const std::pair<u32, ViewKind> item{u32{k}, entry_kind(b.entries[usize{b.at[k]} - 1])};
      if (viewed_heap.empty() && viewed_stack_n < viewed_stack.size()) {
        viewed_stack[viewed_stack_n++] = item;
      } else {
        if (viewed_heap.empty()) {
          viewed_heap.reserve(b.bytes.size());
          viewed_heap.insert(viewed_heap.end(), viewed_stack.begin(),
                             viewed_stack.begin() + static_cast<std::ptrdiff_t>(viewed_stack_n));
        }
        viewed_heap.push_back(item);
      }
    }
    const std::span<const std::pair<u32, ViewKind>> viewed =
        viewed_heap.empty() ? std::span<const std::pair<u32, ViewKind>>(viewed_stack.data(), viewed_stack_n)
                            : std::span<const std::pair<u32, ViewKind>>(viewed_heap);
    if (twins.empty() && viewed.empty() && reach <= len) {
      starts.push_back(Placed{slot, Source{false, at, 0}, len, b.chunk, b.offset});
      continue;
    }
    if (reach > b.count) a.past_size(slot, reach, b.count);
    const usize start = words.size();
    words.insert(words.end(), b.words.begin(), b.words.end());
    words.resize(start + std::max<usize>(len, reach), a.title_null(*host));
    // Each twin made readable as the kind the layout names its entry as; a
    // place the layout does not name reads the null slot.
    const bool indexed = !twins.empty() && perf_flags::opt_twin_index();
    if (!twins.empty()) a.halves_add(halved::kFresh, 1);
    for (usize i = 0; i < twins.size(); ++i) {
      const auto kind = twin_kind(b, twins[i].entry, indexed);
      if (!kind) continue;
      const std::optional<u32> word = a.twin_entry(list, *host, heap_key, twins[i].view, twins[i].twin, *kind);
      if (!word) return std::nullopt;
      if (start + twins[i].entry < words.size()) words[start + twins[i].entry] = *word;
    }
    if (tp.every_slot) a.add(filled::kByteViewsEvery, viewed.size());
    for (const auto& [k, kind] : viewed) {
      const std::optional<u32> word = a.view_entry(list, *host, heap_key, table + u64{k} * 32, kind);
      if (!word) return std::nullopt;
      if (start + k < words.size()) words[start + k] = *word;
    }
    starts.push_back(Placed{slot, Source{true, At{}, start}, words.size() - start, 0, 0});
  }
  // A stage that reads no view table here still reads its view.
  const bool lone = starts.empty();
  if (lone) {
    words.push_back(a.title_null(*host));
    starts.push_back(Placed{0, Source{true, At{}, 0}, 1, 0, 0});
  }
  // The stage's own lists, together.
  if (!words.empty()) {
    const std::optional<std::pair<usize, u64>> put = a.put(list, heap_key, *host, std::span<const u32>(words));
    if (!put) return std::nullopt;
    for (Placed& p : starts) {
      if (p.source.own) {
        p.chunk = put->first;
        p.offset = put->second + static_cast<u64>(p.source.from) * 4;
      }
    }
  }
  // One chunk: that of the stage's own lists, else the first table's; lists
  // elsewhere copied into room taken for them together, three rounds at most.
  usize target = starts[0].chunk;
  for (const Placed& p : starts) {
    if (p.source.own) {
      target = p.chunk;
      break;
    }
  }
  for (int round = 0; round < 3; ++round) {
    usize away = 0;
    for (const Placed& p : starts) away += p.chunk != target ? p.len : 0;
    if (away == 0) break;
    const std::optional<Place> to = a.place(list, heap_key, *host, away);
    if (!to) return std::nullopt;
    usize at = 0;
    for (Placed& p : starts) {
      if (p.chunk == target) continue;
      const u32* from =
          p.source.own ? words.data() + p.source.from : built_ref(st, compute, p.source.table).words.data();
      if (p.len != 0) std::memcpy(to->to + at, from, p.len * sizeof(u32));
      p.chunk = to->chunk;
      p.offset = to->offset + static_cast<u64>(at) * 4;
      if (!p.source.own) {
        Built& moved = *built_mut(st, compute, p.source.table);
        moved.chunk = p.chunk;
        moved.offset = p.offset;
        a.add(filled::kCopied, 1);
      }
      at += p.len;
    }
    target = to->chunk;
  }
  const auto found = st.list_views.find(std::pair<u64, u64>{heap_key, target});
  const bool one = std::all_of(starts.begin(), starts.end(), [&](const Placed& p) { return p.chunk == target; });
  if (found == st.list_views.end() || !one) {
    a.not_one_chunk();
    return std::nullopt;
  }
  if (!lone) {
    for (const Placed& p : starts) made.emplace_back(p.slot, static_cast<u32>(p.offset * 8));
  }
  return a.gpu_handle(*host, found->second);
}

// Mirror the final word the GPU would load. A private list may contain
// twins, byte views or null padding absent from the standing list. Read
// the CPU copy only, never the mapped GPU upload area.
inline std::optional<u32> direct_table_word(const State& st, bool compute, u8 slot, u32 dword,
                                            std::span<const std::pair<u8, u32>> made) {
  if (dword % 8 != 0) return std::nullopt;
  const usize k = dword / 8;
  for (const Placed& p : st.scratch.starts) {
    if (p.slot != slot || k >= p.len) continue;
    // A stage without any bound table can still have a dummy list.
    if (std::ranges::none_of(made, [&](auto m) { return m.first == slot && m.second == p.offset * 8; }))
      return std::nullopt;
    if (p.source.own) return st.scratch.words.at(p.source.from + k);
    return built_ref(st, compute, p.source.table).words.at(k);
  }
  return std::nullopt;
}

// table_lists: stage_lists with the state's scratch vectors (the words and
// the starts emptied first).
template <class A>
[[nodiscard]] std::optional<u64> table_lists_by(A& a, State& st, const HostList* list, bool half_views,
                                                const pipeline::Plan& plan, bool compute,
                                                std::vector<std::pair<u8, u32>>& made) {
  std::vector<u32> words = std::move(st.scratch.words);
  std::vector<Placed> starts = std::move(st.scratch.starts);
  std::vector<u32> selected = std::move(st.scratch.selected);
  words.clear();
  starts.clear();
  const std::optional<u64> handle = stage_lists_by(a, st, list, half_views, plan, compute, made, words, starts, selected);
  st.scratch.words = std::move(words);
  st.scratch.starts = std::move(starts);
  st.scratch.selected = std::move(selected);
  return handle;
}

// The production walks (draw_tables.cpp).
void table_entry(const State& st, const HostList* list, const shader::UsedResource& u, bool compute);
[[nodiscard]] bool past_host(const State& st, const shader::UsedResource& u, bool compute);
void sampler_tables(const State& st, const HostList* list, std::span<const shader::UsedResource> used, bool compute);
// The handle of the raw view the stage of `t` reads its table lists through
// (t<kSlotTables>); `made` given each table's user-data dword.
[[nodiscard]] std::optional<u64> table_lists(State& st, const HostList* list, const pipeline::Translated& t,
                                             const pipeline::Plan& plan, bool compute,
                                             std::vector<std::pair<u8, u32>>& made);

}  // namespace larp::gpu::draw
