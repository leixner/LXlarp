// allocators.rs (its own test, and command allocators shared by a thread's
// lists on the host's device) and poolheap.rs (the alias pool's layout, and
// its heaps on the host's device).
#include <windows.h>
#include <d3d12.h>

#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/gpu/allocators.h"
#include "larp/gpu/cardmem.h"
#include "larp/gpu/poolheap.h"
#include "larp/gpu/resource.h"

using namespace larp;
namespace al = larp::gpu::allocators;
namespace ph = larp::gpu::poolheap;
namespace pd = larp::gpu::poolheap::detail;

namespace {

constexpr usize kPage = pd::kPage;
ID3D12Device* g_device = nullptr;

bool host_device() {
  if (g_device != nullptr) return true;
  const HMODULE module = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (module == nullptr) return false;
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(module, "D3D12CreateDevice")));
  if (create == nullptr) return false;
  return SUCCEEDED(create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&g_device))) &&
         g_device != nullptr;
}

// The alias pool's reservation and the pages under it.
constexpr usize kPool = usize{0x7b10} << 32;
constexpr usize kPoolLen = 32 * kPage;
bool g_pool = false;
bool g_busy = false;
u64 g_placement = 1;
std::vector<ph::Page> g_pages;
int g_named = 0;

ph::PoolheapHooks pool_hooks() {
  ph::PoolheapHooks hooks;
  hooks.host_device = [] { return g_device; };
  hooks.host_name = [](ID3D12Object*, std::string_view what) {
    CHECK(what.starts_with("the alias pool 0x7b1000000000+0x200000, heap "));
    ++g_named;
  };
  hooks.regions_pool_range_of = [](usize address, usize* start, usize* end) {
    if (!g_pool || address < kPool || address >= kPool + kPoolLen) return false;
    *start = kPool;
    *end = kPool + kPoolLen;
    return true;
  };
  hooks.regions_pool_placements = [] { return g_placement; };
  hooks.regions_pool_ranges = [] {
    return g_pool ? std::vector<std::pair<usize, usize>>{{kPool, kPool + kPoolLen}} : std::vector<std::pair<usize, usize>>{};
  };
  hooks.regions_pool_pages = [](usize from, usize to, std::vector<ph::Page>* out) {
    if (g_busy) return false;
    for (const ph::Page& p : g_pages)
      if (p.at >= from && p.at < to) out->push_back(p);
    return true;
  };
  return hooks;
}

D3D12_RESOURCE_DESC target_desc(u32 width, u32 height) {
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  d.Width = width;
  d.Height = height;
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  d.SampleDesc.Count = 1;
  d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
  return d;
}

}  // namespace

TEST(gpu_allocators_draining_keeps_the_per_kind_vector_allocation) {
  std::vector<int> allocators;
  allocators.reserve(8);
  allocators.insert(allocators.end(), {1, 2, 3});
  const int* const allocation = allocators.data();
  const usize capacity = allocators.capacity();
  std::vector<int> released;
  al::detail::drain_preserving_capacity(allocators, [&](int allocator) { released.push_back(allocator); });
  CHECK((released == std::vector<int>{1, 2, 3}));
  CHECK(allocators.empty());
  CHECK(allocators.data() == allocation);
  CHECK(allocators.capacity() == capacity);
}

// Upstream #5573: each thread's home keeps its own, last in first out, and counts what all homes hold.
TEST(gpu_allocators_home_keeps_allocators_per_thread_and_counts_them) {
  std::atomic<usize> free_count{0};
  al::detail::Home<std::string> heavy, light;
  heavy.push(al::kDirect, "heavy-1", free_count);
  heavy.push(al::kDirect, "heavy-2", free_count);
  light.push(al::kDirect, "light-1", free_count);
  light.push(al::kCopy, "light-copy", free_count);
  CHECK(free_count.load() == 4);
  CHECK(light.pop(al::kDirect, free_count) == std::optional<std::string>("light-1"));
  CHECK(!light.pop(al::kDirect, free_count).has_value());
  CHECK(heavy.pop(al::kDirect, free_count) == std::optional<std::string>("heavy-2"));
  CHECK(heavy.pop(al::kDirect, free_count) == std::optional<std::string>("heavy-1"));
  CHECK(light.pop(al::kCopy, free_count) == std::optional<std::string>("light-copy"));
  CHECK(free_count.load() == 0);
}

// A live home takes back what is reset; a closed one or a gone one does not, and a gone one is not reset for.
TEST(gpu_allocators_return_home_keeps_for_a_live_home_and_lets_go_otherwise) {
  std::atomic<usize> free_count{0};
  auto home = std::make_shared<al::detail::Home<std::string>>();
  const std::weak_ptr<al::detail::Home<std::string>> weak = home;
  usize resets = 0;
  const auto reset = [&](const std::string&) { ++resets; };
  CHECK(al::detail::return_home(weak, al::kDirect, std::string("alloc-1"), free_count, reset));
  CHECK(resets == 1 && free_count.load() == 1);
  CHECK(home->pop(al::kDirect, free_count) == std::optional<std::string>("alloc-1"));
  CHECK(free_count.load() == 0);
  // Closed (its thread ending while another returns one): let go, not counted.
  CHECK(home->close_and_drain(free_count).empty());
  CHECK(!al::detail::return_home(weak, al::kDirect, std::string("alloc-closed"), free_count, reset));
  CHECK(resets == 2 && free_count.load() == 0);
  CHECK(!home->pop(al::kDirect, free_count).has_value());
  // Gone: not reset.
  home.reset();
  CHECK(!al::detail::return_home(weak, al::kDirect, std::string("alloc-dead"), free_count, reset));
  CHECK(resets == 2 && free_count.load() == 0);
}

TEST(gpu_allocators_closing_a_home_hands_out_what_it_kept) {
  std::atomic<usize> free_count{0};
  auto home = std::make_shared<al::detail::Home<u32>>();
  const std::weak_ptr<al::detail::Home<u32>> weak = home;
  CHECK(home->push(al::kDirect, 10, free_count));
  CHECK(home->push(al::kCopy, 20, free_count));
  CHECK(free_count.load() == 2);
  CHECK(home->close_and_drain(free_count) == (std::vector<u32>{10, 20}));
  CHECK(free_count.load() == 0);
  home.reset();
  CHECK(weak.expired());
}

// On the host's device: a thread's lists of a frame record from one
// allocator one after another, two open at once from two. A thread's
// allocators are its own (upstream #5573): when it ends, those it let go are
// let go with it, unreset, and so is one whose last lease comes back later;
// the next thread makes its own.
TEST(gpu_allocators_are_shared_by_a_threads_lists_and_go_with_the_thread) {
  const al::AllocatorsHooks before = al::allocators_hooks();
  al::set_allocators_hooks({});
  // With no host there is no allocator.
  if (al::detail::free_count() == 0) {
    std::thread t([] {
      const auto none = al::create(al::kDirect, nullptr);
      CHECK(!none.has_value() && none.error() == E_FAIL);
    });
    t.join();
  }
  if (!host_device()) {
    std::printf("  (no host D3D12 device: the command allocators not tested)\n");
    al::set_allocators_hooks(before);
    return;
  }
  static int made_told, failed;
  made_told = failed = 0;
  al::AllocatorsHooks hooks;
  hooks.host_device = [] { return g_device; };
  hooks.made_at = [](const char* what, u64 bytes, const std::source_location&) {
    CHECK(bytes == 0 && (std::strcmp(what, "command allocator") == 0 || std::strcmp(what, "copy command allocator") == 0));
    ++made_told;
  };
  hooks.host_fail = [](std::string_view) { ++failed; };
  al::set_allocators_hooks(hooks);
  const auto start = al::detail::counts();
  const usize free_start = al::detail::free_count();
  al::Lease kept;
  std::vector<ID3D12GraphicsCommandList*> lists;
  std::thread t([&] {
    auto a = al::create(al::kDirect, g_device);
    if (!a) return;
    lists.push_back(a->second);
    CHECK(static_cast<bool>(a->first));
    // A second list while the first records: a second allocator.
    auto b = al::create(al::kDirect, g_device);
    if (!b) return;
    lists.push_back(b->second);
    CHECK(made_told == 2);
    // The first closed: a list opened now records from its allocator.
    CHECK(SUCCEEDED(a->second->Close()));
    a->first.closed();
    auto c = al::closed_list(al::kDirect, g_device);
    if (!c) return;
    lists.push_back(*c);
    auto opened = al::open(al::kDirect, *c);
    CHECK(opened.has_value() && made_told == 2);
    // The copy queue's lists have allocators of their own.
    auto d = al::create(al::kCopy, g_device);
    if (!d) return;
    lists.push_back(d->second);
    CHECK(made_told == 3);
    for (usize i = 1; i < lists.size(); ++i) CHECK(SUCCEEDED(lists[i]->Close()));
    // The first list's lease outlives the thread (the card may still run it).
    kept = std::move(a->first);
  });
  t.join();
  CHECK(lists.size() == 4 && static_cast<bool>(kept));
  // The thread ended: the two with no lease out went with it, unreset.
  auto now = al::detail::counts();
  CHECK(al::detail::free_count() == free_start);
  CHECK(now[al::detail::kReset] == start[al::detail::kReset] && now[al::detail::kLists] == start[al::detail::kLists] + 4);
  CHECK(now[al::detail::kAlive] == start[al::detail::kAlive] + 1);
  // The last lease back: its thread is gone, so the third goes too.
  kept = al::Lease();
  now = al::detail::counts();
  CHECK(al::detail::free_count() == free_start && now[al::detail::kReset] == start[al::detail::kReset]);
  CHECK(now[al::detail::kAlive] == start[al::detail::kAlive]);
  CHECK(failed == 0);
  // The next thread makes its own.
  std::thread again([&] {
    auto a = al::create(al::kDirect, g_device);
    if (!a) return;
    CHECK(made_told == 4 && al::detail::free_count() == free_start);
    CHECK(SUCCEEDED(a->second->Close()));
    a->second->Release();
  });
  again.join();
  CHECK(al::detail::free_count() == free_start);
  CHECK(al::detail::counts()[al::detail::kAlive] == start[al::detail::kAlive]);
  for (ID3D12GraphicsCommandList* list : lists) list->Release();
  al::skipped();
  al::log(1.0);
  al::set_allocators_hooks(before);
}

TEST(gpu_poolheap_members_overlap_only_where_they_share_a_page) {
  // A and B share physical page 1; C shares none.
  const pd::Span members[] = {{0, 2 * kPage}, {2 * kPage, 4 * kPage}, {4 * kPage, 6 * kPage}, {8 * kPage, 9 * kPage}};
  const ph::Page pages[] = {{0, {1, 0}},         {kPage, {2, 0}},     {2 * kPage, {1, 0}},
                            {3 * kPage, {3, 0}}, {4 * kPage, {4, 0}}, {5 * kPage, {5, 0}}};
  const auto all = [](usize) { return std::optional(pd::Size{2 * kPage, kPage, 0}); };
  pd::Packing p = pd::pack(members, pages, 1, all);
  // The member with no page under it is left out.
  REQUIRE(p.ones.size() == 3 && p.heaps.size() == 1);
  CHECK(p.ones[0].index == 0 && p.ones[0].offset == 0);
  CHECK(p.ones[1].index == 1 && p.ones[1].offset == 0);
  CHECK(p.ones[2].index == 2 && p.ones[2].offset == 2 * kPage);
  CHECK((p.heaps[0] == std::pair<u64, u64>{4 * kPage, kPage}));
  // Largest first, on its alignment; one the device has no size for is left
  // out; a heap of each kind, the empty one of a page.
  p = pd::pack(members, pages, 3, [](usize index) -> std::optional<pd::Size> {
    if (index == 1) return std::nullopt;
    return pd::Size{index == 0 ? kPage + 1 : 3 * kPage, index == 0 ? kPage : 2 * kPage, index == 0 ? usize{2} : usize{0}};
  });
  REQUIRE(p.ones.size() == 2 && p.heaps.size() == 3);
  CHECK(p.ones[0].index == 0 && p.ones[0].heap == 2 && p.ones[0].offset == 0);
  CHECK(p.ones[1].index == 2 && p.ones[1].heap == 0 && p.ones[1].offset == 0);
  CHECK((p.heaps[0] == std::pair<u64, u64>{4 * kPage, 2 * kPage}));
  CHECK((p.heaps[1] == std::pair<u64, u64>{kPage, kPage}));
  CHECK((p.heaps[2] == std::pair<u64, u64>{2 * kPage, kPage}));
  // Three that share pairwise only through one: A-B and B-C share, A-C do not.
  const ph::Page chained[] = {{0, {1, 0}}, {kPage, {1, 0}}, {2 * kPage, {2, 0}}, {3 * kPage, {2, 0}}};
  const pd::Span joined[] = {{0, kPage}, {kPage, 3 * kPage}, {3 * kPage, 4 * kPage}};
  p = pd::pack(joined, chained, 1, [](usize index) { return std::optional(pd::Size{(index == 1 ? 2 : 1) * kPage, kPage, 0}); });
  REQUIRE(p.ones.size() == 3);
  // B (the largest) at 0, A over it, C not over A.
  CHECK(p.ones[1].offset == 0 && p.ones[0].offset == 0 && p.ones[2].offset == kPage);
  CHECK((pd::under(pages, kPage + 5, 3 * kPage) == std::pair<usize, usize>{1, 3}));
  CHECK((pd::under(pages, 6 * kPage, 9 * kPage) == std::pair<usize, usize>{6, 6}));
}

// On the host's device: the pool's members placed in heaps of the layout's.
TEST(gpu_poolheap_places_the_pools_host_copies_in_its_heaps) {
  const ph::PoolheapHooks before = ph::poolheap_hooks();
  pd::reset();
  g_pool = false;
  ph::set_poolheap_hooks(pool_hooks());
  const D3D12_RESOURCE_DESC target = target_desc(256, 256);
  // Outside the pool: no member, no place.
  ph::member(1, kPool, kPool + 4 * kPage, target, {});
  CHECK(!ph::texture(kPool, target).has_value());
  if (!host_device()) {
    std::printf("  (no host D3D12 device: the alias pool's heaps not tested)\n");
    ph::set_poolheap_hooks(before);
    return;
  }
  // A card with no room for a host copy each.
  const gpu::cardmem::CardmemHooks card_before = gpu::cardmem::cardmem_hooks();
  gpu::cardmem::CardmemHooks card;
  card.host_initialized = [] { return true; };
  card.host_video_memory = [](std::array<u64, 4>* out) {
    *out = {u64{4} << 30, 0, 0, 0};
    return true;
  };
  gpu::cardmem::set_cardmem_hooks(card);
  gpu::cardmem::detail::reset();
  if (!gpu::cardmem::share_pool()) {
    std::printf("  (LARP_ALIAS_SHARE says no sharing: the alias pool's heaps not tested)\n");
  } else {
    g_pool = true;
    g_busy = false;
    g_placement = 1;
    g_named = 0;
    g_pages.clear();
    // Two targets on the same four physical pages, a third on its own, and a
    // buffer.
    for (usize i = 0; i < 4; ++i) g_pages.push_back({kPool + i * kPage, {i + 1, 0}});
    for (usize i = 0; i < 4; ++i) g_pages.push_back({kPool + (4 + i) * kPage, {i + 1, 0}});
    for (usize i = 0; i < 4; ++i) g_pages.push_back({kPool + (8 + i) * kPage, {i + 9, 0}});
    for (usize i = 0; i < 2; ++i) g_pages.push_back({kPool + (16 + i) * kPage, {i + 20, 0}});
    const u32 casts[] = {static_cast<u32>(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB)};
    ph::member(1, kPool, kPool + 4 * kPage, target, casts);
    ph::member(2, kPool + 4 * kPage, kPool + 8 * kPage, target, {});
    ph::member(3, kPool + 8 * kPage, kPool + 12 * kPage, target, {});
    D3D12_RESOURCE_DESC buffer;
    ph::buffer_desc(2 * kPage, &buffer);
    CHECK(buffer.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && buffer.Width == 2 * kPage &&
          buffer.Flags == D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    ph::member(4, kPool + 16 * kPage, kPool + 18 * kPage, buffer, {});
    // One with no pages under it.
    ph::member(5, kPool + 24 * kPage, kPool + 25 * kPage, target, {});
    const auto a = ph::texture(kPool, target);
    const auto b = ph::texture(kPool + 4 * kPage, target);
    const auto c = ph::texture(kPool + 8 * kPage, target);
    const auto d = ph::buffer(kPool + 16 * kPage, 2 * kPage);
    REQUIRE(a.has_value() && b.has_value() && c.has_value() && d.has_value());
    CHECK(a->heap == b->heap && a->heap == c->heap && a->offset == b->offset && c->offset != a->offset);
    const u64 takes = g_device->GetResourceAllocationInfo(0, 1, &target).SizeInBytes;
    CHECK(c->offset >= a->offset + takes || c->offset + takes <= a->offset);
    auto counts = pd::counts();
    CHECK(counts[pd::kLaidOut] == 1 && counts[pd::kPlacedTextures] == 3 && counts[pd::kPlacedBuffers] == 1);
    const auto last = pd::last();
    CHECK(last[0] == 4 && last[1] >= 3 * takes + 2 * kPage && last[2] < last[1] && last[2] >= 2 * takes + 2 * kPage);
    CHECK(g_named >= 1);
    // The member with no pages, one made after the layout, and a description
    // that is not the one laid out: memory of their own.
    CHECK(!ph::texture(kPool + 24 * kPage, target).has_value());
    ph::member(6, kPool + 12 * kPage, kPool + 16 * kPage, target, {});
    CHECK(!ph::texture(kPool + 12 * kPage, target).has_value());
    CHECK(!ph::texture(kPool, target_desc(128, 128)).has_value());
    CHECK(!ph::buffer(kPool + 16 * kPage, kPage).has_value());
    counts = pd::counts();
    CHECK(counts[pd::kLate] == 2 && counts[pd::kUnlike] == 2 && counts[pd::kLaidOut] == 1);
    // A texture placed there holds its heap.
    ID3D12Resource* placed = nullptr;
    CHECK(SUCCEEDED(g_device->CreatePlacedResource(a->heap, a->offset, &target, D3D12_RESOURCE_STATE_RENDER_TARGET, nullptr,
                                                   __uuidof(ID3D12Resource), reinterpret_cast<void**>(&placed))));
    if (placed != nullptr) {
      CHECK(ph::hold(placed, a->heap));
      placed->Release();
    }
    ph::refused();
    CHECK(pd::counts()[pd::kRefused] == 1);
    // The title places the pool again: a new layout, once the pages can be asked.
    g_placement = 2;
    g_busy = true;
    CHECK(!ph::texture(kPool, target).has_value());
    CHECK(pd::counts()[pd::kBusy] == 1);
    g_busy = false;
    // An object gone is no member: the layout has the other one made at its address.
    ph::gone(99, kPool);
    ph::gone(6, kPool + 12 * kPage);
    const auto again = ph::texture(kPool, target);
    CHECK(again.has_value() && pd::counts()[pd::kLaidOut] == 2 && pd::last()[0] == 4);
    if (again) again->heap->Release();
    for (const auto& held : {a, b, c, d}) held->heap->Release();

    // install() puts the pool behind the resources' table.
    const gpu::resource::ResourceHooks resource_before = gpu::resource::resource_hooks();
    ph::install();
    const gpu::resource::ResourceHooks r = gpu::resource::resource_hooks();
    gpu::resource::ResourceDesc rd{};
    std::memcpy(&rd, &target, sizeof rd);
    ID3D12Heap* heap = nullptr;
    u64 offset = ~u64{0};
    CHECK(r.poolheap_texture(kPool + 4 * kPage, &rd, &heap, &offset) && heap != nullptr && offset != ~u64{0});
    if (heap != nullptr) heap->Release();
    r.poolheap_gone(4, kPool + 16 * kPage);
    r.poolheap_member(7, kPool + 16 * kPage, kPool + 18 * kPage, nullptr, 2 * kPage, {});
    g_placement = 3;
    const auto e = ph::buffer(kPool + 16 * kPage, 2 * kPage);
    CHECK(e.has_value());
    if (e) e->heap->Release();
    r.poolheap_refused();
    CHECK(pd::counts()[pd::kRefused] == 2);
    gpu::resource::set_resource_hooks(resource_before);
  }
  g_pool = false;
  pd::reset();
  gpu::cardmem::set_cardmem_hooks(card_before);
  gpu::cardmem::detail::reset();
  ph::set_poolheap_hooks(before);
}
