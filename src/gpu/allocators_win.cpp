#include "larp/gpu/scatter.h"
#include "larp/gpu/allocators.h"

#include <windows.h>
#include <d3d12.h>

#include <format>
#include <mutex>

#include "larp/core/log.h"
#include "larp/gpu/queue.h"

namespace larp::gpu::allocators {

namespace {

constexpr std::string_view kModule = "larp_gpu::allocators";
D3D12_COMMAND_LIST_TYPE kind_of(usize kind) {
  if (kind != kCopy) return D3D12_COMMAND_LIST_TYPE_DIRECT;
  return scatter::enabled() ? D3D12_COMMAND_LIST_TYPE_COMPUTE : D3D12_COMMAND_LIST_TYPE_COPY;
}

AllocatorsHooks g_hooks;
std::atomic<u64> g_counts[5];

struct State {
  // Leases out: lists recorded from it since its reset whose recording is
  // not done with.
  u32 leases = 0;
  // One of those lists is recording.
  bool recording = false;
  // In a thread's allocators for the frame (Taken): lists may still be
  // opened on it.
  bool taken = false;
  // The last frame a list was opened on it, for the counts.
  u64 frame = 0;
};

}  // namespace

// One allocator and what it is used for. D3D12 allocators may be used from
// any thread; every use of this one (a list opened on it, its reset) is
// claimed under `mu` first, so two threads never use it at once.
struct detail::Pooled {
  ID3D12CommandAllocator* allocator = nullptr;
  usize kind = 0;
  // The home of the thread that made it (none: made for one list alone).
  std::weak_ptr<detail::Home<std::shared_ptr<detail::Pooled>>> home;
  std::mutex mu;
  State state;

  Pooled(ID3D12CommandAllocator* allocator_, usize kind_,
         std::weak_ptr<detail::Home<std::shared_ptr<detail::Pooled>>> home_) noexcept
      : allocator(allocator_), kind(kind_), home(std::move(home_)) {}
  Pooled(const Pooled&) = delete;
  Pooled& operator=(const Pooled&) = delete;
  ~Pooled() {
    allocator->Release();
    g_counts[detail::kAlive].fetch_sub(1, std::memory_order_relaxed);
  }
};

namespace {

using detail::Pooled;
using PooledRef = std::shared_ptr<Pooled>;
using Home = detail::Home<PooledRef>;

// Allocators reset and free in every live thread's home.
std::atomic<usize> g_free_count{0};

// Resets an allocator no lease and no thread holds and returns it to the home
// of the thread that made it; with that thread gone it is let go.
// (Nothing else can reach it: no thread takes it, no list is on it.)
void free_one(PooledRef pooled) {
  const std::weak_ptr<Home> home = pooled->home;
  const usize kind = pooled->kind;
  (void)detail::return_home(home, kind, std::move(pooled), g_free_count, [](const PooledRef& p) {
    // Every list recorded from it since its reset gave its lease back: none
    // is recording, and none the card may still run.
    if (const HRESULT hr = p->allocator->Reset(); FAILED(hr) && g_hooks.host_fail != nullptr)
      g_hooks.host_fail(std::format("a command allocator did not reset ({:#010x})", static_cast<u32>(hr)));
    g_counts[detail::kReset].fetch_add(1, std::memory_order_relaxed);
  });
}

// A thread's allocators for the frame, by kind, and its home.
struct Taken {
  u64 frame = 0;
  std::vector<PooledRef> by_kind[2];
  std::shared_ptr<Home> home;

  // The frame moved on (or the thread ends): its allocators take no more
  // lists, and those with no lease out are reset.
  void let_go() {
    for (auto& kind : by_kind)
      detail::drain_preserving_capacity(kind, [](PooledRef pooled) {
        bool unused;
        {
          const std::lock_guard guard(pooled->mu);
          pooled->state.taken = false;
          unused = pooled->state.leases == 0;
        }
        if (unused) free_one(std::move(pooled));
      });
  }
  ~Taken();
};

// The thread's allocators are gone (it is ending).
thread_local bool t_ended = false;
thread_local Taken t_taken;

Taken::~Taken() {
  // The home closes first: what it kept is let go, and the allocators let go
  // below find no home and are not reset.
  if (std::shared_ptr<Home> h = std::move(home)) {
    std::vector<PooledRef> drained = h->close_and_drain(g_free_count);
    drained.clear();
  }
  let_go();
  t_ended = true;
}

// Claims `pooled` for a list to record on, if none is recording on it.
bool claim(Pooled& pooled, u64 frame) {
  const std::lock_guard guard(pooled.mu);
  State& state = pooled.state;
  if (state.recording) return false;
  state.recording = true;
  state.leases += 1;
  if (state.frame != frame) {
    state.frame = frame;
    g_counts[detail::kUsed].fetch_add(1, std::memory_order_relaxed);
  }
  return true;
}

// A reset allocator of `kind`, kept in the thread's `home` or made, taken by
// a thread (`taken`) or by one list alone (no home).
std::expected<PooledRef, Error> take(usize kind, bool taken, const std::shared_ptr<Home>& home) {
  PooledRef pooled;
  if (home != nullptr) {
    if (std::optional<PooledRef> kept = home->pop(kind, g_free_count)) pooled = std::move(*kept);
  }
  if (pooled == nullptr) {
    ID3D12Device* const device = g_hooks.host_device != nullptr ? g_hooks.host_device() : nullptr;
    if (device == nullptr) return std::unexpected(E_FAIL);
    if (g_hooks.made_at != nullptr)
      g_hooks.made_at(kind == kCopy ? "copy command allocator" : "command allocator", 0, std::source_location::current());
    ID3D12CommandAllocator* allocator = nullptr;
    if (const HRESULT hr = device->CreateCommandAllocator(kind_of(kind), __uuidof(ID3D12CommandAllocator),
                                                          reinterpret_cast<void**>(&allocator));
        FAILED(hr) || allocator == nullptr)
      return std::unexpected(FAILED(hr) ? hr : E_FAIL);
    g_counts[detail::kAlive].fetch_add(1, std::memory_order_relaxed);
    pooled = std::make_shared<Pooled>(allocator, kind, home);
  }
  {
    const std::lock_guard guard(pooled->mu);
    pooled->state.taken = taken;
  }
  return pooled;
}

// Opens a list on an allocator of `kind` of this thread's (`with` resets a
// list onto it, or makes one on it): the lease it holds.
template <class With>
std::expected<Lease, Error> open_with(usize kind, With&& with) {
  const u64 frame = queue::presented();
  PooledRef pooled;
  if (!t_ended) {
    Taken& taken = t_taken;
    if (taken.frame != frame) {
      taken.let_go();
      taken.frame = frame;
    }
    for (const PooledRef& p : taken.by_kind[kind])
      if (claim(*p, frame)) {
        pooled = p;
        break;
      }
    if (pooled == nullptr) {
      if (taken.home == nullptr) taken.home = std::make_shared<Home>();
      auto made = take(kind, true, taken.home);
      if (!made) return std::unexpected(made.error());
      pooled = std::move(*made);
      (void)claim(*pooled, frame);
      taken.by_kind[kind].push_back(pooled);
    }
  } else {
    // The thread is ending: one allocator for this list alone.
    auto made = take(kind, false, nullptr);
    if (!made) return std::unexpected(made.error());
    pooled = std::move(*made);
    (void)claim(*pooled, frame);
  }
  ID3D12CommandAllocator* const allocator = pooled->allocator;
  Lease lease(std::move(pooled));
  g_counts[detail::kLists].fetch_add(1, std::memory_order_relaxed);
  if (const HRESULT hr = with(allocator); FAILED(hr)) return std::unexpected(hr);
  return lease;
}

}  // namespace

void Lease::closed() noexcept {
  if (pooled_ != nullptr && recording_.exchange(false, std::memory_order_relaxed)) {
    const std::lock_guard guard(pooled_->mu);
    pooled_->state.recording = false;
  }
}

void Lease::give_back() noexcept {
  if (pooled_ == nullptr) return;
  bool unused;
  {
    const std::lock_guard guard(pooled_->mu);
    State& state = pooled_->state;
    if (recording_.load(std::memory_order_relaxed)) state.recording = false;
    state.leases -= 1;
    unused = state.leases == 0 && !state.taken;
  }
  recording_.store(false, std::memory_order_relaxed);
  if (unused)
    free_one(std::move(pooled_));
  else
    pooled_.reset();
}

void set_allocators_hooks(const AllocatorsHooks& hooks) noexcept { g_hooks = hooks; }
const AllocatorsHooks& allocators_hooks() noexcept { return g_hooks; }

std::expected<Lease, Error> open(usize kind, ID3D12GraphicsCommandList* list) {
  // A closed list of ours, onto an allocator of its type no other list is
  // recording on.
  return open_with(kind, [list](ID3D12CommandAllocator* allocator) { return list->Reset(allocator, nullptr); });
}

std::expected<std::pair<Lease, ID3D12GraphicsCommandList*>, Error> create(usize kind, ID3D12Device* device) {
  ID3D12GraphicsCommandList* list = nullptr;
  auto lease = open_with(kind, [&](ID3D12CommandAllocator* allocator) {
    return device->CreateCommandList(0, kind_of(kind), allocator, nullptr, __uuidof(ID3D12GraphicsCommandList),
                                     reinterpret_cast<void**>(&list));
  });
  if (!lease) return std::unexpected(lease.error());
  return std::pair(std::move(*lease), list);
}

std::expected<ID3D12GraphicsCommandList*, Error> closed_list(usize kind, ID3D12Device* device) {
  ID3D12Device4* device4 = nullptr;
  if (const HRESULT hr = device->QueryInterface(__uuidof(ID3D12Device4), reinterpret_cast<void**>(&device4)); FAILED(hr))
    return std::unexpected(hr);
  ID3D12GraphicsCommandList* list = nullptr;
  const HRESULT hr = device4->CreateCommandList1(0, kind_of(kind), D3D12_COMMAND_LIST_FLAG_NONE,
                                                 __uuidof(ID3D12GraphicsCommandList), reinterpret_cast<void**>(&list));
  device4->Release();
  if (FAILED(hr)) return std::unexpected(hr);
  return list;
}

void skipped() noexcept { g_counts[detail::kSkipped].fetch_add(1, std::memory_order_relaxed); }

void log(f64 frames) {
  const u64 used = g_counts[detail::kUsed].exchange(0, std::memory_order_relaxed);
  const u64 reset = g_counts[detail::kReset].exchange(0, std::memory_order_relaxed);
  const u64 lists = g_counts[detail::kLists].exchange(0, std::memory_order_relaxed);
  const u64 skips = g_counts[detail::kSkipped].exchange(0, std::memory_order_relaxed);
  const usize kept_free = detail::free_count();
  if (log_cap() < Level::Debug) return;
  log_text(Level::Debug, kModule,
           std::format("command allocators a frame: {:.1f} recorded into, {:.1f} lists opened on them ({:.1f} an "
                       "allocator), {:.1f} reset; {} alive, {} of them reset and free; host lists not sent as they "
                       "held nothing {:.1f}",
                       static_cast<f64>(used) / frames, static_cast<f64>(lists) / frames,
                       static_cast<f64>(lists) / static_cast<f64>(used > 1 ? used : 1), static_cast<f64>(reset) / frames,
                       g_counts[detail::kAlive].load(std::memory_order_relaxed), kept_free,
                       static_cast<f64>(skips) / frames));
}

namespace detail {

std::array<u64, 5> counts() noexcept {
  std::array<u64, 5> c{};
  for (usize i = 0; i < 5; ++i) c[i] = g_counts[i].load(std::memory_order_relaxed);
  return c;
}

usize free_count() { return g_free_count.load(std::memory_order_relaxed); }

}  // namespace detail

}  // namespace larp::gpu::allocators
