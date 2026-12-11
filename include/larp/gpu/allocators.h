// The host's command allocators, shared by the lists a thread records one
// after another in a frame (allocators.rs).
//
// D3D12's rules: an allocator backs any number of lists, but only one of
// them may be recording at a time; it may be reset only once the card runs
// no list recorded from it; a list may be reset onto any allocator of its
// type once it is closed, its earlier submission still running or not. Its
// memory grows with what is recorded and is reused, not given back, at its
// reset.
//
// So an allocator is taken by a thread for the frame (the queue's presents)
// it is taken in, and every list that thread opens in that frame records
// from it while no other list is recording from it (a second list the thread
// has open at the same time takes a second allocator). Each list opened on
// it holds a Lease until its recording is done with: the list is opened
// again (its submission has finished by then), given back once its flight
// has landed, or dropped. When the frame has moved on and every lease is
// back, the allocator is reset and kept for the next thread that needs one.
// The lists the card may still run hold their leases, and only those: that
// is what keeps an allocator from being reset under them, whichever thread
// recorded, submitted or landed them.
#pragma once

#include <array>
#include <atomic>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <source_location>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"

struct ID3D12Device;
struct ID3D12GraphicsCommandList;

namespace larp::gpu::allocators {

// The kinds of allocator: for direct lists (both host queues run them) and
// for the copy queue's.
inline constexpr usize kDirect = 0;
inline constexpr usize kCopy = 1;

namespace detail {
struct Pooled;
}

// What a list holds of the allocator it was opened on, until its recording
// is done with: destroyed, it gives the allocator back.
class Lease {
 public:
  Lease() noexcept = default;
  explicit Lease(std::shared_ptr<detail::Pooled> pooled) noexcept : pooled_(std::move(pooled)), recording_(true) {}
  Lease(Lease&& other) noexcept
      : pooled_(std::move(other.pooled_)), recording_(other.recording_.load(std::memory_order_relaxed)) {}
  Lease& operator=(Lease&& other) noexcept {
    if (this != &other) {
      give_back();
      pooled_ = std::move(other.pooled_);
      recording_.store(other.recording_.load(std::memory_order_relaxed), std::memory_order_relaxed);
    }
    return *this;
  }
  ~Lease() { give_back(); }

  // The list was closed: the allocator may take another list.
  void closed() noexcept;
  // Whether it holds an allocator.
  [[nodiscard]] explicit operator bool() const noexcept { return pooled_ != nullptr; }

 private:
  void give_back() noexcept;
  std::shared_ptr<detail::Pooled> pooled_;
  // The list is recording (opened and not closed yet).
  std::atomic<bool> recording_{false};
};

// The host's error code (an HRESULT); E_FAIL where there is no host.
using Error = i32;

// Opens the closed list `list`, of `kind`, for recording on one of this
// thread's allocators: the lease it holds until its recording is done with.
// The list's earlier submission need not have finished.
[[nodiscard]] std::expected<Lease, Error> open(usize kind, ID3D12GraphicsCommandList* list);
// A new list of `kind` (a reference of the caller's), open for recording on
// one of this thread's allocators, and its lease.
[[nodiscard]] std::expected<std::pair<Lease, ID3D12GraphicsCommandList*>, Error> create(usize kind,
                                                                                         ID3D12Device* device);
// A new list of `kind` (a reference of the caller's), closed, on no
// allocator (open opens it).
[[nodiscard]] std::expected<ID3D12GraphicsCommandList*, Error> closed_list(usize kind, ID3D12Device* device);

// A submission did not send a host list: it was given back with nothing
// recorded since (a title list submitted again with no reset).
void skipped() noexcept;
// The report's line, per frame (every build, beside the host objects made).
void log(f64 frames);

struct AllocatorsHooks {
  // host::host()'s device, borrowed (null: no host).
  ID3D12Device* (*host_device)() = nullptr;
  // host::fail: the layer cannot go on.
  void (*host_fail)(std::string_view what) = nullptr;
  // made::at(what, bytes).
  void (*made_at)(const char* what, u64 bytes, const std::source_location& caller) = nullptr;
};
void set_allocators_hooks(const AllocatorsHooks& hooks) noexcept;
[[nodiscard]] const AllocatorsHooks& allocators_hooks() noexcept;

namespace detail {

// Takes each of `items` in turn and leaves the vector empty with its
// allocation.
template <class T, class Consume>
void drain_preserving_capacity(std::vector<T>& items, Consume&& consume) {
  for (T& item : items) consume(std::move(item));
  items.clear();
}

// One thread's reset and free allocators, by kind, last in first out (upstream larp #5573). A reset allocator goes
// back to the thread that made it, not to a pool every thread shares: a thread that records dozens of lists a frame
// then does not rotate its allocators (and their high-water command buffers, which a reset keeps on some drivers)
// into every other thread's. Closed when its thread ends: what it holds is handed out to be let go, and what comes
// back later is let go too.
template <class T>
class Home {
 public:
  // Keeps `item` of `kind` (counted in `free_count`); a closed home lets it go: false.
  bool push(usize kind, T item, std::atomic<usize>& free_count) {
    std::unique_lock guard(mu_);
    if (closed_) {
      guard.unlock();
      item = T{};
      return false;
    }
    by_kind_[kind].push_back(std::move(item));
    free_count.fetch_add(1, std::memory_order_relaxed);
    return true;
  }
  // The last kept of `kind`, if any.
  [[nodiscard]] std::optional<T> pop(usize kind, std::atomic<usize>& free_count) {
    const std::lock_guard guard(mu_);
    std::vector<T>& kept = by_kind_[kind];
    if (kept.empty()) return std::nullopt;
    T item = std::move(kept.back());
    kept.pop_back();
    free_count.fetch_sub(1, std::memory_order_relaxed);
    return item;
  }
  // Closes it and hands out what it kept, to be let go outside its lock.
  [[nodiscard]] std::vector<T> close_and_drain(std::atomic<usize>& free_count) {
    const std::lock_guard guard(mu_);
    closed_ = true;
    std::vector<T> drained;
    drained.reserve(by_kind_[0].size() + by_kind_[1].size());
    for (std::vector<T>& kept : by_kind_) {
      free_count.fetch_sub(kept.size(), std::memory_order_relaxed);
      for (T& item : kept) drained.push_back(std::move(item));
      kept.clear();
    }
    return drained;
  }

 private:
  std::mutex mu_;
  std::vector<T> by_kind_[2];
  bool closed_ = false;
};

// Resets `item` (`reset`) and keeps it in its thread's `home` while that thread lives; with the thread gone it is let
// go unreset. Whether it was kept.
template <class T, class Reset>
bool return_home(const std::weak_ptr<Home<T>>& home, usize kind, T item, std::atomic<usize>& free_count,
                 Reset&& reset) {
  const std::shared_ptr<Home<T>> live = home.lock();
  if (live == nullptr) return false;
  reset(item);
  return live->push(kind, std::move(item), free_count);
}

inline constexpr usize kUsed = 0, kReset = 1, kLists = 2, kSkipped = 3, kAlive = 4;
// Since the last report: allocators a list was opened on in a frame (counted
// once a frame each), allocator resets, lists opened on them, host lists a
// submission did not send; and allocators alive.
[[nodiscard]] std::array<u64, 5> counts() noexcept;
// Allocators reset and free, of both kinds, in every live thread's home.
[[nodiscard]] usize free_count();

}  // namespace detail

}  // namespace larp::gpu::allocators
