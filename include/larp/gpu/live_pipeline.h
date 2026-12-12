#pragma once

#include <map>
#include <memory>
#include <mutex>

namespace larp::gpu::pipeline::detail {

// A key owns no driver references. Callers share a single COM reference
// through an aliasing shared_ptr. Only creations of the same key serialize.
template <class Key, class Pipeline>
class LivePipelines {
  struct Slot {
    std::mutex mutex;
    Pipeline* value = nullptr;
    ~Slot() { if (value) value->Release(); }
  };

  std::mutex mutex_;
  std::map<Key, std::weak_ptr<Slot>> slots_;
  unsigned inserts_ = 0;

 public:
  // make returns one owned reference or null. A failure never publishes
  // anything, so a waiter may retry with its own description.
  template <class Make>
  std::shared_ptr<Pipeline> acquire(const Key& key, Make make) {
    std::shared_ptr<Slot> slot;
    {
      std::lock_guard lock(mutex_);
      auto& weak = slots_[key];
      slot = weak.lock();
      if (!slot) {
        slot = std::make_shared<Slot>();
        weak = slot;
        if (++inserts_ % 4096 == 0)
          std::erase_if(slots_, [](const auto& pair) { return pair.second.expired(); });
      }
    }
    std::lock_guard lock(slot->mutex);
    if (!slot->value) slot->value = make();
    if (!slot->value) return {};
    return std::shared_ptr<Pipeline>(slot, slot->value);
  }
};

}  // namespace larp::gpu::pipeline::detail
